package dev.nxnative.android;

import java.io.File;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/**
 * A game this APK runs: its profile (dm/games/&lt;title ID&gt;) was compiled into a host of its own, libnxhost_&lt;title ID&gt;.so (build.gradle nxGames,
 * src/main/cpp/CMakeLists.txt), and what the launcher needs of it comes from build.gradle as BuildConfig.NX_PROFILES: one line per game, tab-separated: title ID,
 * name, the shader count Prepare translates, the shader inputs digest, the builds (game.tsv build rows, "version module=build ID …", ';' between builds), and, when the APK has them, the readiness rows (the profile's readiness.tsv: "level|fact|min|what", ';' between rows: Readiness.parseReqs), its status row (playable or bring-up; dm/games/README.md "Readiness rows"), the shader delta rows (vk_delta.tsv's "from" rows: "version=count", ',' between them), its "stamp" rows ("version:old SHA-256:new SHA-256", ';' between them), what Game resolution sets (resolutionEnv), the NDSR input encoding when the shader map has agl's NDSR networks (the Upscaler option, ndsrEnv) and the Scene resolution's palette scale (scene_scale_palette: sceneScale), then the frame hold (fps_hold) and the first release date (release: the library's sort).
 * Swap2-Native: one host runs every game (the profile comes with the pack), so a game whose profile is not built in runs from a profile folder in
 * /sdcard/Switch2/profiles/&lt;title ID&gt;/ (game.tsv and its tables, as in dm/games: {@link #userDir}), read here and handed to the packer (DM_GAMES_DIR). An external
 * profile folder of the same title ID overrides the built-in profile. A game with neither cannot run: the launcher says so instead of starting it.
 * No Android classes: the JVM test (android/app/src/jvmtest) runs it on the Mac.
 */
final class Profile {
    final String titleId, name, shaderInputs, builds, reqs, status;
    final int shaderTotal;
    String delta = "";   // the shader delta manifest's "from" rows: "version=shaders to translate", ',' between them (ShaderLibs.toTranslate)
    String stamp = "";   // its "stamp" rows: "version:old SHA-256:new SHA-256", ';' between them (ShaderLibs.restamp)
    String resolution = "";   // what Game resolution sets (build.gradle resolutionOf): "window", "scale:<choice>=<scale>/<console|handheld>,…" or "" (nothing: not offered)
    String ndsr = "";    // agl's NDSR networks (build.gradle ndsrOf): the FSR stand-in's input encoding (profile ndsr_input: sqrt or linear) when the shader map has them, else ""
    String lowRamPart = "", lowRamImg = "", lowRamPool = "";   // the low-RAM keys (build.gradle lowRamOf): low_ram_place_part_mb / low_ram_img_cache_max_mb / low_ram_app_pool_mb, MiB, or "" (the pack's own); the launcher passes them as DM_VK_LOW_RAM_*
    String fpsHold = "";   // the frame hold (build.gradle fpsHoldOf): the profile's fps_hold row, "on" / "off", or "" (the pack's own); the launcher passes it as DM_FPS_HOLD
    String eventGate = "";   // the CPU gates (build.gradle eventGateOf): the profile's event_gate row, "on" / "off", or "" (off); the launcher passes it as DM_VK_EVENT_GATE
    String imgPark = "", imgSupersede = "";   // the image cache's give-back (build.gradle imgParkOf, imgSupersedeOf): frames, "on" / "off", or "" (the host's default, off); the launcher passes them as DM_VK_IMG_PARK / DM_VK_IMG_SUPERSEDE
    String foliage = "";   // the Ground foliage (build.gradle foliageOf): "<level>=<keys, ','>|…" from foliage_off rows, or "" (not offered)
    String grass = "";   // the Foliage option's grass programs (build.gradle meshKeysOf): the grass_mesh rows' mesh program keys, '+' between them, or ""
    String plants = "";   // and its other vegetation: the plant_mesh rows' keys, or "" (the option is offered when either is set)
    String effects = "";   // the effects Advanced graphics may turn off (build.gradle effectsOf): "<name>:<dispatch|draw>:<keys, ','>|…" from graphics_off rows, or ""
    String release = "";   // the first release date (build.gradle releaseOf): the profile's release row, "YYYY-MM-DD", or "" (none: the library's sort by release date puts it last)
    String deltaFile = "";   // the downloaded shader delta manifest that counts for this game (ProfileFetch.apply; DMSH_VK_MANIFEST for the shader step), "" for the APK's
    String scene = "";   // the Scene resolution (build.gradle sceneOf): "<scale>/<expected original scales, ','>[/<label>=<scale>|…]" from scene_scale_palette and scene_preset, or "" (not offered)

    /** The launcher's keys of a downloaded game.tsv (ProfileFetch.apply): what the launcher alone reads, never the shader or rewriter inputs, nor ndsr (the shader map's) */
    void launcherKeys(Profile d) {
        resolution = d.resolution; scene = d.scene; upscaler = hasNdsr() ? d.upscaler : upscaler; foliage = d.foliage; grass = d.grass; plants = d.plants;
        effects = d.effects; fpsHold = d.fpsHold; lowRamPart = d.lowRamPart; lowRamImg = d.lowRamImg; release = d.release;
        if (!d.lowRamPool.isEmpty()) lowRamPool = d.lowRamPool;
        if (!d.imgPark.isEmpty()) imgPark = d.imgPark;
        if (!d.imgSupersede.isEmpty()) imgSupersede = d.imgSupersede;
        if (!d.eventGate.isEmpty()) eventGate = d.eventGate;   // (a game.tsv from before the row leaves the APK's)
    }

    /** Whether Game resolution does something for this game (its profile has window_fn, res_levels or graphics_scale rows) */
    boolean hasResolution() { return resolution.equals("window") || resolution.startsWith("scale:"); }

    /** Fixed graphics-scale tables cannot invent a new render size; arbitrary window-size profiles can. */
    boolean supports540p() { return resolution.equals("window") || resolution.startsWith("scale:") && resolution.substring(6).contains("960x540="); }

    /** A global 540p choice falls back to the verified 720p scale on fixed-scale profiles, never silently to a larger original size. */
    String windowChoice(String choice) {
        if (!"960x540".equals(choice) || !resolution.startsWith("scale:") || supports540p()) return choice;
        return resolution.substring(6).contains("1280x720=") ? "1280x720" : "original";
    }

    /** Whether the Upscaler option does something for this game: its shader map has agl's NDSR upscaler networks (agl_ndsr*.pck), which DM_VK_NDSR=fsr replaces */
    boolean hasNdsr() { return ndsr.equals("sqrt") || ndsr.equals("linear"); }

    String upscaler = "";   // the Upscaler's default (build.gradle ndsrDefaultOf; the profile's ndsr_default row): "fsr", or "" (the network)

    /** The Upscaler's choice when the player has made none (Prefs.ndsr): "fsr" where the profile says so and the game has the networks, else "net" */
    String ndsrDefault() { return hasNdsr() && upscaler.equals("fsr") ? "fsr" : "net"; }

    /**
     * The host's lines for an Upscaler choice (Prefs.ndsr), for a game with agl's NDSR networks: DM_VK_NDSR_INPUT with the profile's encoding of the network's
     * input (ndsr_input; vka_ndsr.c, docs/reference/rendering.md "agl's NDSR upscaler network replaced by FSR 1 EASU on the Vulkan replay") whatever the choice, so
     * a DM_VK_NDSR=fsr line of env.txt or a live control line takes the right one too (the host reads it only for the stand-in), and DM_VK_NDSR=fsr for "fsr"
     * ("net": the network runs). None for a game without the networks
     */
    List<String> ndsrEnv(String choice) {
        List<String> env = new ArrayList<>();
        if (!hasNdsr()) return env;
        env.add("DM_VK_NDSR_INPUT=" + ndsr);
        if ("fsr".equals(choice)) env.add("DM_VK_NDSR=fsr");
        return env;
    }

    /** The scale the Scene resolution's 720p writes into every level of the game's dynamic resolution palette (gsys_dynres.py --scale), null when it has none */
    String sceneScale() {
        int sl = scene.indexOf('/');
        String s = sl < 0 ? scene : scene.substring(0, sl);
        if (!s.matches("\\d*\\.\\d+|\\d+")) return null;
        double v = Double.parseDouble(s);
        return v >= 0.05 && v <= 2 ? s : null;
    }

    /** The palette's original scales the tool checks before it writes (gsys_dynres.py --expect, ',' between them), "" when the profile names none */
    String sceneExpect() {
        String[] part = scene.split("/", -1);
        String e = part.length > 1 ? part[1] : "";
        return e.matches("[0-9.]+(,[0-9.]+)*") ? e : "";
    }

    /**
     * The Scene resolution's choices besides the game's own palette, label → the scale written into every level (gsys_dynres.py --scale), in the profile's order:
     * its scene_preset rows, else one "720p" at scene_scale_palette's scale. Empty when the option is not offered
     */
    java.util.LinkedHashMap<String, String> scenePresets() {
        java.util.LinkedHashMap<String, String> out = new java.util.LinkedHashMap<>();
        String[] part = scene.split("/", -1);
        if (part.length > 2) for (String kv : part[2].split("\\|")) {
            int eq = kv.indexOf('=');
            if (eq <= 0) continue;
            String v = kv.substring(eq + 1);
            if (v.matches("\\d*\\.\\d+") && Double.parseDouble(v) >= 0.05 && Double.parseDouble(v) <= 2) out.put(kv.substring(0, eq), v);
        }
        if (out.isEmpty() && sceneScale() != null) out.put("720p", sceneScale());
        return out;
    }

    /**
     * The Ground foliage's levels besides the game's own, level → the booleans gsys_foliage.py writes false (--off, ',' between them), in the profile's order (its
     * foliage_off rows: reduced, lowest). Empty when the option is not offered
     */
    java.util.LinkedHashMap<String, String> foliageLevels() {
        java.util.LinkedHashMap<String, String> out = new java.util.LinkedHashMap<>();
        for (String kv : foliage.split("\\|")) {
            int eq = kv.indexOf('=');
            if (eq > 0 && eq < kv.length() - 1) out.put(kv.substring(0, eq), kv.substring(eq + 1));
        }
        return out;
    }

    /** Whether the Ground foliage option is offered: the profile has foliage_off rows */
    boolean hasFoliage() { return !foliageLevels().isEmpty(); }

    /** Whether the Scene resolution option does something for this game: its profile has a scene_scale_palette row */
    boolean hasScene() { return sceneScale() != null; }

    /**
     * The host's environment lines for a Game resolution choice (Prefs.WINDOWS: "1920x1080", "original", "1280x720", "960x540"): DM_WINDOW_SIZE=&lt;choice&gt; for a game with
     * window_fn rows (its window size) or res_levels rows (a cap on its dynamic resolution); DM_GRAPHICS_SCALE and DM_OPMODE from the choice's graphics_scale row for a game that sizes its scenes by the graphics scale (none for a choice
     * without a row: the game's own); none for a game with neither.
     */
    List<String> resolutionEnv(String choice) {
        List<String> env = new ArrayList<>();
        if (resolution.equals("window")) env.add("DM_WINDOW_SIZE=" + choice);
        else if (resolution.startsWith("scale:")) {
            for (String r : resolution.substring(6).split(",")) {
                int eq = r.indexOf('='), sl = r.indexOf('/');
                if (eq <= 0 || sl < eq || !r.substring(0, eq).equals(choice)) continue;
                env.add("DM_GRAPHICS_SCALE=" + r.substring(eq + 1, sl));
                env.add("DM_OPMODE=" + (r.substring(sl + 1).equals("handheld") ? 0 : 1));
                break;
            }
        }
        return env;
    }

    /** Whether any game of this APK has Game resolution (Settings shows its default only then) */
    static boolean anyResolution() { for (Profile p : all()) if (p.hasResolution()) return true; return false; }

    Profile(String titleId, String name, int shaderTotal, String shaderInputs, String builds, String reqs, String status) {
        this.reqs = reqs;
        this.status = status;
        this.titleId = titleId;
        this.name = name;
        this.shaderTotal = shaderTotal;
        this.shaderInputs = shaderInputs;
        this.builds = builds;
    }

    /** The profiles of a BuildConfig.NX_PROFILES table; a malformed line is skipped */
    static List<Profile> parse(String table) {
        List<Profile> out = new ArrayList<>();
        for (String line : table.split("\n")) {
            String[] c = line.split("\t", -1);
            if (c.length < 5 || !c[0].matches("[0-9A-F]{16}")) continue;
            int total;
            try { total = Integer.parseInt(c[2]); } catch (NumberFormatException e) { total = 0; }
            Profile p = new Profile(c[0], c[1].isEmpty() ? c[0] : c[1], total, c[3], c[4], c.length > 5 ? c[5] : "", c.length > 6 ? c[6] : "");
            p.delta = c.length > 7 ? c[7] : "";
            p.stamp = c.length > 8 ? c[8] : "";
            p.resolution = c.length > 9 ? c[9] : "";
            p.ndsr = c.length > 10 ? c[10] : "";
            p.scene = c.length > 11 ? c[11] : "";
            p.upscaler = c.length > 12 ? c[12] : "";
            p.foliage = c.length > 13 ? c[13] : "";
            p.fpsHold = c.length > 14 ? c[14] : "";
            p.release = c.length > 15 && c[15].matches("[0-9]{4}-[0-9]{2}-[0-9]{2}") ? c[15] : "";
            p.grass = c.length > 16 && c[16].matches("[0-9a-f]{16}(\\+[0-9a-f]{16})*") ? c[16] : "";
            p.plants = c.length > 17 && c[17].matches("[0-9a-f]{16}(\\+[0-9a-f]{16})*") ? c[17] : "";
            p.effects = c.length > 18 && c[18].matches(EFFECTS) ? c[18] : "";
            p.lowRamPart = c.length > 19 && c[19].matches("[0-9]{1,5}") ? c[19] : "";
            p.lowRamImg = c.length > 20 && c[20].matches("[0-9]{1,5}") ? c[20] : "";
            p.eventGate = c.length > 21 && c[21].matches("on|off") ? c[21] : "";
            p.imgPark = c.length > 22 && c[22].matches("[0-9]{1,3}") ? c[22] : "";
            p.imgSupersede = c.length > 23 && c[23].matches("on|off") ? c[23] : "";
            p.lowRamPool = c.length > 24 && c[24].matches("[0-9]{1,5}") ? c[24] : "";
            out.add(p);
        }
        return Collections.unmodifiableList(out);
    }

    private static List<Profile> all;

    /** The downloaded profiles' cache (filesDir/profiles: NxApp sets it in every process), null before: the APK's profiles alone */
    static volatile File cache;
    static volatile String cacheChain;   // and the shader chain its delta manifests must be of (BuildConfig.NX_DMSH_VK_CHAIN, set with it)


    /** The games this APK runs: its built-in profiles in build.gradle's order (the first is the default), with profile folders of {@link #userDir} overriding built-in entries of the same title ID or appended */
    static synchronized List<Profile> all() {
        if (all == null) {
            List<Profile> l = new ArrayList<>(parse(BuildConfig.NX_PROFILES));
            if (cache != null) for (String line : ProfileFetch.apply(cache, l, cacheChain)) System.err.println(line);   // logcat: System.err
            File udir = userDir();
            for (Profile u : user(udir)) {
                int built = -1;
                for (int i = 0; i < l.size(); i++) if (l.get(i).titleId.equals(u.titleId)) { built = i; break; }
                if (built >= 0) {
                    l.set(built, u);
                    System.err.println("profiles: " + u.titleId + ": external override active (" + new File(udir, u.titleId) + ")");
                } else {
                    l.add(u);
                }
            }
            all = Collections.unmodifiableList(l);
        }
        return all;
    }

    /** Reads the profile folders again (a folder added while the app runs: Add game, Refresh) */
    static synchronized void reload() { all = null; }

    /** Where profile folders of games not built into the APK go: &lt;shared storage&gt;/Switch2/profiles (the folder the games are in, MainActivity.SWITCH2_URI) */
    static File userDir() {
        String s = System.getenv("EXTERNAL_STORAGE");
        return new File(s != null && !s.isEmpty() ? s : "/storage/emulated/0", "Switch2/profiles");
    }

    /**
     * The profiles of a folder of profile folders (&lt;title ID&gt;/game.tsv), as build.gradle makes a built-in one: the name, the shader count (shader_map.tsv's rows),
     * the builds ("version module=build ID …" from the build rows) and what Game resolution sets (window_fn, res_levels or graphics_scale rows). Its shader inputs digest is
     * "unknown" (dmsh_chain.py computes it from Python; the launcher then checks a library by its path only), and it has no readiness rows or shader delta
     */
    static List<Profile> user(File dir) {
        List<Profile> out = new ArrayList<>();
        File[] ds = dir.listFiles();
        if (ds == null) return out;
        java.util.Arrays.sort(ds);
        for (File d : ds) {
            if (!d.getName().matches("[0-9A-F]{16}")) continue;
            Profile p = read(d, d.getName(), new File(d, "game.tsv"));
            if (p != null) out.add(p);
        }
        return out;
    }

    /** One profile folder's profile as user() reads it, from its game.tsv given (a downloaded copy elsewhere: ProfileFetch.apply) and the folder's shader_map.tsv; null without the file */
    static Profile read(File d, String id, File gameTsv) {
        List<String[]> rows = new ArrayList<>();
        try {
            for (String line : Files.readAllLines(gameTsv.toPath(), StandardCharsets.UTF_8)) {
                if (line.trim().isEmpty() || line.trim().startsWith("#")) continue;
                String[] c = line.split("\t");
                for (int i = 0; i < c.length; i++) c[i] = c[i].trim();
                rows.add(c);
            }
        } catch (IOException e) { return null; }
        String name = id, ndsrInput = "linear", scene = "", upscaler = "", fpsHold = "", release = "", lowRamPart = "", lowRamImg = "", lowRamPool = "", eventGate = "", imgPark = "", imgSupersede = "";
        List<String> presets = new ArrayList<>(), foliage = new ArrayList<>(), grass = new ArrayList<>(), plants = new ArrayList<>(), effects = new ArrayList<>();
        List<String> builds = new ArrayList<>(), scale = new ArrayList<>();
        boolean window = false;
        for (String[] c : rows) {
            if (c[0].equals("ndsr_input") && c.length > 1) ndsrInput = c[1];
            if (c[0].equals("ndsr_default") && c.length > 1 && c[1].equals("fsr")) upscaler = "fsr";
            if (c[0].equals("scene_scale_palette") && c.length > 1 && scene.isEmpty()) scene = c[1] + "/" + (c.length > 2 ? c[2] : "") + scene;
            if (c[0].equals("scene_preset") && c.length > 2) presets.add(c[1] + "=" + c[2]);
            if (c[0].equals("release") && c.length > 1 && c[1].matches("[0-9]{4}-[0-9]{2}-[0-9]{2}")) release = c[1];
            if (c[0].equals("low_ram_place_part_mb") && c.length > 1 && c[1].matches("[0-9]{1,5}")) lowRamPart = c[1];
            if (c[0].equals("low_ram_img_cache_max_mb") && c.length > 1 && c[1].matches("[0-9]{1,5}")) lowRamImg = c[1];
            if (c[0].equals("low_ram_app_pool_mb") && c.length > 1 && c[1].matches("[0-9]{1,5}")) lowRamPool = c[1];
            if (c[0].equals("fps_hold") && c.length > 1 && (c[1].equals("on") || c[1].equals("off"))) fpsHold = c[1];
            if (c[0].equals("img_park") && c.length > 1 && c[1].matches("[0-9]{1,3}")) imgPark = c[1];
            if (c[0].equals("img_supersede") && c.length > 1 && c[1].matches("on|off")) imgSupersede = c[1];
            if (c[0].equals("event_gate") && c.length > 1 && c[1].matches("on|off")) eventGate = c[1];
            if (c[0].equals("foliage_off") && c.length > 2 && c[1].matches("[A-Za-z0-9_]+") && c[2].matches("[A-Za-z_][A-Za-z0-9_]*(,[A-Za-z_][A-Za-z0-9_]*)*"))
                foliage.add(c[1] + "=" + c[2]);
            if (c[0].equals("grass_mesh") || c[0].equals("plant_mesh"))
                for (int i = 1; i < c.length; i++) for (String k : c[i].trim().split("\\s+")) if (k.matches("[0-9a-f]{16}")) (c[0].equals("grass_mesh") ? grass : plants).add(k);
            if (c[0].equals("graphics_off") && c.length > 3 && (c[1] + ":" + c[2] + ":" + c[3]).matches(EFFECT)) effects.add(c[1] + ":" + c[2] + ":" + c[3]);
            if (c[0].equals("name") && c.length > 1) name = c[1].replaceAll("[\\t\\n\\\\\"]", " ");
            else if (c[0].equals("build") && c.length > 3) {
                java.util.regex.Matcher m = java.util.regex.Pattern.compile("\\d+").matcher(c[1]);
                StringBuilder b = new StringBuilder(m.find() ? m.group() : c[1]);
                for (int i = 3; i < c.length; i++) b.append(' ').append(c[i]);
                builds.add(b.toString());
            } else if (c[0].equals("window_fn") || c[0].equals("res_levels")) window = true;   // res_levels: DM_WINDOW_SIZE caps the dynamic resolution
            else if (c[0].equals("graphics_scale") && c.length > 3) scale.add(c[1] + "=" + c[2] + "/" + c[3]);
        }
        int shaders = 0;
        boolean ndsr = false;
        try {
            for (String line : Files.readAllLines(new File(d, "shader_map.tsv").toPath(), StandardCharsets.UTF_8))
                if (!line.isEmpty() && !line.startsWith("#") && !line.startsWith("package\t")) { shaders++; ndsr |= line.contains("/agl_ndsr"); }
        } catch (IOException e) { /* no shader map yet: Prepare counts what the split finds */ }
        Profile p = new Profile(id, name, shaders, "unknown", String.join(";", builds), "", "bring-up");
        p.resolution = window ? "window" : scale.isEmpty() ? "" : "scale:" + String.join(",", scale);
        p.ndsr = ndsr ? ndsrInput : "";
        p.scene = scene.isEmpty() || presets.isEmpty() ? scene : scene + "/" + String.join("|", presets);
        p.upscaler = upscaler;
        p.foliage = String.join("|", foliage);
        p.grass = String.join("+", grass);
        p.plants = String.join("+", plants);
        p.effects = String.join("|", effects);
        p.fpsHold = fpsHold;
        p.lowRamPart = lowRamPart;
        p.lowRamImg = lowRamImg;
        p.lowRamPool = lowRamPool;
        p.eventGate = eventGate;
        p.imgPark = imgPark;
        p.imgSupersede = imgSupersede;
        p.release = release;
        return p;
    }

    /** One effect of Profile.effects, and the whole column */
    static final String EFFECT = "[a-z0-9_]+:(dispatch|draw):[0-9a-f]{16}(,[0-9a-f]{16})*", EFFECTS = EFFECT + "(\\|" + EFFECT + ")*";

    /** This APK's profile of a title ID, null when it has none */
    static Profile of(String titleId) {
        for (Profile p : all()) if (p.titleId.equals(titleId)) return p;
        return null;
    }

    /** The default game (the first): the graphics self-test runs its host */
    static Profile first() { return all().get(0); }

    /** Why this APK cannot run a title, in a sentence (null when it has its profile) */
    static String missing(String titleId, String what) {
        if (of(titleId) != null) return null;
        // The title IDs this APK runs, so a user with another game sees it is not supported (rather than a broken dump); IDs only, no game names
        List<String> ids = new ArrayList<>();
        for (Profile p : all()) ids.add(p.titleId);
        return (what == null ? titleId : what + " (" + titleId + ")") + " is not supported by this app: this game, or this region's version of it, has no game profile."
                + " Supported title IDs: " + String.join(", ", ids) + ". (A profile can be added in " + userDir() + "/" + titleId + ": game.tsv and its tables, as in the repository's dm/games.)";
    }

    /** A version of a dump in words: 0 is the base game itself (no update installed; Mario Kart World 1.8.0's supported build), any other an update */
    static String versionName(long version) { return version == 0 ? "the base game" : "update " + version; }

    /** Which versions of this game the APK supports, as a sentence for a dump it refuses (DumpCheck): its builds' versions (buildMap) */
    String supported() {
        List<String> all = new ArrayList<>();
        int ups = 0;
        for (Long v : buildMap().keySet()) {
            if (v == 0) all.add(0, "the base game (no update)");
            else { all.add("update " + v); ups++; }
        }
        return "This app supports " + name + " (" + titleId + ") as " + String.join(" or ", all) + " only: "
                + (ups == 0 ? "dump the game without an update." : "dump the game with " + (ups == 1 ? "that update" : "one of those updates") + " installed.");
    }

    /** The profile's builds: version → module → build ID (the first 16 bytes, lower case, as game.tsv writes them) */
    Map<Long, Map<String, String>> buildMap() {
        Map<Long, Map<String, String>> out = new LinkedHashMap<>();
        for (String b : builds.split(";")) {
            String[] c = b.trim().split(" ");
            if (c.length < 2 || !c[0].matches("\\d+")) continue;
            Map<String, String> m = new LinkedHashMap<>();
            for (int i = 1; i < c.length; i++) {
                int eq = c[i].indexOf('=');
                if (eq > 0) m.put(c[i].substring(0, eq), c[i].substring(eq + 1).toLowerCase(Locale.ROOT));
            }
            out.put(Long.parseLong(c[0]), m);
        }
        return out;
    }
}
