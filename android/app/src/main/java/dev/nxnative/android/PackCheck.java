package dev.nxnative.android;

import android.content.Context;

import java.io.File;
import java.io.FileInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.security.MessageDigest;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.zip.ZipEntry;
import java.util.zip.ZipInputStream;

/**
 * Whether a pack folder fits the picked game folder and this APK, in three parts, each with a sentence the user can act on:
 * <ul>
 * <li>{@link #build}: the pack is of the game build in the folder. pack.tsv's version and its build rows (main=…, sdk=…: the NSO build IDs the code was rewritten
 *     from) against the folder's update of that version, and that build against the builds this APK's host of that game supports (game.tsv build rows, Profile.buildMap).
 *     A mismatch means the rewritten code is of another game version: the game would crash, so the launcher does not start it and offers Prepare again.</li>
 * <li>{@link #shaders}: the pack has this APK's shader library (Pack.libraryProblem).</li>
 * <li>{@link #code} (slower: hashes the modules, so it runs off the main thread): the pack's code was rewritten by this APK's rewriter. The key
 *     scripts/pack_android.py writes as &lt;module&gt;.android.key (rewrite_key: the rewriter's files, the module, the profile's patches.py, another profile's
 *     patches.py that names the module's build, and game.tsv's build rows: RewriteKey, which also accepts the earlier formula's key of the same rewrite, and a key
 *     made with an earlier rewriter file of identical output, dm/tools/rewriter_equiv) is
 *     computed here from the tools in the APK (assets/pack/tools.zip) and the folder's module. Another key is not an error: a pack made by an earlier commit
 *     usually runs; the card says so and Prepare again brings the code up to date (the shaders are kept).</li>
 * <li>{@link #mods} (part of {@link #blocking}): the pack's code has the exefs patches the mods folder has for it now (ExefsMods; android/README.md "Mods (exefs
 *     patches)"). A changed set of mods means code without them: Prepare again rewrites the modules whose mods changed.</li>
 * </ul>
 */
final class PackCheck {
    private PackCheck() {}

    /** The folder's modules of the pack's version: updates/&lt;version&gt;/exefs/&lt;module&gt; (version 0: base/exefs; a one-version folder: exefs/) */
    static File module(File game, String version, String m) {
        File f = "0".equals(version) ? new File(game, "base/exefs/" + m) : new File(game, "updates/" + version + "/exefs/" + m);
        if (f.isFile()) return f;
        File g = new File(game, "exefs/" + m);
        return g.isFile() ? g : f;
    }

    /**
     * A module of the pack's version in a game: a file of a folder (module), or a file of a .nup's package (update/&lt;version&gt;, base for 0).
     * label names it in messages as the folder's relative path does ("updates/458752/exefs/main", "update/458752/exefs/main" in a .nup)
     */
    static final class Mod {
        final File file;        // a folder's file
        final Nup nup;          // or a .nup's
        final Nup.Node node;
        final String label;
        final String error;     // the .nup could not be read

        private Mod(File file, Nup nup, Nup.Node node, String label, String error) { this.file = file; this.nup = nup; this.node = node; this.label = label; this.error = error; }

        boolean exists() { return file != null ? file.isFile() : node != null && !node.dir; }

        /**
         * One read of a .nup's module at a time, in all threads. Each card of the library checks its pack on its own thread, and a .nup's module is read whole into the heap
         * (Ocarina of Time's main: 105 MB decompressed beside its compressed bytes): a few at once passed the 512 MB a large heap has, and the launcher died with
         * OutOfMemoryError while a library of .nup games was checked after an app update
         */
        private static final Object NUP_READ = new Object();

        /** The first n bytes (fewer when it is shorter) */
        byte[] head(int n) throws IOException {
            if (error != null) throw new IOException(error);
            if (nup != null) synchronized (NUP_READ) { return nup.read(node, n); }
            try (java.io.RandomAccessFile r = new java.io.RandomAccessFile(file, "r")) {
                byte[] b = new byte[(int) Math.min(n, r.length())];
                r.readFully(b);
                return b;
            }
        }

        /** Its bytes into the hash */
        void hash(MessageDigest h) throws IOException {
            if (error != null) throw new IOException(error);
            if (nup != null) { synchronized (NUP_READ) { h.update(nup.read(node, -1)); } return; }
            try (InputStream in = new FileInputStream(file)) {
                byte[] buf = new byte[1 << 16];
                int k;
                while ((k = in.read(buf)) > 0) h.update(buf, 0, k);
            }
        }

        /** What changes when it changes (the code check's cache) */
        String stamp() {
            if (file != null) return file.length() + ":" + file.lastModified();
            return nup == null ? "none" : nup.file.length() + ":" + nup.file.lastModified() + ":" + label;
        }
    }

    static Mod mod(File game, String version, String m) {
        if (!Nup.isNup(game)) {
            File f = module(game, version, m);
            return new Mod(f, null, null, rel(game, f), null);
        }
        long v;
        try { v = Long.parseLong(version); } catch (NumberFormatException e) { v = -1; }
        String sel = v < 0 ? "update/" + version : Nup.versionSelector(v), label = sel + "/exefs/" + m;
        try {
            Nup n = Nup.open(game);
            Nup.Pkg p = n.find(sel);
            return new Mod(null, n, p == null ? null : n.lookup(p, "exefs/" + m), label, null);
        } catch (IOException e) {
            return new Mod(null, null, null, label, e.getMessage());
        }
    }

    /** The pack's build rows: module → build ID (32 hex digits, as pack_android.py writes them) */
    static Map<String, String> builds(Pack p) {
        Map<String, String> out = new LinkedHashMap<>();
        for (String b : p.builds) {
            int eq = b.indexOf('=');
            if (eq > 0) out.put(b.substring(0, eq), b.substring(eq + 1).toLowerCase(Locale.ROOT));
        }
        return out;
    }

    /**
     * null when the pack's code can be started with the game folder, else why not: a module whose rewrite did not finish (no key file: Pack.unfinishedModule),
     * a job rewriting this pack's code now or stopped while it did (the job beside the dump, or the one the launcher shows), or code of another game build (build).
     * The judge of which pack is the game's (PackFind) and of an import: a pack whose mods changed is still the game's, and Prepare again rewrites it in place
     */
    static String blocking(Context c, Pack p, File game) {
        String m = p.unfinishedModule();
        if (m != null) return c.getString(R.string.s2l_check_unfinished, m);
        Job j = rewriting(c, p.dir, game, p.titleId);
        if (j != null) return c.getString(R.string.s2l_check_rewriting, j.name(), j.statusText(c, false));
        return build(c, p, game);
    }

    /** blocking, then mods: null when the pack's code can be started as the game and its mods are now (Play, a launch, Prepare's choice to rewrite the code) */
    static String playBlocking(Context c, Pack p, File game) {
        String b = blocking(c, p, game);
        return b != null ? b : mods(c, p, game);
    }

    /** The mods folder the rewrite step reads (PackService: DM_MODS_DIR): &lt;Switch2&gt;/Mods beside the profiles (ExefsMods.root) */
    static File modsRoot() { return ExefsMods.root(Profile.userDir()); }

    /**
     * null when every module's code was rewritten with the exefs patches the mods folder has for it now (the " mods=" part of its key against ExefsMods.digest),
     * else why not: a mod added, removed, turned off or changed since. The old code would play without the mod (or with the old one), so Prepare again rewrites
     * the modules whose mods changed. Cheap (the NSO headers and the patch files): no tools needed
     */
    static String mods(Context c, Pack p, File game) {
        File root = modsRoot();
        for (String m : p.modules) {
            File kf = new File(p.dir, m + ".android.key");
            Mod nso = mod(game, p.version, m);
            if (!kf.isFile() || !nso.exists()) continue;   // unfinished or another build: blocking says so
            try {
                String have = ExefsMods.keyPart(new String(Files.readAllBytes(kf.toPath()), StandardCharsets.UTF_8).trim());
                String want = ExefsMods.digest(ExefsMods.find(root, p.titleId, DumpCheck.nsoBuildId(nso.head(0x60), m)));
                String name = p.name.isEmpty() ? p.titleId : p.name;
                if (!have.equals(want))
                    return want.isEmpty() ? c.getString(R.string.s2l_check_mods_gone, name, m)
                            : have.isEmpty() ? c.getString(R.string.s2l_check_mods_new, name, m, root + "/" + p.titleId) : c.getString(R.string.s2l_check_mods_changed, name, m);
            } catch (IOException e) {
                return c.getString(R.string.s2l_check_mods_unreadable, m, String.valueOf(e.getMessage()));
            }
        }
        return null;
    }

    /** The job that is rewriting the code of this pack folder or stopped while it did (its rewrite step is running in job.json), else null */
    static Job rewriting(Context c, File packDir, File game, String titleId) {
        File[] cands = {Job.remembered(c), Job.fileOf(DumpCheck.workOf(game, titleId))};
        for (File f : cands) {
            if (f == null || !f.isFile()) continue;
            try {
                Job j = Job.read(f);
                if (j.pack().getAbsolutePath().equals(packDir.getAbsolutePath()) && !"done".equals(j.state()) && "running".equals(j.stepState("rewrite"))) return j;
            } catch (IOException e) {
                // not a job of this app's format: it rewrites nothing
            }
        }
        return null;
    }

    /** null when the pack's code is of the game build in the folder and of a build this APK supports, else why not (one or two sentences) */
    static String build(Context c, Pack p, File game) {
        Map<String, String> want = builds(p);
        if (want.isEmpty()) return null;   // a pack from before the build rows: nothing to compare
        String name = p.name.isEmpty() ? p.titleId : p.name;
        for (Map.Entry<String, String> e : want.entrySet()) {
            Mod nso = mod(game, p.version, e.getKey());
            if (nso.error != null) return nso.error;
            if (!nso.exists())
                return c.getString(nso.nup != null ? R.string.s2l_check_no_module_nup : R.string.s2l_check_no_module_folder, name, p.version, nso.label);
            String id;
            try {
                id = DumpCheck.nsoBuildId(nso.head(0x60), e.getKey());
            } catch (IOException ex) {
                return c.getString(R.string.s2l_check_unreadable, nso.label, String.valueOf(ex.getMessage()));
            }
            if (!id.startsWith(e.getValue()))
                return c.getString(R.string.s2l_check_other_build, name, e.getKey(), e.getValue().substring(0, 12), id.substring(0, 12), p.version);
        }
        Profile prof = Profile.of(p.titleId);
        Map<Long, Map<String, String>> sup = prof == null ? Map.of() : prof.buildMap();
        if (!sup.isEmpty()) {
            // a supported build is known by its modules, not the version number it was dumped under (DumpCheck: Mario Kart World's 1.8.0 is the profile's
            // version 0 and another dump's update 917504): any row whose modules are the pack's
            boolean ok = false;
            for (Map<String, String> row : sup.values()) {
                boolean match = !row.isEmpty();
                for (Map.Entry<String, String> e : row.entrySet()) {
                    String have = want.get(e.getKey());
                    if (have == null || (!have.startsWith(e.getValue()) && !e.getValue().startsWith(have))) match = false;
                }
                if (match) { ok = true; break; }
            }
            if (!ok) {
                StringBuilder s = new StringBuilder();
                for (Long v : sup.keySet()) s.append(s.length() == 0 ? "" : ", ").append(v);
                return c.getString(R.string.s2l_check_unsupported_update, name, p.version, s.toString());
            }
        }
        return null;
    }

    private static String rel(File game, File f) {
        String g = game.getPath() + "/", p = f.getPath();
        return p.startsWith(g) ? p.substring(g.length()) : p;
    }

    /** null when the pack has this APK's shader library, else why not */
    static String shaders(File packDir, String titleId) { return Pack.libraryProblem(packDir, titleId); }

    /** Pack.libraryProblem in the interface's language: null when the pack has this APK's shader library, else why not */
    static String libraryProblem(Context c, File packDir, String titleId) {
        String[] p = Pack.libraryIssue(packDir, titleId);
        if (p == null) return null;
        switch (p[0]) {
            case Pack.LIB_UNREADABLE: return c.getString(R.string.s2l_lib_unreadable, p[1], p[2]);
            case Pack.LIB_INPUTS: return c.getString(R.string.s2l_lib_inputs, p[1], p[2]);
            case Pack.LIB_NONE: return c.getString(R.string.s2l_lib_none, p[1], p[2]);
            default: return c.getString(R.string.s2l_lib_version, p[1], p[2], p[3]);
        }
    }

    /** Profile.missing in the interface's language: null when this APK has the title's profile, else why the game (what: its name, null for none) is refused */
    static String unsupported(Context c, String titleId, String what) {
        if (Profile.of(titleId) != null) return null;
        java.util.List<String> ids = new java.util.ArrayList<>();
        for (Profile p : Profile.all()) ids.add(p.titleId);
        return c.getString(R.string.s2l_unsupported, what == null ? titleId : what + " (" + titleId + ")", String.join(", ", ids), Profile.userDir() + "/" + titleId);
    }

    // ---- The rewriter's key (slow: off the main thread) ----

    private static final Map<String, Boolean> codeCache = new HashMap<>();
    private static Map<String, byte[]> tools;   // the rewriter's files from the APK's tools.zip, by repository path

    /**
     * True when every module's &lt;module&gt;.android.key in the pack is the key this APK's rewriter makes from the folder's module, false when one differs,
     * null when it cannot be told (no tools in this APK, or no key file). Cached by the files' sizes and times.
     */
    static Boolean code(Context c, Pack p, File game) {
        String[] mods = p.modules;
        StringBuilder id = new StringBuilder(p.dir.getPath()).append('|').append(game.getPath());
        for (String m : mods) {
            File k = new File(p.dir, m + ".android.key");
            id.append('|').append(k.length()).append(':').append(k.lastModified()).append(':').append(mod(game, p.version, m).stamp());
        }
        id.append('|').append(ExefsMods.stamp(modsRoot(), p.titleId));
        File gt = new File(p.dir, "game.tsv");   // the pack's copy: an earlier formula's key may have been made with it (RewriteKey)
        id.append('|').append(gt.length()).append(':').append(gt.lastModified());
        File extDir = new File(Profile.userDir(), p.titleId);
        File extGt = new File(extDir, "game.tsv"), extPatches = new File(extDir, "patches.py");
        id.append('|').append(extGt.length()).append(':').append(extGt.lastModified())
                .append(':').append(extPatches.length()).append(':').append(extPatches.lastModified());
        synchronized (codeCache) {
            if (codeCache.containsKey(id.toString())) return codeCache.get(id.toString());
        }
        Boolean r = codeNow(c, p, game);
        synchronized (codeCache) { codeCache.put(id.toString(), r); }
        return r;
    }

    private static Boolean codeNow(Context c, Pack p, File game) {
        Map<String, byte[]> t = tools(c);
        if (t == null) return null;
        String gd = "dm/games/" + p.titleId + "/";
        File extDir = new File(Profile.userDir(), p.titleId);
        File extGt = new File(extDir, "game.tsv"), extPatches = new File(extDir, "patches.py");
        if (extGt.isFile() || extPatches.isFile()) {
            t = new HashMap<>(t);
            try {
                if (extGt.isFile()) t.put(gd + "game.tsv", Files.readAllBytes(extGt.toPath()));
                if (extPatches.isFile()) t.put(gd + "patches.py", Files.readAllBytes(extPatches.toPath()));
            } catch (IOException e) {
                return null;
            }
        }
        if (!t.containsKey(gd + "game.tsv")) return null;   // the APK carries the profiles of its own games only: another game's pack is not this APK's to judge
        byte[] packGt = null;   // the game.tsv the pack was made with (pack_android.py copies it after the rewrite): an earlier formula's key counts with it (RewriteKey)
        File gtf = new File(p.dir, "game.tsv");
        if (gtf.isFile()) {
            try { packGt = Files.readAllBytes(gtf.toPath()); } catch (IOException e) { packGt = null; }
        }
        for (String m : p.modules) {
            File kf = new File(p.dir, m + ".android.key");
            Mod nso = mod(game, p.version, m);
            if (!kf.isFile() || !nso.exists()) return null;
            try {
                String have = new String(Files.readAllBytes(kf.toPath()), StandardCharsets.UTF_8).trim();
                String bid = DumpCheck.nsoBuildId(nso.head(0x60), m);
                List<ExefsMods.Entry> mods = ExefsMods.find(modsRoot(), p.titleId, bid);
                String suffix = " target=android" + (mods.isEmpty() ? "" : " mods=" + ExefsMods.digest(mods));
                String[] rw = BuildConfig.NX_REWRITER.split(" ");
                // this APK's rewriter first (one pass over the module); a pack of an earlier one also with its equivalent files (dm/tools/rewriter_equiv)
                if (!RewriteKey.keys(t, rw, !mods.isEmpty(), gd, m, nso::hash, bid.substring(0, 32), suffix, packGt, false).contains(have)
                        && !RewriteKey.keys(t, rw, !mods.isEmpty(), gd, m, nso::hash, bid.substring(0, 32), suffix, packGt, true).contains(have)) return false;
            } catch (IOException e) {
                return null;
            }
        }
        return true;
    }

    /** dm/tools/*.py, dm/tools/rewriter_equiv/* (RewriteKey.EQUIV) and dm/games/&lt;id&gt;/{patches.py,game.tsv} from assets/pack/tools.zip; null without it (-PnxPackEngine=fake) */
    private static synchronized Map<String, byte[]> tools(Context c) {
        if (tools != null) return tools;
        Map<String, byte[]> out = new HashMap<>();
        try (InputStream in = c.getAssets().open("pack/tools.zip"); ZipInputStream z = new ZipInputStream(in)) {
            ZipEntry e;
            while ((e = z.getNextEntry()) != null) {
                String n = e.getName();
                boolean want = n.startsWith("dm/tools/") && n.indexOf('/', 9) < 0 || n.startsWith(RewriteKey.EQUIV) && n.indexOf('/', RewriteKey.EQUIV.length()) < 0
                        || n.startsWith("dm/games/") && (n.endsWith("/patches.py") || n.endsWith("/game.tsv"));
                if (want && !e.isDirectory()) out.put(n, z.readAllBytes());
            }
        } catch (IOException e) {
            return null;
        }
        tools = out;
        return tools;
    }
}
