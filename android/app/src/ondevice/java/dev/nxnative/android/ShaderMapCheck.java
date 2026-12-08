package dev.nxnative.android;

import java.io.File;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Compares a device split's {@code shader_map.tsv} against the profile's {@code shader_map.tsv}.
 * Accepts an exact match or a non-empty clean subset missing only optional DLC rows ({@code /aoc/…}
 * or {@code shader_optional.tsv}), while rejecting any extra/unknown key, any row value mismatch,
 * or any missing non-optional shader.
 */
final class ShaderMapCheck {
    private ShaderMapCheck() {}

    static final class Row {
        final String pkg;
        final int index;
        final String stage;
        final String key;
        final String source;

        Row(String pkg, int index, String stage, String key, String source) {
            this.pkg = pkg;
            this.index = index;
            this.stage = stage;
            this.key = key;
            this.source = source;
        }
    }

    static final class Result {
        final boolean ok;
        final int haveCount;
        final int wantCount;
        final List<String> absentKeys;
        final String error;

        private Result(boolean ok, int haveCount, int wantCount, List<String> absentKeys, String error) {
            this.ok = ok;
            this.haveCount = haveCount;
            this.wantCount = wantCount;
            this.absentKeys = absentKeys;
            this.error = error;
        }

        static Result ok(int haveCount, int wantCount, List<String> absentKeys) {
            return new Result(true, haveCount, wantCount, Collections.unmodifiableList(absentKeys), null);
        }

        static Result fail(int haveCount, int wantCount, String error) {
            return new Result(false, haveCount, wantCount, Collections.emptyList(), error);
        }
    }

    static Result check(File wantFile, File haveFile) throws IOException {
        byte[] wantBytes = Files.readAllBytes(wantFile.toPath());
        byte[] haveBytes = Files.readAllBytes(haveFile.toPath());
        File optFile = wantFile.getParentFile() == null ? null : new File(wantFile.getParentFile(), "shader_optional.tsv");
        Set<String> optional = optFile != null && optFile.isFile() ? parseOptional(Files.readAllBytes(optFile.toPath())) : Collections.emptySet();
        return check(wantBytes, haveBytes, optional);
    }

    static Result check(byte[] wantBytes, byte[] haveBytes, Set<String> optionalKeys) {
        List<Row> wantRows;
        Map<String, Row> wantByKey = new LinkedHashMap<>();
        try {
            wantRows = parse(wantBytes, wantByKey);
        } catch (IllegalArgumentException e) {
            return Result.fail(0, 0, "invalid profile shader_map.tsv: " + e.getMessage());
        }
        if (wantRows.isEmpty()) {
            return Result.fail(0, 0, "profile shader_map.tsv has no shaders");
        }

        List<Row> haveRows;
        Map<String, Row> haveByKey = new LinkedHashMap<>();
        try {
            haveRows = parse(haveBytes, haveByKey);
        } catch (IllegalArgumentException e) {
            return Result.fail(0, wantRows.size(), e.getMessage());
        }
        if (haveRows.isEmpty()) {
            return Result.fail(0, wantRows.size(), "dump shader_map.tsv is empty");
        }

        for (Row h : haveRows) {
            Row w = wantByKey.get(h.key);
            if (w == null) {
                return Result.fail(haveRows.size(), wantRows.size(), "extra/unknown shader key " + h.key);
            }
            if (!h.pkg.equals(w.pkg) || !h.stage.equals(w.stage) || !h.source.equals(w.source)) {
                return Result.fail(haveRows.size(), wantRows.size(), "row differs for key " + h.key);
            }
        }

        Map<String, List<Row>> wantByPkg = new HashMap<>();
        Set<String> pkgsWithAbsent = new HashSet<>();
        for (Row w : wantRows) {
            if (haveByKey.containsKey(w.key)) {
                wantByPkg.computeIfAbsent(w.pkg, k -> new ArrayList<>()).add(w);
            } else {
                pkgsWithAbsent.add(w.pkg);
            }
        }
        Map<String, List<Row>> haveByPkg = new HashMap<>();
        for (Row h : haveRows) {
            haveByPkg.computeIfAbsent(h.pkg, k -> new ArrayList<>()).add(h);
        }
        for (Map.Entry<String, List<Row>> e : haveByPkg.entrySet()) {
            List<Row> hList = e.getValue();
            List<Row> wList = wantByPkg.get(e.getKey());
            if (wList == null || hList.size() != wList.size()) {
                return Result.fail(haveRows.size(), wantRows.size(), "package count mismatch for " + e.getKey());
            }
            boolean pkgHadAbsent = pkgsWithAbsent.contains(e.getKey());
            for (int i = 0; i < hList.size(); i++) {
                Row h = hList.get(i), w = wList.get(i);
                if (!h.key.equals(w.key) || (!pkgHadAbsent ? h.index != w.index : h.index != i)) {
                    return Result.fail(haveRows.size(), wantRows.size(), "index mismatch for key " + h.key);
                }
            }
        }

        List<String> absent = new ArrayList<>();
        List<String> nonOptional = new ArrayList<>();
        for (Row w : wantRows) {
            if (!haveByKey.containsKey(w.key)) {
                absent.add(w.key);
                if (!isOptional(w, optionalKeys)) {
                    nonOptional.add(w.key);
                }
            }
        }
        if (!nonOptional.isEmpty()) {
            return Result.fail(haveRows.size(), wantRows.size(),
                    "missing " + nonOptional.size() + " required shader(s) of " + wantRows.size() + " (e.g. " + nonOptional.get(0) + ")");
        }
        Collections.sort(absent);
        return Result.ok(haveRows.size(), wantRows.size(), absent);
    }

    static boolean isOptional(Row r, Set<String> optionalKeys) {
        return r.source.startsWith("/aoc/") || r.source.startsWith("aoc/")
                || (optionalKeys != null && optionalKeys.contains(r.key));
    }

    static Set<String> parseOptional(byte[] bytes) {
        Set<String> out = new HashSet<>();
        String text = new String(bytes, StandardCharsets.UTF_8);
        for (String line : text.split("\n", -1)) {
            if (!line.isEmpty() && line.charAt(line.length() - 1) == '\r') {
                line = line.substring(0, line.length() - 1);
            }
            String trimmed = line.trim();
            if (trimmed.isEmpty() || trimmed.startsWith("#")) continue;
            int tab = line.indexOf('\t');
            String k = (tab >= 0 ? line.substring(0, tab) : line).trim();
            if (!k.isEmpty()) out.add(k);
        }
        return out;
    }

    private static List<Row> parse(byte[] bytes, Map<String, Row> byKey) {
        String text = new String(bytes, StandardCharsets.UTF_8);
        List<Row> rows = new ArrayList<>();
        int lineNo = 0;
        for (String line : text.split("\n", -1)) {
            lineNo++;
            if (!line.isEmpty() && line.charAt(line.length() - 1) == '\r') {
                line = line.substring(0, line.length() - 1);
            }
            if (line.trim().isEmpty() || line.startsWith("#")) continue;
            String[] c = line.split("\t", -1);
            if (c.length == 5 && "package".equals(c[0]) && "dm_ctl_sha16".equals(c[3])) continue;
            if (c.length != 5 || !c[0].endsWith(".bin") || c[2].isEmpty() || c[3].isEmpty() || c[4].isEmpty()) {
                throw new IllegalArgumentException("malformed row at line " + lineNo);
            }
            int idx;
            try {
                if (c[1].isEmpty() || c[1].charAt(0) == '-') throw new NumberFormatException();
                idx = Integer.parseInt(c[1]);
            } catch (NumberFormatException e) {
                throw new IllegalArgumentException("invalid index at line " + lineNo);
            }
            Row r = new Row(c[0], idx, c[2], c[3], c[4]);
            if (byKey.put(r.key, r) != null) {
                throw new IllegalArgumentException("duplicate key " + r.key);
            }
            rows.add(r);
        }
        return rows;
    }
}
