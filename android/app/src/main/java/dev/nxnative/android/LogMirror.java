package dev.nxnative.android;

import android.content.ContentResolver;
import android.content.ContentUris;
import android.content.ContentValues;
import android.content.Context;
import android.database.Cursor;
import android.net.Uri;
import android.os.Build;
import android.os.Environment;
import android.os.ParcelFileDescriptor;
import android.provider.MediaStore;

import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.nio.ByteBuffer;
import java.nio.channels.FileChannel;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;

/**
 * Derives a short sanitized driver tag for log filenames and mirrors per-run logs
 * and digests to public Download/Swap2-Logs/ via MediaStore.Downloads (API 29+).
 */
final class LogMirror {
    private static final int MAX_DRIVER_TAG = 32;

    private static String relDir() { return Environment.DIRECTORY_DOWNLOADS + "/Swap2-Logs"; }

    private static final class State {
        Uri uri;
        long syncedBytes;
    }

    private static final Map<String, State> STATES = new HashMap<>();
    private static final ExecutorService EXEC = Executors.newSingleThreadExecutor(r -> {
        Thread t = new Thread(r, "log-mirror");
        t.setDaemon(true);
        return t;
    });

    private LogMirror() {}

    /** Derives a sanitized short driver tag from the active DM_VK_DRIVER entry in env, or "System". */
    static String driverTag(List<String> env) {
        String active = null;
        if (env != null) {
            for (String kv : env) {
                if (kv != null && kv.startsWith("DM_VK_DRIVER=")) active = kv.substring("DM_VK_DRIVER=".length()).trim();
            }
        }
        if (active == null || active.isEmpty() || "system".equalsIgnoreCase(active)) return "System";
        String base = new File(active).getName();
        if (base.isEmpty()) return "System";
        return sanitizeDriverTag(base);
    }

    static String sanitizeDriverTag(String raw) {
        if (raw == null) return "System";
        String s = raw.replaceAll("[^A-Za-z0-9]+", "_").replaceAll("^_+|_+$", "");
        if (s.length() > MAX_DRIVER_TAG) s = s.substring(0, MAX_DRIVER_TAG).replaceAll("_+$", "");
        return s.isEmpty() ? "Custom" : s;
    }

    static void syncAsync(Context c, File src) {
        if (c == null || src == null || Build.VERSION.SDK_INT < Build.VERSION_CODES.Q) return;
        Context app = c.getApplicationContext();
        try { EXEC.execute(() -> syncNow(app, src)); } catch (RuntimeException ignored) {}
    }

    static void syncBlocking(Context c, File src, long timeoutMs) {
        if (c == null || src == null || Build.VERSION.SDK_INT < Build.VERSION_CODES.Q) return;
        Context app = c.getApplicationContext();
        try {
            Future<?> f = EXEC.submit(() -> syncNow(app, src));
            f.get(timeoutMs, TimeUnit.MILLISECONDS);
        } catch (Exception ignored) { /* best-effort mirror; internal log remains intact */ }
    }

    static synchronized void syncNow(Context c, File src) {
        if (c == null || src == null || !src.isFile() || Build.VERSION.SDK_INT < Build.VERSION_CODES.Q) return;
        Context app = c.getApplicationContext();
        ContentResolver cr = app.getContentResolver();
        String key = src.getAbsolutePath();
        State st = STATES.get(key);
        if (st == null) { st = new State(); STATES.put(key, st); }
        try {
            long len = src.length();
            if (st.uri != null && st.syncedBytes > 0 && len == st.syncedBytes) return;
            if (st.uri == null) st.uri = findOrCreate(cr, src.getName());
            if (st.uri == null) return;
            if (!writeMirror(cr, st, src, len)) {
                st.uri = findOrCreate(cr, src.getName());
                st.syncedBytes = 0;
                if (st.uri != null) writeMirror(cr, st, src, len);
            }
        } catch (Throwable e) {
            android.util.Log.w("Swap2Native", "log mirror failed for " + src.getName() + ": " + e);
        }
    }

    private static Uri findOrCreate(ContentResolver cr, String displayName) {
        Uri existing = findExisting(cr, displayName);
        if (existing != null) return existing;
        ContentValues cv = new ContentValues();
        cv.put(MediaStore.Downloads.DISPLAY_NAME, displayName);
        cv.put(MediaStore.Downloads.MIME_TYPE, "text/plain");
        cv.put(MediaStore.Downloads.RELATIVE_PATH, relDir());
        return cr.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, cv);
    }

    private static Uri findExisting(ContentResolver cr, String displayName) {
        String rel = relDir();
        String sel = MediaStore.Downloads.DISPLAY_NAME + "=? AND ("
                + MediaStore.Downloads.RELATIVE_PATH + "=? OR "
                + MediaStore.Downloads.RELATIVE_PATH + "=?)";
        String[] args = {displayName, rel, rel + "/"};
        try (Cursor q = cr.query(MediaStore.Downloads.EXTERNAL_CONTENT_URI,
                new String[] {MediaStore.Downloads._ID}, sel, args, null)) {
            if (q != null && q.moveToFirst()) {
                return ContentUris.withAppendedId(MediaStore.Downloads.EXTERNAL_CONTENT_URI, q.getLong(0));
            }
        } catch (RuntimeException ignored) {}
        return null;
    }

    private static boolean writeMirror(ContentResolver cr, State st, File src, long srcLen) {
        if (st.syncedBytes > 0 && srcLen > st.syncedBytes) {
            try (ParcelFileDescriptor pfd = cr.openFileDescriptor(st.uri, "rw")) {
                if (pfd != null && pfd.getStatSize() == st.syncedBytes) {
                    copyAppend(src, st.syncedBytes, srcLen, pfd);
                    st.syncedBytes = srcLen;
                    return true;
                }
            } catch (IOException | RuntimeException ignored) {
                // Fall back to full rewrite if "rw" or append is unsupported.
            }
        }
        try (OutputStream out = openTruncated(cr, st.uri); FileInputStream in = new FileInputStream(src)) {
            if (out == null) return false;
            byte[] buf = new byte[16384];
            long copied = 0;
            for (int n; (n = in.read(buf)) > 0; ) {
                out.write(buf, 0, n);
                copied += n;
            }
            out.flush();
            if (out instanceof FileOutputStream) {
                try { ((FileOutputStream) out).getFD().sync(); } catch (IOException ignored) {}
            }
            st.syncedBytes = copied;
            return true;
        } catch (IOException | RuntimeException e) {
            st.uri = null;
            st.syncedBytes = 0;
            return false;
        }
    }

    private static void copyAppend(File src, long from, long to, ParcelFileDescriptor pfd) throws IOException {
        try (FileInputStream in = new FileInputStream(src);
             FileChannel inCh = in.getChannel();
             FileOutputStream out = new FileOutputStream(pfd.getFileDescriptor());
             FileChannel outCh = out.getChannel()) {
            inCh.position(from);
            outCh.position(from);
            ByteBuffer buf = ByteBuffer.allocate(16384);
            long left = to - from;
            while (left > 0) {
                buf.clear();
                if (left < buf.limit()) buf.limit((int) left);
                int r = inCh.read(buf);
                if (r <= 0) break;
                buf.flip();
                while (buf.hasRemaining()) outCh.write(buf);
                left -= r;
            }
            outCh.force(true);
        }
    }

    private static OutputStream openTruncated(ContentResolver cr, Uri uri) throws IOException {
        try { return cr.openOutputStream(uri, "wt"); }
        catch (IllegalArgumentException e) { return cr.openOutputStream(uri, "w"); }
    }
}
