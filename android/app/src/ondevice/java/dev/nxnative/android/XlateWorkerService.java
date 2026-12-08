package dev.nxnative.android;

import android.app.Service;
import android.content.Intent;
import android.os.Bundle;
import android.os.Handler;
import android.os.IBinder;
import android.os.Looper;
import android.os.Message;
import android.os.Messenger;
import android.os.Process;
import android.os.RemoteException;
import android.os.SystemClock;
import android.util.Log;

import java.io.File;
import java.io.IOException;
import java.io.RandomAccessFile;
import java.nio.charset.StandardCharsets;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Bound worker service for sharded Step 4 shader translation in its own process (:xlate0..:xlate5).
 * Each process hosts its own embedded CPython + libdmsh_xlate.so + libSPIRV-Tools-shared.so.
 */
public class XlateWorkerService extends Service {
    public static final class W0 extends XlateWorkerService {}
    public static final class W1 extends XlateWorkerService {}
    public static final class W2 extends XlateWorkerService {}
    public static final class W3 extends XlateWorkerService {}
    public static final class W4 extends XlateWorkerService {}
    public static final class W5 extends XlateWorkerService {}

    static final int MSG_RUN = 1, MSG_INTERRUPT = 2, MSG_PROGRESS = 3, MSG_DONE = 4;
    static final String EXTRA_ENV = "env", EXTRA_ARGV = "argv", EXTRA_LOG = "log";
    private static final String TAG = "nxxlate";
    private static final String TOOL = "dm/gfx/tools/vk_android_build.py";
    private static final Pattern PROGRESS = Pattern.compile("^progress:? (\\d+)(?: |/)(\\d+) translate\\b");

    private final Messenger messenger = new Messenger(new Handler(Looper.getMainLooper(), this::handle));
    private volatile boolean interrupted;
    private volatile Thread worker;

    @Override public IBinder onBind(Intent intent) { return messenger.getBinder(); }

    @Override public void onDestroy() {
        interrupted = true;
        PackNative.packInterrupt();
        super.onDestroy();
    }

    private boolean handle(Message m) {
        switch (m.what) {
            case MSG_RUN: {
                Bundle data = m.getData();
                Bundle env = data.getBundle(EXTRA_ENV);
                String[] argv = data.getStringArray(EXTRA_ARGV);
                String logPath = data.getString(EXTRA_LOG);
                Messenger reply = m.replyTo;
                interrupted = false;
                Thread t = new Thread(() -> runWorker(env, argv, logPath, reply), "nx-xlate-worker");
                worker = t;
                t.start();
                return true;
            }
            case MSG_INTERRUPT:
                interrupted = true;
                PackNative.packInterrupt();
                return true;
            default:
                return false;
        }
    }

    private void runWorker(Bundle env, String[] argv, String logPath, Messenger reply) {
        Process.setThreadPriority(Process.THREAD_PRIORITY_DEFAULT);
        int rc = PackEngine.INTERRUPTED;
        try {
            if (interrupted) return;
            if (argv == null || logPath == null) {
                rc = 1;
                return;
            }
            File logFile = new File(logPath);
            File parent = logFile.getParentFile();
            if (parent != null && !parent.isDirectory()) parent.mkdirs();
            PackNative.context(this);
            if (env != null) {
                for (String k : env.keySet()) {
                    PackEngine.setenv(k, env.getString(k, ""));
                }
            }
            if (interrupted) return;
            LogTail tail = new LogTail(logFile, reply);
            tail.start();
            try {
                rc = PackNative.packRun(TOOL, argv, logPath);
            } finally {
                tail.finish();
            }
        } catch (Throwable e) {
            Log.e(TAG, "worker failed", e);
            rc = 1;
        } finally {
            sendDone(reply, rc);
        }
    }

    private static void sendDone(Messenger reply, int exitCode) {
        if (reply == null) return;
        try {
            reply.send(Message.obtain(null, MSG_DONE, exitCode, 0));
        } catch (RemoteException ignored) {}
    }

    /** Tails progress lines from the worker's log and forwards MSG_PROGRESS to PackService. */
    private static final class LogTail extends Thread {
        private final File log;
        private final Messenger reply;
        private final StringBuilder partial = new StringBuilder();
        private volatile boolean done;
        private long pos;

        LogTail(File log, Messenger reply) {
            super("nx-xlate-tail");
            this.log = log;
            this.reply = reply;
            this.pos = log.exists() ? log.length() : 0;
        }

        @Override public void run() {
            while (!done) {
                read();
                SystemClock.sleep(250);
            }
            read();
        }

        void finish() {
            done = true;
            try {
                join(2000);
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
            }
        }

        private void read() {
            try (RandomAccessFile f = new RandomAccessFile(log, "r")) {
                long len = f.length();
                if (len <= pos) return;
                f.seek(pos);
                byte[] b = new byte[(int) Math.min(len - pos, 1 << 20)];
                f.readFully(b);
                pos += b.length;
                partial.append(new String(b, StandardCharsets.UTF_8));
            } catch (IOException e) {
                return;
            }
            int nl;
            while ((nl = partial.indexOf("\n")) >= 0) {
                String line = partial.substring(0, nl).trim();
                partial.delete(0, nl + 1);
                Matcher mm = PROGRESS.matcher(line);
                if (mm.find() && reply != null) {
                    int d = Integer.parseInt(mm.group(1));
                    int t = Integer.parseInt(mm.group(2));
                    try {
                        reply.send(Message.obtain(null, MSG_PROGRESS, d, t));
                    } catch (RemoteException ignored) {}
                }
            }
        }
    }
}
