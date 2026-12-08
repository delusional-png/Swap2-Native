package dev.nxnative.android;

import java.io.File;

/**
 * JVM test driver for {@link ShaderMapCheck}: takes {@code <want> <have>} and prints
 * {@code OK <have> <want> <absent_csv>} or {@code FAIL <error>}.
 */
public final class ShaderMapCheckJvmTest {
    public static void main(String[] a) throws Exception {
        if (a.length != 2) {
            System.err.println("usage: ShaderMapCheckJvmTest <want> <have>");
            System.exit(2);
        }
        ShaderMapCheck.Result r = ShaderMapCheck.check(new File(a[0]), new File(a[1]));
        if (r.ok) {
            System.out.println("OK " + r.haveCount + " " + r.wantCount + " " + String.join(",", r.absentKeys));
        } else {
            System.out.println("FAIL " + r.error);
        }
    }
}
