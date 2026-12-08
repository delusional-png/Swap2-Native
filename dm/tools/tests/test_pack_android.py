"""scripts/pack_android.py's swap of a rewritten module into a pack (the phone's packer updates the user's pack in place): the module's files go in from its
staging folder by rename and its key file comes last, so a pack stopped before the key is written has a module without a key, which the launcher refuses."""
import os
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / 'scripts'))
import pack_android   # noqa: E402


class Swap(unittest.TestCase):
    def test_swap_in_replaces_files_and_writes_the_key_last(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            (out / 'main.patched.bin').write_bytes(b'old'); (out / 'main.fixups.tsv').write_text('old\n')
            st = pack_android.staging(out, 'main'); st.mkdir()
            (st / 'main.patched.bin').write_bytes(b'new'); (st / 'main.fixups.tsv').write_text('new\n'); (st / 'build_src.sha256').write_text('x\n')
            seen = []
            real = os.replace
            def spy(a, b): seen.append(Path(b).name); real(a, b)
            pack_android.os.replace = spy
            try: pack_android.swap_in(out, 'main', 'k target=android')
            finally: pack_android.os.replace = real
            self.assertEqual(seen[-1], 'main.android.key', 'the key must go in last')
            self.assertEqual((out / 'main.patched.bin').read_bytes(), b'new')
            self.assertEqual((out / 'main.fixups.tsv').read_text(), 'new\n')
            self.assertEqual((out / 'main.android.key').read_text(), 'k target=android\n')
            self.assertFalse(st.exists())


class CopyOnExfat(unittest.TestCase):
    """exFAT storage under Android's FUSE (/mnt/media_rw) refuses chmod and utime, so shutil.copystat raised PermissionError at the end of Prepare
    (Banana Native issue #360, test from eden/v0.3.43 af1ed596, MIT)"""

    def setUp(self):
        import shutil
        self.d = tempfile.TemporaryDirectory(); self.addCleanup(self.d.cleanup)
        self.src = Path(self.d.name) / 'src.bin'; self.src.write_bytes(os.urandom(300_000))
        self.dst = Path(self.d.name) / 'dst.bin.partial'
        def deny(*a, **k): raise PermissionError(1, 'Operation not permitted')
        for mod, name in ((shutil, 'copystat'), (os, 'utime'), (os, 'chmod')):
            old = getattr(mod, name); setattr(mod, name, deny); self.addCleanup(setattr, mod, name, old)

    def test_copy_file_completes_without_metadata(self):
        pack_android.copy_file(self.src, self.dst)
        self.assertEqual(self.dst.read_bytes(), self.src.read_bytes())

    def test_current_copy_is_judged_by_size_not_time(self):
        pack_android.copy_file(self.src, self.dst)
        self.assertTrue(pack_android.same_copy(self.src, self.dst))
        self.dst.write_bytes(b'short')
        self.assertFalse(pack_android.same_copy(self.src, self.dst))
        self.assertFalse(pack_android.same_copy(self.src, self.dst.with_name('none')))


class RunInProcessPatchFront(unittest.TestCase):
    """DM_PATCH_FRONT retry inside pack_android.run_in_process (in-process on Android without os.execve) and standalone os.execve on desktop."""

    @staticmethod
    def _retry_stmt():
        import ast
        src = (REPO / 'dm/tools/patch_nso.py').read_text(encoding='utf-8')
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.If) and isinstance(node.test, ast.BoolOp):
                names = {n.id for n in ast.walk(node.test) if isinstance(n, ast.Name)}
                if {'BIG_TEXT', 'FRONT', 'patch'} <= names:
                    return ast.unparse(node)
        raise AssertionError('BIG_TEXT retry block not found in patch_nso.py')

    def test_in_process_retries_without_execve_and_restores_env(self):
        retry_src = self._retry_stmt()
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            script = tmp / 'fake_patch_nso.py'
            out = tmp / 'out.txt'
            log = tmp / 'rewrite_main.log'
            script.write_text(
                'import os, sys\n'
                'def _no_exec(*a, **k): raise OSError("no fork or exec in the packer process")\n'
                'os.execve = _no_exec\n'
                'NAME, BIG_TEXT = "main", True\n'
                'FRONT = int(os.environ.get("DM_PATCH_FRONT", "0"), 0) or 0x3d0000\n'
                'patch = bytearray(0x4251f4)\n'
                f'{retry_src}\n'
                'assert len(patch) <= FRONT - 0x4000\n'
                f'open({str(out)!r}, "w").write(f"{{FRONT:#x}}")\n',
                encoding='utf-8',
            )
            saved_front = os.environ.pop('DM_PATCH_FRONT', None)
            try:
                rc = pack_android.run_in_process(script, ['src', 'dst', 'main'], {'DM_GAME': '0100000000000000'}, log)
                self.assertEqual(rc, 0)
                self.assertEqual(out.read_text(), '0x430000')
                self.assertIn('rewriting again with 0x430000', log.read_text())
                self.assertNotIn('DM_PATCH_FRONT', os.environ)
                self.assertNotIn('DM_PATCH_FRONT_RETRY', os.environ)
                self.assertNotIn('DM_IN_PROCESS', os.environ)
            finally:
                if saved_front is not None: os.environ['DM_PATCH_FRONT'] = saved_front

    def test_in_process_caps_retries_at_three_and_restores_existing_env(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            script = tmp / 'loop.py'
            log = tmp / 'loop.log'
            count = tmp / 'count.txt'
            script.write_text(
                'import os, sys\n'
                f'n = int(open({str(count)!r}).read()) + 1 if os.path.exists({str(count)!r}) else 1\n'
                f'open({str(count)!r}, "w").write(str(n))\n'
                'os.environ["DM_PATCH_FRONT_RETRY"] = hex(0x400000 + n * 0x10000)\n'
                'sys.exit(1)\n',
                encoding='utf-8',
            )
            saved_front = os.environ.get('DM_PATCH_FRONT')
            os.environ['DM_PATCH_FRONT'] = '0x123000'
            try:
                rc = pack_android.run_in_process(script, [], {}, log)
                self.assertEqual(rc, 1)
                self.assertEqual(count.read_text(), '4')
                self.assertIn('exceeded 3 DM_PATCH_FRONT retries', log.read_text())
                self.assertEqual(os.environ.get('DM_PATCH_FRONT'), '0x123000')
                self.assertNotIn('DM_PATCH_FRONT_RETRY', os.environ)
                self.assertNotIn('DM_IN_PROCESS', os.environ)
            finally:
                if saved_front is None: os.environ.pop('DM_PATCH_FRONT', None)
                else: os.environ['DM_PATCH_FRONT'] = saved_front

    def test_standalone_uses_execve(self):
        retry_src = self._retry_stmt()
        called = []
        def fake_execve(exe, argv, env): called.append((exe, argv, env['DM_PATCH_FRONT']))
        old_execve = os.execve
        old_in_proc = os.environ.pop('DM_IN_PROCESS', None)
        old_front = os.environ.pop('DM_PATCH_FRONT', None)
        os.execve = fake_execve
        try:
            ns = {'os': os, 'sys': sys, 'NAME': 'main', 'BIG_TEXT': True, 'FRONT': 0x3d0000, 'patch': bytearray(0x4251f4)}
            exec(retry_src, ns)
            self.assertEqual(len(called), 1)
            self.assertEqual(called[0][2], '0x430000')
        finally:
            os.execve = old_execve
            if old_in_proc is not None: os.environ['DM_IN_PROCESS'] = old_in_proc
            if old_front is not None: os.environ['DM_PATCH_FRONT'] = old_front


class Step5InProcess(unittest.TestCase):
    def test_commit_in_process_does_not_spawn_git(self):
        saved_in = os.environ.get('DM_IN_PROCESS')
        saved_cm = os.environ.get('DM_PACKER_COMMIT')
        os.environ['DM_IN_PROCESS'] = '1'
        os.environ['DM_PACKER_COMMIT'] = 'abc123def456'
        try:
            def forbid(*a, **k):
                raise AssertionError('subprocess.run must not be called in --in-process mode')
            old_run = pack_android.subprocess.run
            pack_android.subprocess.run = forbid
            try:
                self.assertEqual(pack_android.commit(), 'abc123def456')
            finally:
                pack_android.subprocess.run = old_run
        finally:
            if saved_in is None: os.environ.pop('DM_IN_PROCESS', None)
            else: os.environ['DM_IN_PROCESS'] = saved_in
            if saved_cm is None: os.environ.pop('DM_PACKER_COMMIT', None)
            else: os.environ['DM_PACKER_COMMIT'] = saved_cm


if __name__ == '__main__':
    unittest.main()
