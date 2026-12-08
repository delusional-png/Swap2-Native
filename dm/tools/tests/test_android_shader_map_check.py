"""Unit tests for ShaderMapCheck.java (exact match, clean DLC subset, dirty mismatch) on the JVM."""
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
APP = REPO / 'android/app/src'
SRC = APP / 'ondevice/java/dev/nxnative/android/ShaderMapCheck.java'
TEST = APP / 'jvmtest/java/dev/nxnative/android/ShaderMapCheckJvmTest.java'
PRAGMATA_MAP = REPO / 'dm/games/0400C76024710000/shader_map.tsv'


@unittest.skipUnless(shutil.which('javac') and shutil.which('java'), 'no JDK')
class ShaderMapCheckTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix='shmap_'))
        cls.classes = cls.tmp / 'classes'
        cls.classes.mkdir()
        subprocess.run(
            ['javac', '-Xlint:all', '-Werror', '-encoding', 'UTF-8', '-d', str(cls.classes), str(SRC), str(TEST)],
            check=True, capture_output=True, text=True,
        )

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def run_check(self, want_text, have_text, optional_text=None):
        case = Path(tempfile.mkdtemp(dir=self.tmp))
        want = case / 'want/shader_map.tsv'
        have = case / 'have/shader_map.tsv'
        want.parent.mkdir()
        have.parent.mkdir()
        want.write_text(want_text, encoding='utf-8')
        have.write_text(have_text, encoding='utf-8')
        if optional_text is not None:
            (want.parent / 'shader_optional.tsv').write_text(optional_text, encoding='utf-8')
        r = subprocess.run(
            ['java', '-cp', str(self.classes), 'dev.nxnative.android.ShaderMapCheckJvmTest', str(want), str(have)],
            capture_output=True, text=True,
        )
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        return r.stdout.strip()

    def test_exact_match(self):
        m = (
            '# header\n'
            'package\tindex\tstage\tdm_ctl_sha16\tsource\n'
            'ps_sdf.bin\t0\tpixel\taaaa000000000001\t/re_chunk_000.pak#SDF#var0\n'
            'vs_sdf.bin\t0\tvertex\tbbbb000000000002\t/re_chunk_000.pak#SDF#var0\n'
        )
        self.assertEqual(self.run_check(m, m), 'OK 2 2')

    def test_clean_dlc_subset_and_reindexed_package(self):
        want = (
            'package\tindex\tstage\tdm_ctl_sha16\tsource\n'
            'ps_other.bin\t0\tpixel\tdlc0000000000001\t/aoc/1/re_dlc_000.pak#SDF#var1\n'
            'ps_other.bin\t1\tpixel\tbase000000000002\t/z_base.pak#SDF#var2\n'
            'ps_sdf.bin\t0\tpixel\tbase000000000003\t/re_chunk_000.pak#SDF#var3\n'
        )
        have = (
            'package\tindex\tstage\tdm_ctl_sha16\tsource\n'
            'ps_other.bin\t0\tpixel\tbase000000000002\t/z_base.pak#SDF#var2\n'
            'ps_sdf.bin\t0\tpixel\tbase000000000003\t/re_chunk_000.pak#SDF#var3\n'
        )
        self.assertEqual(self.run_check(want, have), 'OK 2 3 dlc0000000000001')

    def test_clean_optional_file_subset(self):
        want = (
            'package\tindex\tstage\tdm_ctl_sha16\tsource\n'
            'cs_main.bin\t0\tcompute\topt0000000000001\tmain#1\n'
            'cs_main.bin\t1\tcompute\treq0000000000002\tmain#2\n'
        )
        have = (
            'package\tindex\tstage\tdm_ctl_sha16\tsource\n'
            'cs_main.bin\t0\tcompute\treq0000000000002\tmain#2\n'
        )
        self.assertEqual(self.run_check(want, have, 'opt0000000000001\t1.0.0\n'), 'OK 1 2 opt0000000000001')

    def test_dirty_mismatches_fail(self):
        want = (
            'package\tindex\tstage\tdm_ctl_sha16\tsource\n'
            'ps_other.bin\t0\tpixel\tdlc0000000000001\t/aoc/1/re_dlc_000.pak#SDF#var1\n'
            'ps_sdf.bin\t0\tpixel\tbase000000000002\t/re_chunk_000.pak#SDF#var2\n'
            'vs_sdf.bin\t0\tvertex\tbase000000000003\t/re_chunk_000.pak#SDF#var3\n'
        )
        # 1. Extra/unknown key
        extra = want + 'cs_sdf.bin\t0\tcompute\textra00000000004\t/re_chunk_000.pak#SDF#var4\n'
        self.assertTrue(self.run_check(want, extra).startswith('FAIL extra/unknown'))
        # 2. Row value differs (source)
        diff_src = want.replace('/re_chunk_000.pak#SDF#var2', '/re_chunk_000.pak#SDF#MODIFIED')
        self.assertTrue(self.run_check(want, diff_src).startswith('FAIL row differs'))
        # 3. Row value differs (stage)
        diff_stage = want.replace('\tpixel\tbase000000000002', '\tvertex\tbase000000000002')
        self.assertTrue(self.run_check(want, diff_stage).startswith('FAIL row differs'))
        # 4. Row index differs
        diff_idx = want.replace('ps_sdf.bin\t0\t', 'ps_sdf.bin\t7\t')
        self.assertTrue(self.run_check(want, diff_idx).startswith('FAIL index mismatch'))
        # 5. Missing non-DLC base shader
        missing_base = (
            'package\tindex\tstage\tdm_ctl_sha16\tsource\n'
            'ps_other.bin\t0\tpixel\tdlc0000000000001\t/aoc/1/re_dlc_000.pak#SDF#var1\n'
            'ps_sdf.bin\t0\tpixel\tbase000000000002\t/re_chunk_000.pak#SDF#var2\n'
        )
        self.assertTrue(self.run_check(want, missing_base).startswith('FAIL missing 1 required'))
        # 6. Empty dump shader_map.tsv
        empty = 'package\tindex\tstage\tdm_ctl_sha16\tsource\n'
        self.assertTrue(self.run_check(want, empty).startswith('FAIL dump shader_map.tsv is empty'))

    def test_pragmata_without_dlc_subset(self):
        if not PRAGMATA_MAP.is_file():
            self.skipTest('no PRAGMATA shader_map.tsv')
        lines = PRAGMATA_MAP.read_text(encoding='utf-8').splitlines()
        no_dlc = [l for l in lines if '\t/aoc/' not in l]
        case = Path(tempfile.mkdtemp(dir=self.tmp))
        have = case / 'shader_map.tsv'
        have.write_text('\n'.join(no_dlc) + '\n', encoding='utf-8')
        r = subprocess.run(
            ['java', '-cp', str(self.classes), 'dev.nxnative.android.ShaderMapCheckJvmTest', str(PRAGMATA_MAP), str(have)],
            capture_output=True, text=True,
        )
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        parts = r.stdout.strip().split(' ')
        self.assertEqual(parts[0], 'OK')
        self.assertEqual(parts[1], '36649')
        self.assertEqual(parts[2], '36779')
        self.assertEqual(len(parts[3].split(',')), 130)


if __name__ == '__main__':
    unittest.main()
