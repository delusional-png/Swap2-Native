"""The Android app's Retry of the shaders step: ShaderResults.java (android/app/src/ondevice) removes the kept results of shaders that failed, so a rerun of
vk_android_build.py translates them again instead of failing on them every time (DMSH_VK_REQUIRE_ALL). The result files here are written in the tool's own layout
(vk_android_build.py write_result: its RESULT_MAGIC, read from the source, the JSON head's length as uint32 LE, the head, the modules). Skipped without a JDK."""
import ast
import json
import os
import re
import shutil
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SRC = REPO / 'android/app/src/ondevice/java/dev/nxnative/android/ShaderResults.java'
TEST = REPO / 'android/app/src/jvmtest/java/dev/nxnative/android/ShaderResultsJvmTest.java'
TOOL = REPO / 'dm/gfx/tools/vk_android_build.py'


def magic():
    m = re.search(r"^RESULT_MAGIC = b'([^']+)'", TOOL.read_text(encoding='utf-8'), re.M); assert m, f'no RESULT_MAGIC in {TOOL}'
    return m.group(1).encode()


def write_result(d, key, st, err, refl=None, modules=()):
    """As vk_android_build.py write_result (the same keys in the same order, the same separators)"""
    h = {'vk': 'bdf12a2caade', 'inputs': '0123456789ab', 'raw': False, 'val': 'v2025.1', 'key': key, 'stage': 'ps', 'st': st, 'err': err, 'ps_inputs': None,
         'refl': refl, 'modules': [[v, len(b), len(b), 0] for v, b in modules]}
    j = json.dumps(h, separators=(',', ':')).encode()
    with open(d / f'{key}.r', 'wb') as f:
        f.write(magic() + struct.pack('<I', len(j)) + j)
        for _, b in modules: f.write(b)


@unittest.skipUnless(shutil.which('javac') and shutil.which('java'), 'no JDK')
class Retry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix='shres_'))
        cls.classes = cls.tmp / 'classes'
        subprocess.run(['javac', '-d', str(cls.classes), str(SRC), str(TEST)], check=True)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def run_on(self, d):
        r = subprocess.run(['java', '-cp', str(self.classes), 'dev.nxnative.android.ShaderResultsJvmTest', str(d)], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        return [l.split(' ', 1)[1].split('\t') for l in r.stdout.splitlines()]

    def test_drops_only_failures(self):
        d = self.tmp / 'xlate'; d.mkdir()
        big = {'bindings': [{'kind': 'ubo', 'set': 0, 'binding': i, 'name': 'x' * 40} for i in range(200)]}   # a head far longer than the start the app reads first
        write_result(d, '00000000000000aa', 'ok', '', big, [('', b'\x03\x02\x23\x07' * 50)])
        write_result(d, '00000000000000bb', 'translation failed', 'out of memory "here"')
        write_result(d, '00000000000000cc', 'spirv-val failed', 'ID 12 has not been defined')
        write_result(d, '00000000000000dd', 'reflection failed', 'ValueError: no slot')
        (d / '00000000000000ee.r').write_bytes(b'DMVKRES1\x00')   # cut short: left for the tool, which rebuilds it
        (d / '00000000000000ff.r').write_bytes(b'not a result')
        (d / 'x.r.tmp').write_bytes(b'')
        got = self.run_on(d)
        self.assertEqual([g[:2] for g in got], [['00000000000000bb', 'translation failed'], ['00000000000000cc', 'spirv-val failed'], ['00000000000000dd', 'reflection failed']])
        self.assertEqual(got[1][2], 'ID 12 has not been defined')
        self.assertEqual(sorted(p.name for p in d.iterdir()), ['00000000000000aa.r', '00000000000000ee.r', '00000000000000ff.r', 'x.r.tmp'])
        self.assertEqual(self.run_on(d), [])   # a second Retry finds nothing more to drop

    def test_no_folder(self):   # a first run: the tool has made no results yet
        self.assertEqual(self.run_on(self.tmp / 'missing'), [])

    def test_status_after_long_head(self):   # "st" past the first 4 KiB (a head whose earlier fields grew): the whole head is read
        d = self.tmp / 'long'; d.mkdir()
        h = {'vk': 'x' * 5000, 'key': '0000000000000011', 'st': 'translation failed', 'err': 'e'}
        j = json.dumps(h, separators=(',', ':')).encode()
        (d / '0000000000000011.r').write_bytes(magic() + struct.pack('<I', len(j)) + j)
        self.assertEqual([g[:2] for g in self.run_on(d)], [['0000000000000011', 'translation failed']])


class Layout(unittest.TestCase):
    def test_magic_and_order(self):   # the app reads the tool's layout: the same magic, and "st" written before the reflection
        src = SRC.read_text(encoding='utf-8')
        self.assertIn(f'"{magic().decode()}"', src)
        tool = TOOL.read_text(encoding='utf-8')
        m = re.search(r"h = \{'vk': TOOLS.*?\}", tool, re.S); assert m, 'no result head in the tool'
        head = m.group(0)
        self.assertLess(head.index("'st'"), head.index("'refl'"))


def load_result_head(tools_digest='6e4703d4faee', vkv='d1a6c041f578', inputs='0123456789ab', raw=False, val_id='v2025.1'):
    """Load same_rows, SAME_VKS, RESULT_MAGIC, and result_head from vk_android_build.py via AST."""
    tree = ast.parse(TOOL.read_text(encoding='utf-8'), str(TOOL))
    keep = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ('same_rows', 'result_head')]
    keep += [n for n in tree.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in ('RESULT_MAGIC', 'SAME_VKS') for t in n.targets)]
    keep.sort(key=lambda n: n.lineno)
    ns = {'json': json, 'os': os, 'struct': struct, 'SAME_TSV': str(REPO / 'dm/gfx/tools/vk_android_same.tsv'),
          'TOOLS': tools_digest, 'VKV': vkv, 'INPUTS': inputs, 'RAW': raw, 'VAL_ID': val_id}
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(TOOL), 'exec'), ns)
    return ns


class ResultHead(unittest.TestCase):
    def write_head(self, d, key, vk, st, err=''):
        h = {'vk': vk, 'inputs': '0123456789ab', 'raw': False, 'val': 'v2025.1', 'key': key, 'stage': 'ps', 'st': st, 'err': err, 'ps_inputs': None,
             'refl': None, 'modules': []}
        j = json.dumps(h, separators=(',', ':')).encode()
        p = d / f'{key}.r'
        p.write_bytes(magic() + struct.pack('<I', len(j)) + j)
        return str(p)

    def test_same_vks_keeps_ok_and_invalidates_failures(self):
        ns = load_result_head()
        self.assertIn('50d4da276932', ns['SAME_VKS'])
        self.assertIn('6e4703d4faee', ns['SAME_VKS'])
        self.assertIn('d1a6c041f578', ns['SAME_VKS'])
        result_head = ns['result_head']
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            ok_old = self.write_head(d, '0000000000000001', '50d4da276932', 'ok')
            fail_old = self.write_head(d, '0000000000000002', '50d4da276932', 'spirv-val failed', 'err')
            fail_vkv = self.write_head(d, '0000000000000003', 'd1a6c041f578', 'translation failed', 'err')
            fail_cur = self.write_head(d, '0000000000000004', '6e4703d4faee', 'translation failed', 'err')
            self.assertIsNotNone(result_head(ok_old))
            self.assertEqual(result_head(ok_old)['vk'], '50d4da276932')
            self.assertIsNone(result_head(fail_old))
            self.assertIsNone(result_head(fail_vkv))
            self.assertIsNotNone(result_head(fail_cur))


if __name__ == '__main__':
    unittest.main()
