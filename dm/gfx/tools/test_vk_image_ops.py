"""Unit tests for vk_android_spv.fix_texel_pointer_formats and types_before_globals using synthetic SPIR-V modules."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import vk_android_spv as spv

SPIRV_VAL = shutil.which('spirv-val')

OP_MEMORY_MODEL = 14
OP_TYPE_INT = 21
OP_EXECUTION_MODE = 16
DEC_DESCRIPTOR_SET = 34
DEC_BINDING = 33
SC_IMAGE = 11


def ins(op, *words):
    return [((1 + len(words)) << 16) | op, *words]


def pos_map(m):
    """Map result ID -> instruction index in m.ins for types, constants, and variables."""
    out = {}
    for idx, x in enumerate(m.ins):
        op = x[0] & 0xffff
        if 19 <= op <= 38:
            out[x[1]] = idx
        elif 41 <= op <= 52 or op == spv.OP_VARIABLE:
            out[x[2]] = idx
    return out


def build_texel_pointer_module(*, include_reused=True, out_of_order_late=False):
    """Build a synthetic compute module where an OpImageTexelPointer variable is an array of Rg32i images
    whose image type is shared with another variable, and the replacement types/constants appear after OpVariable."""
    nxt = [1]

    def nid():
        v = nxt[0]
        nxt[0] += 1
        return v

    fn = nid()
    void = nid()
    fnty = nid()
    i32 = nid()
    ivec2 = nid()
    img_rg32 = nid()
    ptr_rg32 = nid()
    ptr_img_i32 = nid()
    c0 = nid()
    coord = nid()
    other_var = nid()
    u32_arr = nid()
    arr_len = nid()
    arr_rg32 = nid()
    ptr_arr_rg32 = nid()
    tp_var = nid()
    lbl = nid()
    ac = nid()
    tp = nid()

    img_r32 = nid() if include_reused else None
    arr_r32 = nid() if include_reused else None
    ptr_arr_r32 = nid() if include_reused else None
    ptr_elem_r32 = nid() if include_reused else None

    insts = [
        ins(spv.OP_CAPABILITY, 1),
        ins(spv.OP_CAPABILITY, 49),   # StorageImageExtendedFormats
        ins(OP_MEMORY_MODEL, 0, 1),
        ins(spv.OP_ENTRY_POINT, 5, fn, *spv.lit_string('main')),
        ins(OP_EXECUTION_MODE, fn, 17, 1, 1, 1),
        ins(spv.OP_DECORATE, other_var, DEC_DESCRIPTOR_SET, 0),
        ins(spv.OP_DECORATE, other_var, DEC_BINDING, 0),
        ins(spv.OP_DECORATE, tp_var, DEC_DESCRIPTOR_SET, 0),
        ins(spv.OP_DECORATE, tp_var, DEC_BINDING, 1),
        ins(spv.OP_TYPE_VOID, void),
        ins(spv.OP_TYPE_FUNCTION_, fnty, void),
        ins(OP_TYPE_INT, i32, 32, 1),
        ins(spv.OP_TYPE_VECTOR, ivec2, i32, 2),
        ins(spv.OP_TYPE_IMAGE, img_rg32, i32, 1, 0, 0, 0, 2, 36),   # Rg32i (36) -> R32i (24)
        ins(spv.OP_TYPE_POINTER, ptr_rg32, spv.SC_UNIFORM_CONSTANT, img_rg32),
        ins(spv.OP_TYPE_POINTER, ptr_img_i32, SC_IMAGE, i32),
        ins(spv.OP_CONSTANT, i32, c0, 0),
        ins(spv.OP_CONSTANT_COMPOSITE, ivec2, coord, c0, c0),
        # First OpVariable (gv)
        ins(spv.OP_VARIABLE, ptr_rg32, other_var, spv.SC_UNIFORM_CONSTANT),
    ]

    # Types & constants declared AFTER OpVariable %other_var
    insts.extend([
        ins(OP_TYPE_INT, u32_arr, 32, 0),
        ins(spv.OP_CONSTANT, u32_arr, arr_len, 2),
        ins(spv.OP_TYPE_ARRAY, arr_rg32, img_rg32, arr_len),
        ins(spv.OP_TYPE_POINTER, ptr_arr_rg32, spv.SC_UNIFORM_CONSTANT, arr_rg32),
    ])

    if include_reused:
        if out_of_order_late:
            insts.extend([
                ins(spv.OP_TYPE_POINTER, ptr_elem_r32, spv.SC_UNIFORM_CONSTANT, img_r32),
                ins(spv.OP_TYPE_POINTER, ptr_arr_r32, spv.SC_UNIFORM_CONSTANT, arr_r32),
                ins(spv.OP_TYPE_ARRAY, arr_r32, img_r32, arr_len),
                ins(spv.OP_TYPE_IMAGE, img_r32, i32, 1, 0, 0, 0, 2, 24),   # existing R32i (24)
            ])
        else:
            insts.extend([
                ins(spv.OP_TYPE_IMAGE, img_r32, i32, 1, 0, 0, 0, 2, 24),
                ins(spv.OP_TYPE_ARRAY, arr_r32, img_r32, arr_len),
                ins(spv.OP_TYPE_POINTER, ptr_arr_r32, spv.SC_UNIFORM_CONSTANT, arr_r32),
                ins(spv.OP_TYPE_POINTER, ptr_elem_r32, spv.SC_UNIFORM_CONSTANT, img_r32),
            ])

    insts.extend([
        ins(spv.OP_VARIABLE, ptr_arr_rg32, tp_var, spv.SC_UNIFORM_CONSTANT),
        ins(spv.OP_FUNCTION, void, fn, 0, fnty),
        ins(spv.OP_LABEL, lbl),
        ins(spv.OP_ACCESS_CHAIN, ptr_rg32, ac, tp_var, c0),
        ins(spv.OP_IMAGE_TEXEL_POINTER, ptr_img_i32, tp, ac, coord, c0),
        ins(spv.OP_RETURN),
        ins(spv.OP_FUNCTION_END),
    ])

    raw = bytearray()
    for w in [spv.MAGIC, 0x00010300, 0, nxt[0], 0]:
        raw.extend(w.to_bytes(4, 'little'))
    for x in insts:
        for w in x:
            raw.extend(w.to_bytes(4, 'little'))

    m = spv.Module(bytes(raw))
    ids = {
        'other_var': other_var, 'tp_var': tp_var, 'u32_arr': u32_arr, 'arr_len': arr_len,
        'img_r32': img_r32, 'arr_r32': arr_r32, 'ptr_arr_r32': ptr_arr_r32, 'ptr_elem_r32': ptr_elem_r32,
        'ac': ac,
    }
    return m, ids


class FixTexelPointerHoist(unittest.TestCase):
    def assert_valid_spirv(self, m):
        if not SPIRV_VAL:
            return
        with tempfile.NamedTemporaryFile(suffix='.spv') as f:
            f.write(m.data())
            f.flush()
            r = subprocess.run([SPIRV_VAL, '--target-env', 'vulkan1.3', f.name], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)

    def test_hoists_reused_types_and_array_constant_before_globals(self):
        m, ids = build_texel_pointer_module(include_reused=True, out_of_order_late=False)
        self.assertEqual(spv.fix_texel_pointer_formats(m), 1)
        pos = pos_map(m)
        first_gv = min(pos[ids['other_var']], pos[ids['tp_var']])
        for key in ('u32_arr', 'arr_len', 'img_r32', 'arr_r32', 'ptr_arr_r32', 'ptr_elem_r32'):
            self.assertLess(pos[ids[key]], first_gv, f'{key} was not hoisted before first OpVariable')
        self.assertLess(pos[ids['u32_arr']], pos[ids['arr_len']])
        self.assertLess(pos[ids['arr_len']], pos[ids['arr_r32']])
        self.assertLess(pos[ids['img_r32']], pos[ids['arr_r32']])
        self.assertLess(pos[ids['arr_r32']], pos[ids['ptr_arr_r32']])
        self.assertLess(pos[ids['img_r32']], pos[ids['ptr_elem_r32']])
        self.assert_valid_spirv(m)

    def test_hoists_out_of_order_reused_types_in_dependency_order(self):
        m, ids = build_texel_pointer_module(include_reused=True, out_of_order_late=True)
        self.assertEqual(spv.fix_texel_pointer_formats(m), 1)
        pos = pos_map(m)
        first_gv = min(pos[ids['other_var']], pos[ids['tp_var']])
        for key in ('u32_arr', 'arr_len', 'img_r32', 'arr_r32', 'ptr_arr_r32', 'ptr_elem_r32'):
            self.assertLess(pos[ids[key]], first_gv, f'{key} was not hoisted before first OpVariable')
        self.assertLess(pos[ids['u32_arr']], pos[ids['arr_len']])
        self.assertLess(pos[ids['arr_len']], pos[ids['arr_r32']])
        self.assertLess(pos[ids['img_r32']], pos[ids['arr_r32']])
        self.assertLess(pos[ids['arr_r32']], pos[ids['ptr_arr_r32']])
        self.assertLess(pos[ids['img_r32']], pos[ids['ptr_elem_r32']])
        self.assert_valid_spirv(m)

    def test_hoists_newly_created_types_with_late_array_constant(self):
        m, ids = build_texel_pointer_module(include_reused=False, out_of_order_late=False)
        self.assertEqual(spv.fix_texel_pointer_formats(m), 1)
        pos = pos_map(m)
        first_gv = min(pos[ids['other_var']], pos[ids['tp_var']])
        new_ptr, _ = m.vars[ids['tp_var']]
        new_arr = m.pointee(new_ptr)[1]
        new_img = m.types[new_arr][2]
        self.assertLess(pos[ids['u32_arr']], pos[ids['arr_len']])
        self.assertLess(pos[ids['arr_len']], pos[new_arr])
        self.assertLess(pos[new_img], pos[new_arr])
        self.assertLess(pos[new_arr], pos[new_ptr])
        self.assertLess(pos[new_ptr], first_gv)
        self.assert_valid_spirv(m)


if __name__ == '__main__':
    unittest.main()
