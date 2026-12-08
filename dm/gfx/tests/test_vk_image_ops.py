"""Image-instruction rewrites of the Vulkan library:
(1) Non-constant Offset image operands on image samples and fetches moved into the coordinates (vk_android_spv.py lower_image_offsets / lower_sample_offsets, VUID-RuntimeSpirv-Offset-10213).
(2) A size query's component past the image's dimensions (vk_android_spv.py txq_extra_components).
(3) Storage image formats for OpImageTexelPointer (vk_android_spv.py fix_texel_pointer_formats, VUID-StandaloneSpirv-OpImageTexelPointer-04658)."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / 'tools'))
import vk_android_spv as spv  # noqa: E402

ASM = '''
               OpCapability Shader
               OpCapability ImageGatherExtended
               OpMemoryModel Logical GLSL450
               OpEntryPoint Fragment %main "main" %uv %o %out %t2 %ta %ts
               OpExecutionMode %main OriginUpperLeft
               OpDecorate %uv Location 0
               OpDecorate %o Flat
               OpDecorate %o Location 1
               OpDecorate %out Location 0
               OpDecorate %t2 DescriptorSet 0
               OpDecorate %t2 Binding 0
               OpDecorate %ta DescriptorSet 0
               OpDecorate %ta Binding 1
               OpDecorate %ts DescriptorSet 0
               OpDecorate %ts Binding 2
       %void = OpTypeVoid
         %fn = OpTypeFunction %void
      %float = OpTypeFloat 32
        %int = OpTypeInt 32 1
      %v2f = OpTypeVector %float 2
      %v3f = OpTypeVector %float 3
      %v4f = OpTypeVector %float 4
      %v2i = OpTypeVector %int 2
      %v3i = OpTypeVector %int 3
       %img = OpTypeImage %float 2D 0 0 0 1 Unknown
      %imga = OpTypeImage %float 2D 0 1 0 1 Unknown
      %imgs = OpTypeImage %float 2D 1 0 0 1 Unknown
        %si = OpTypeSampledImage %img
       %sia = OpTypeSampledImage %imga
       %sis = OpTypeSampledImage %imgs
      %psi = OpTypePointer UniformConstant %si
     %psia = OpTypePointer UniformConstant %sia
     %psis = OpTypePointer UniformConstant %sis
      %pimg = OpTypePointer UniformConstant %img
     %pimga = OpTypePointer UniformConstant %imga
      %pv2f = OpTypePointer Input %v2f
      %pv2i = OpTypePointer Input %v2i
      %pv4f = OpTypePointer Output %v4f
       %f2 = OpConstant %float 2
      %half = OpConstant %float 0.5
        %c0 = OpConstant %int 0
        %t2 = OpVariable %psi UniformConstant
        %ta = OpVariable %psia UniformConstant
        %ts = OpVariable %psis UniformConstant
        %uv = OpVariable %pv2f Input
         %o = OpVariable %pv2i Input
       %out = OpVariable %pv4f Output
       %main = OpFunction %void None %fn
          %l = OpLabel
          %c = OpLoad %v2f %uv
        %off = OpLoad %v2i %o
          %s = OpLoad %si %t2
          %a = OpImageSampleImplicitLod %v4f %s %c Bias|Offset %half %off
         %sa = OpLoad %sia %ta
         %c3 = OpCompositeConstruct %v3f %c %f2
          %b = OpImageSampleExplicitLod %v4f %sa %c3 Lod|Offset %f2 %off
         %ss = OpLoad %sis %ts
          %d = OpImageSampleDrefImplicitLod %float %ss %c %half Offset %off
         %i2 = OpImage %img %s
         %f0 = OpImageFetch %v4f %i2 %off Lod|Offset %c0 %off
         %ia = OpImage %imga %sa
        %ic3 = OpCompositeConstruct %v3i %off %c0
         %fa = OpImageFetch %v4f %ia %ic3 Lod|Offset %c0 %off
         %ab = OpFAdd %v4f %a %b
         %fg = OpFAdd %v4f %f0 %fa
        %sum = OpFAdd %v4f %ab %fg
          %r = OpVectorTimesScalar %v4f %sum %d
               OpStore %out %r
               OpReturn
               OpFunctionEnd
'''


TXQ = '''
               OpCapability Shader
               OpCapability ImageQuery
               OpMemoryModel Logical GLSL450
               OpEntryPoint Vertex %main "main" %out %t2
               OpDecorate %out Location 0
               OpDecorate %t2 DescriptorSet 0
               OpDecorate %t2 Binding 0
       %void = OpTypeVoid
         %fn = OpTypeFunction %void
      %float = OpTypeFloat 32
        %int = OpTypeInt 32 1
       %v2i = OpTypeVector %int 2
       %v3i = OpTypeVector %int 3
       %img = OpTypeImage %float 2D 0 0 0 1 Unknown
        %si = OpTypeSampledImage %img
      %psi = OpTypePointer UniformConstant %si
      %pv3i = OpTypePointer Output %v3i
        %c0 = OpConstant %int 0
        %t2 = OpVariable %psi UniformConstant
       %out = OpVariable %pv3i Output
       %main = OpFunction %void None %fn
          %l = OpLabel
          %s = OpLoad %si %t2
          %i = OpImage %img %s
         %sz = OpImageQuerySizeLod %v2i %i %c0
          %x = OpCompositeExtract %int %sz 0
          %y = OpCompositeExtract %int %sz 1
          %z = OpCompositeExtract %int %sz 2
          %r = OpCompositeConstruct %v3i %x %y %z
               OpStore %out %r
               OpReturn
               OpFunctionEnd
'''


TEXEL_PTR = '''
               OpCapability Shader
               OpCapability StorageImageExtendedFormats
               OpMemoryModel Logical GLSL450
               OpEntryPoint GLCompute %main "main" %img %img2
               OpExecutionMode %main LocalSize 1 1 1
               OpDecorate %img DescriptorSet 0
               OpDecorate %img Binding 0
               OpDecorate %img2 DescriptorSet 0
               OpDecorate %img2 Binding 1
       %void = OpTypeVoid
         %fn = OpTypeFunction %void
       %uint = OpTypeInt 32 0
       %v2i = OpTypeVector %uint 2
       %v4u = OpTypeVector %uint 4
      %imgt = OpTypeImage %uint 2D 0 0 0 2 Rg32ui
      %pimg = OpTypePointer UniformConstant %imgt
      %ptex = OpTypePointer Image %uint
       %img = OpVariable %pimg UniformConstant
      %img2 = OpVariable %pimg UniformConstant
        %c0 = OpConstant %uint 0
        %c1 = OpConstant %uint 1
     %coord = OpConstantComposite %v2i %c0 %c0
      %main = OpFunction %void None %fn
         %l = OpLabel
       %ptr = OpImageTexelPointer %ptex %img %coord %c0
       %res = OpAtomicUMax %uint %ptr %c1 %c0 %c1
        %ld = OpLoad %imgt %img2
       %val = OpImageRead %v4u %ld %coord
              OpReturn
              OpFunctionEnd
'''


TEXEL_PTR_DUP = '''
               OpCapability Shader
               OpCapability StorageImageExtendedFormats
               OpMemoryModel Logical GLSL450
               OpEntryPoint GLCompute %main "main" %img_r32 %img
               OpExecutionMode %main LocalSize 1 1 1
               OpDecorate %img_r32 DescriptorSet 0
               OpDecorate %img_r32 Binding 0
               OpDecorate %img DescriptorSet 0
               OpDecorate %img Binding 1
       %void = OpTypeVoid
         %fn = OpTypeFunction %void
       %uint = OpTypeInt 32 0
        %v2i = OpTypeVector %uint 2
        %v4u = OpTypeVector %uint 4
   %imgt_r32 = OpTypeImage %uint 2D 0 0 0 2 R32ui
  %imgt_rg32 = OpTypeImage %uint 2D 0 0 0 2 Rg32ui
   %pimg_r32 = OpTypePointer UniformConstant %imgt_r32
  %pimg_rg32 = OpTypePointer UniformConstant %imgt_rg32
       %ptex = OpTypePointer Image %uint
    %img_r32 = OpVariable %pimg_r32 UniformConstant
        %img = OpVariable %pimg_rg32 UniformConstant
         %c0 = OpConstant %uint 0
         %c1 = OpConstant %uint 1
      %coord = OpConstantComposite %v2i %c0 %c0
       %main = OpFunction %void None %fn
          %l = OpLabel
     %ld_r32 = OpLoad %imgt_r32 %img_r32
       %v_32 = OpImageRead %v4u %ld_r32 %coord
        %ptr = OpImageTexelPointer %ptex %img %coord %c0
        %res = OpAtomicUMax %uint %ptr %c1 %c0 %c1
    %ld_rg32 = OpLoad %imgt_rg32 %img
       %v_rg = OpImageRead %v4u %ld_rg32 %coord
               OpReturn
               OpFunctionEnd
'''


@unittest.skipUnless(shutil.which('spirv-as') and shutil.which('spirv-val'), 'needs SPIRV-Tools')
class ImageOps(unittest.TestCase):
    def test_sample_and_fetch_offsets_lowered(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d); (d / 'a.spvasm').write_text(ASM)
            subprocess.run(['spirv-as', '--target-env', 'vulkan1.3', str(d / 'a.spvasm'), '-o', str(d / 'a.spv')], check=True)
            r = subprocess.run(['spirv-val', '--target-env', 'vulkan1.3', str(d / 'a.spv')], capture_output=True, text=True)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn('Offset-10213', r.stdout + r.stderr)
            m = spv.Module((d / 'a.spv').read_bytes())
            self.assertTrue(spv.lower_image_offsets(m))
            ops = [x[0] & 0xffff for x in m.ins]
            self.assertEqual(ops.count(105), 2)   # OpImageQueryLod: the two implicit-lod samples
            self.assertEqual(ops.count(103), 3)   # OpImageQuerySizeLod: one a sample
            self.assertEqual(ops.count(136), 6)   # OpFDiv: x and y of each sample
            for x in m.ins:
                op = x[0] & 0xffff
                if op in (87, 88, 89, 90, 95) and len(x) > (5 if op != 89 and op != 90 else 6):
                    self.assertFalse(x[5 if op not in (89, 90) else 6] & 0x10, 'an Offset operand is left')
            explicit = next(x for x in m.ins if x[0] & 0xffff == 88)
            self.assertEqual(explicit[5], 0x02)   # Lod stays, Offset goes
            (d / 'b.spv').write_bytes(m.data())
            r = subprocess.run(['spirv-val', '--target-env', 'vulkan1.3', str(d / 'b.spv')], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertFalse(spv.lower_image_offsets(spv.Module(m.data())))   # nothing left to do

    def test_txq_past_the_dimensions(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d); (d / 'a.spvasm').write_text(TXQ)
            subprocess.run(['spirv-as', '--target-env', 'vulkan1.3', str(d / 'a.spvasm'), '-o', str(d / 'a.spv')], check=True)
            r = subprocess.run(['spirv-val', '--target-env', 'vulkan1.3', str(d / 'a.spv')], capture_output=True, text=True)
            self.assertIn('Vector access is out of bounds', r.stdout + r.stderr)
            m = spv.Module((d / 'a.spv').read_bytes())
            self.assertEqual(spv.txq_extra_components(m), 1)
            ex = [x for x in m.ins if x[0] & 0xffff == spv.OP_COMPOSITE_EXTRACT]
            self.assertEqual([x[4] for x in ex], [0, 1])
            cp = next(x for x in m.ins if x[0] & 0xffff == spv.OP_COPY_OBJECT)
            self.assertEqual(m.consts[cp[3]][1], [1])
            (d / 'b.spv').write_bytes(m.data())
            r = subprocess.run(['spirv-val', '--target-env', 'vulkan1.3', str(d / 'b.spv')], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertEqual(spv.txq_extra_components(spv.Module(m.data())), 0)

    def test_texel_pointer_format_fixed(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d); (d / 'a.spvasm').write_text(TEXEL_PTR)
            subprocess.run(['spirv-as', '--target-env', 'vulkan1.3', str(d / 'a.spvasm'), '-o', str(d / 'a.spv')], check=True)
            r = subprocess.run(['spirv-val', '--target-env', 'vulkan1.3', str(d / 'a.spv')], capture_output=True, text=True)
            self.assertIn('OpImageTexelPointer-04658', r.stdout + r.stderr)
            m = spv.Module((d / 'a.spv').read_bytes())
            self.assertEqual(spv.fix_texel_pointer_formats(m), 1)
            (d / 'b.spv').write_bytes(m.data())
            r = subprocess.run(['spirv-val', '--target-env', 'vulkan1.3', str(d / 'b.spv')], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertEqual(spv.fix_texel_pointer_formats(spv.Module(m.data())), 0)

    def test_texel_pointer_dedup_existing_image(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d); (d / 'a.spvasm').write_text(TEXEL_PTR_DUP)
            subprocess.run(['spirv-as', '--target-env', 'vulkan1.3', str(d / 'a.spvasm'), '-o', str(d / 'a.spv')], check=True)
            r = subprocess.run(['spirv-val', '--target-env', 'vulkan1.3', str(d / 'a.spv')], capture_output=True, text=True)
            self.assertIn('OpImageTexelPointer-04658', r.stdout + r.stderr)
            m = spv.Module((d / 'a.spv').read_bytes())
            self.assertEqual(spv.fix_texel_pointer_formats(m), 1)
            img_ops = [tuple(ins[2:]) for ins in m.ins if ins[0] & 0xffff == spv.OP_TYPE_IMAGE]
            self.assertEqual(len(img_ops), len(set(img_ops)), f'duplicate OpTypeImage declarations: {img_ops}')
            (d / 'b.spv').write_bytes(m.data())
            r = subprocess.run(['spirv-val', '--target-env', 'vulkan1.3', str(d / 'b.spv')], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertEqual(spv.fix_texel_pointer_formats(spv.Module(m.data())), 0)


if __name__ == '__main__':
    unittest.main()
