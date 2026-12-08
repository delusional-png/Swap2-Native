using Ryujinx.Graphics.Shader.Decoders;
using Ryujinx.Graphics.Shader.IntermediateRepresentation;
using Ryujinx.Graphics.Shader.Translation;
using System;
using System.Collections.Generic;
using System.Numerics;
using static Ryujinx.Graphics.Shader.Instructions.InstEmitAluHelper;
using static Ryujinx.Graphics.Shader.Instructions.InstEmitHelper;
using static Ryujinx.Graphics.Shader.IntermediateRepresentation.OperandHelper;

namespace Ryujinx.Graphics.Shader.Instructions
{
    // Ampere attribute, memory and texture instructions. Field positions: Mesa NAK sm70_encode.rs (OpIpa, OpALd, OpASt, OpLd, OpSt, OpAtom, OpTex ...).
    static partial class InstEmit
    {
        public static void RegisterAmpereMemory(AmpereRegistrar x)
        {
            const InstProps N = InstProps.None;

            x(AmpereOpcodes.Ipa, InstName.Ipa, AIpa, N);
            x(AmpereOpcodes.IpaIdx, InstName.Ipa, AIpa, N);
            x(0x3ad, InstName.Ipa, ALdTram, N);
            x(AmpereOpcodes.Ald, InstName.Ald, AAld, N);
            x(AmpereOpcodes.Ast, InstName.Ast, AAst, N, writesRd: false);

            x(0x981, InstName.Ldg, ALdg, N);
            x(0x381, InstName.Ldg, ALdg, N);
            x(0xf8c, InstName.Atoms, AAtoms, N);
            x(0x986, InstName.Stg, AStg, N, writesRd: false);
            x(0x386, InstName.Stg, AStg, N, writesRd: false);
            x(0x98e, InstName.Red, ARed, N, writesRd: false);
            x(0x9a8, InstName.Atom, AAtomg, N);
            x(0x3a8, InstName.Atom, AAtomg, N);
            x(0x3a9, InstName.Atom, AAtomgCas, N);
            x(AmpereOpcodes.Ldl, InstName.Ldl, ALdLocalShared, N);
            x(0x984, InstName.Lds, ALdLocalShared, N);
            x(0x387, InstName.Stl, AStLocalShared, N, writesRd: false);
            x(0x987, InstName.Stl, AStLocalShared, N, writesRd: false);
            x(0x388, InstName.Sts, AStLocalShared, N, writesRd: false);
            x(0x988, InstName.Sts, AStLocalShared, N, writesRd: false);
            x(0x38c, InstName.Atoms, AAtoms, N);
            x(0x38d, InstName.Atoms, AAtomsCas, N);
            x(0x992, InstName.Membar, AMembar, N, writesRd: false);
            x(0x9ab, InstName.Membar, AErrbar, N, writesRd: false);

            x(0xb60, InstName.Tex, ATex, InstProps.Tex);
            x(0x361, InstName.Tex, ATex, InstProps.Tex);
            x(0x364, InstName.Tld4, ATex, InstProps.Tex);
            x(0x367, InstName.Tld, ATex, InstProps.Tex);
            x(0xf60, InstName.Tex, ATex, InstProps.Tex);
            x(0xf63, InstName.Tld4, ATex, InstProps.Tex);
            x(0xf66, InstName.Tld, ATex, InstProps.Tex);
            x(0xf6c, InstName.Txd, ATex, InstProps.Tex);
            x(0xf69, InstName.Tmml, ATex, InstProps.Tex);
            x(0x36a, InstName.Tmml, ATex, InstProps.Tex);
            x(0xb66, InstName.Tld, ATex, InstProps.Tex);
            x(0xb63, InstName.Tld4, ATex, InstProps.Tex);
            x(0xb69, InstName.Tmml, ATex, InstProps.Tex);
            x(0xb6c, InstName.Txd, ATex, InstProps.Tex);
            x(0x36d, InstName.Txd, ATex, InstProps.Tex);
            x(0xb6f, InstName.Txq, ATxq, InstProps.Tex);
            x(0x370, InstName.Txq, ATxq, InstProps.Tex);
            x(0xf6f, InstName.Txq, ATxq, InstProps.Tex);
            x(0xb97, InstName.Suld, ASurface, N);
            x(0xb99, InstName.Suld, ASurface, N);
            x(0xb9b, InstName.Sust, ASurface, N, writesRd: false);
            x(0xb9d, InstName.Sust, ASurface, N, writesRd: false);
            x(0x593, InstName.Suatom, ASuatom, N);
            x(0x595, InstName.Suatom, ASuatomCas, N);
            x(0x59f, InstName.Sured, ASured, N, writesRd: false);
            // The same seven with the handle in a register (64..72) instead of a constant buffer word: each 0x1ff below its bound form
            x(0x998, InstName.Suld, ASurface, N);
            x(0x99a, InstName.Suld, ASurface, N);
            x(0x99c, InstName.Sust, ASurface, N, writesRd: false);
            x(0x99e, InstName.Sust, ASurface, N, writesRd: false);
            x(0x394, InstName.Suatom, ASuatom, N);
            x(0x396, InstName.Suatom, ASuatomCas, N);
            x(0x3a0, InstName.Sured, ASured, N, writesRd: false);
            x(0xb1d, InstName.Bar, ABar, N, writesRd: false);
        }

        // ---- attributes ----

        // IPA Rd, a[addr] (0x326) or a[URa + addr] (0x526, the index a uniform register at 24..30): addr 64..72 in words, sample location 76..78 (default,
        // centroid, offset), frequency 78..80 (pass, constant, state). Like Maxwell's IPA.PASS, a perspective attribute is read divided by w: the shader
        // multiplies by 1 / a[0x7c] itself.
        public static void AIpa(EmitterContext context)
        {
            AmpereOp x = new(context.CurrOp);
            int addr = x.Bits(64, 72) << 2;

            // At an offset (location 2): the offset word is in the second source register (Mesa NAK's OpIpa, 32..40)
            Operand at = x.Bits(76, 78) == 2 ? Register(x.Bits(32, 40), RegisterType.Gpr) : null;

            Operand idxAddress = null;

            if (x.Opcode == AmpereOpcodes.IpaIdx)
            {
                idxAddress = context.IAdd(Register(x.Bits(24, 30), RegisterType.Uniform), Const(addr));
            }

            IpaOp ipaOp = x.Bits(78, 80) == 1 ? IpaOp.Constant : IpaOp.Pass;

            EmitIpa(context, idxAddress, addr, ipaOp, RegisterConsts.RegisterZeroIndex, false, x.Rd, at);
        }

        // LDTRAM Rd, a[addr] (0x3ad): a user attribute word as the triangle's vertices hold it, not interpolated (Mesa NAK's OpLdTram, which lowers load_input_vertex with it): addr 64..72
        // in words; with 72 clear (.AB) Rd gets vertex 0's word and Rd + 1 vertex 1's, with it set (.C) Rd gets vertex 2's.
        public static void ALdTram(EmitterContext context)
        {
            AmpereOp x = new(context.CurrOp);
            int addr = x.Bits(64, 72) << 2;
            bool vertexC = x.Bits(72, 73) != 0;

            if (addr is < AttributeConsts.UserAttributeBase or >= AttributeConsts.UserAttributeEnd)
            {
                throw new NotSupportedException($"LDTRAM of a[0x{addr:x}], not a user attribute");
            }

            int location = (addr - AttributeConsts.UserAttributeBase) >> 4;
            int component = (addr >> 2) & 3;

            for (int i = 0; i < (vertexC ? 1 : 2); i++)
            {
                if (x.Rd + i >= RegisterConsts.RegisterZeroIndex)
                {
                    break;
                }

                Operand value = context.Load(StorageKind.Input, IoVariable.UserDefinedPerVertex, null, Const(location * 3 + (vertexC ? 2 : i)), Const(component));

                context.Copy(Register(x.Rd + i, RegisterType.Gpr), value);
            }
        }

        // Geometry and tessellation stages. OUT (opcode 0x124 in the ALU forms): Rd = the new output handle, Ra the old, the stream in the second source; 78..80 emit (1),
        // cut (2) or both, none being OUTFINAL. ISBERD Rd, [Ra]: the stage buffer entry of a vertex, which only ALD reads: Ra passes through, as on Maxwell. A geometry shader
        // that ends its output through an exit stub sets it up first: LEPC R, R + offset → 0x357 installs it as the address EXIT continues at, and the stub runs OUTFINAL
        // and 0x957 before its own EXIT. Per thread, with no output to finish, EXIT just ends the invocation: LEPC writes its own address (only the stub setup reads it),
        // and 0x357 and 0x957 do nothing (Donkey Kong Bananza's geometry shader 5d537f7630ec3671, which writes its primitives to memory with ATOMG / STG and emits none)
        public static void RegisterAmpereGeometry(AmpereAluRegistrar alu, AmpereRegistrar x)
        {
            const InstProps N = InstProps.None;

            alu(0x124, InstName.Out, AOut);
            x(0x923, InstName.Isberd, AIsberd, N);
            x(0x34e, InstName.Lepc, ALepc, N);
            x(0x357, InstName.Nop, ANop, N, writesRd: false);
            x(0x957, InstName.Nop, ANop, N, writesRd: false);
        }

        public static void AOut(EmitterContext context)
        {
            AmpereOp x = new(context.CurrOp);
            int type = x.Bits(78, 80);

            if (type != 0)
            {
                EmitOut(context, (type & 1) != 0, (type & 2) != 0);
            }

            if (x.Rd < RegisterConsts.RegisterZeroIndex)
            {
                context.Copy(Register(x.Rd, RegisterType.Gpr), AGpr(x.Ra));
            }
        }

        public static void AIsberd(EmitterContext context)
        {
            AmpereOp x = new(context.CurrOp);

            int[] stage = context.TranslatorContext.GpuAccessor.QueryAmpereStageMemory();

            if (stage != null)
            {
                int mode = x.Bits(72, 80);
                int area = mode & ~0x0c;
                int width = mode & 0x0c;

                if (mode != 0x78 && (width == 0x0c || (area != 0x30 && area != 0xb0 && area != 0xf0)))
                {
                    throw AFail(context, $"ISBERD mode {mode:x2} in a task or mesh shader");
                }

                LsSize2 size = width switch { 0 => LsSize2.U8, 4 => LsSize2.U16, _ => LsSize2.B32 };
                int baseOffset = area == 0x30 ? stage[1] : stage[2];
                Operand addr = mode == 0x78 ? Const(stage[0])
                    : area == 0xb0 && stage.Length >= 7 ? context.IAdd(Const(stage[2]), AosToSoa(context, context.IAdd(AGpr(x.Ra), Const((int)x.SignedField(40, 64))), stage, size != LsSize2.B32))
                    : context.IAdd(AGpr(x.Ra), Const(baseOffset + (int)x.SignedField(40, 64)));
                EmitLoad(context, StorageKind.SharedMemory, size, addr, x.Rd, 0);
                return;
            }

            if (x.Rd < RegisterConsts.RegisterZeroIndex)
            {
                context.Copy(Register(x.Rd, RegisterType.Gpr), AGpr(x.Ra));
            }
        }

        private static Operand AosToSoa(EmitterContext context, Operand off, int[] stage, bool subword = false)
        {
            int n = Math.Max(stage[5], 1);
            Operand rel = context.ISubtract(off, Const(stage[4]));
            Operand inside = context.ICompareLessUnsigned(rel, Const(stage[6]));
            Operand w = context.ShiftRightU32(rel, Const(2));
            Operand v = AosVertex(context, w, n, (uint)Math.Max(stage[6], 0) / 4);
            Operand c = context.ISubtract(w, context.IMultiply(v, Const(n)));
            Operand soa = context.IAdd(context.IAdd(context.IMultiply(context.ShiftRightU32(v, Const(5)), Const(n * 0x80)), context.ShiftLeft(context.BitwiseAnd(v, Const(31)), Const(2))), context.ShiftLeft(c, Const(7)));
            if (subword)
            {
                soa = context.IAdd(soa, context.BitwiseAnd(rel, Const(3)));
            }
            return context.ConditionalSelect(inside, soa, off);
        }

        internal static Operand AosVertex(EmitterContext context, Operand w, int n, uint words)
        {
            uint m = ((1u << 18) + (uint)n - 1) / (uint)n;
            bool exact = (ulong)words * m < (1ul << 32);

            for (uint k = 0; exact && k < words; k++)
            {
                exact = (k * m) >> 18 == k / (uint)n;
            }

            return exact ? context.ShiftRightU32(context.IMultiply(w, Const((int)m)), Const(18)) : context.Add(Instruction.Divide, Local(), w, Const(n));
        }

        public static void ALepc(EmitterContext context)
        {
            AmpereOp x = new(context.CurrOp);

            if (x.Rd < RegisterConsts.RegisterZeroIndex)
            {
                context.Copy(Register(x.Rd, RegisterType.Gpr), Const((int)context.CurrOp.Address));
            }

            if (x.Rd + 1 < RegisterConsts.RegisterZeroIndex)
            {
                context.Copy(Register(x.Rd + 1, RegisterType.Gpr), Const(0));
            }
        }

        // ALD Rd, a[Ra + addr], vtx: addr 40..50, vertex 32..40, count - 1 74..76, patch 76, physical (Ra the whole address) 77, output 79
        public static void AAld(EmitterContext context)
        {
            AmpereOp x = new(context.CurrOp);

            if (!x.Bit(77) && x.Ra != RegisterConsts.RegisterZeroIndex)
            {
                throw AFail(context, "ALD with an offset register and an address");
            }

            EmitAld(context, x.Rd, x.Ra, x.Rb, x.Bits(40, 50), x.Bits(74, 76), x.Bit(76), x.Bit(79), x.Bit(77));
        }

        // AST a[Ra + addr], data (32..40), vtx (64..72)
        public static void AAst(EmitterContext context)
        {
            AmpereOp x = new(context.CurrOp);

            if (!x.Bit(77) && x.Ra != RegisterConsts.RegisterZeroIndex)
            {
                if (x.Bit(76))
                {
                    // AST.P addresses the patch map, including the six tessellation factors at 0..0x17. Welcome Tour's Bezel hull shader writes
                    // its outer factor at InvocationId * 4 (Ra), then its inner factor at 0x10. The ordinary attribute path only takes a fixed offset.
                    Operand address = GetSrcReg(context, x.Ra);

                    for (int i = 0; i <= x.Bits(74, 76) && x.Rb + i <= RegisterConsts.RegisterZeroIndex; i++)
                    {
                        AStorePatchIndexed(context, context.IAdd(address, Const(x.Bits(40, 50) + i * 4)), GetSrcReg(context, x.Rb + i));
                    }

                    return;
                }

                throw AFail(context, "AST with an offset register and an address");
            }

            EmitAst(context, x.Ra, x.Rb, x.Bits(40, 50), x.Bits(74, 76), x.Bit(76), x.Bit(77));
        }

        private static void AStorePatchIndexed(EmitterContext context, Operand address, Operand value)
        {
            Operand end = Label();
            Operand inner = Label();
            Operand user = Label();
            Operand word = context.ShiftRightU32(address, Const(2));

            context.BranchIfFalse(inner, context.ICompareLessUnsigned(word, Const(4)));
            context.Store(StorageKind.OutputPerPatch, IoVariable.TessellationLevelOuter, null, word, value);
            context.Branch(end);
            context.MarkLabel(inner);

            context.BranchIfFalse(user, context.ICompareLessUnsigned(word, Const(6)));
            context.Store(StorageKind.OutputPerPatch, IoVariable.TessellationLevelInner, null, context.ISubtract(word, Const(4)), value);
            context.Branch(end);
            context.MarkLabel(user);

            // A location must be constant in the SPIR-V interface, while its vector component may be indexed. Dispatch by location, with the
            // final half-vector bounded by the patch map's end (0x200). Addresses outside the map have no output, as for an invalid fixed offset.
            context.BranchIfTrue(end, context.ICompareGreaterOrEqualUnsigned(address, Const(AttributeConsts.UserAttributePerPatchEnd)));
            Operand relative = context.ISubtract(address, Const(AttributeConsts.UserAttributePerPatchBase));
            Operand location = context.ShiftRightU32(relative, Const(4));
            Operand component = context.BitwiseAnd(context.ShiftRightU32(relative, Const(2)), Const(3));

            for (int i = 0; i < (AttributeConsts.UserAttributePerPatchEnd - AttributeConsts.UserAttributePerPatchBase + 15) / 16; i++)
            {
                Operand next = Label();
                context.BranchIfFalse(next, context.ICompareEqual(location, Const(i)));
                context.Store(StorageKind.OutputPerPatch, IoVariable.UserDefined, null, Const(i), component, value);
                context.Branch(end);
                context.MarkLabel(next);
            }

            context.MarkLabel(end);
        }

        // ---- global memory ----

        // The 64-bit address of a global access: Ra (a pair with bit raPairBit, else 32 bits) plus a uniform register pair at urLo (a pair with bit 72) in
        // the uniform form (bit 91), plus the signed offset (40..64). The low word stays (UR + Ra + offset), the form Ryujinx's global-to-storage pass
        // traces back to a storage buffer table entry in c[0].
        private static (Operand Low, Operand High) AGlobalAddress(EmitterContext context, AmpereOp x, int raPairBit, int urLo, int extraOffset, int descBit)
        {
            bool uniformForm = x.Bit(91);
            bool raPair = uniformForm ? x.Bit(raPairBit) : x.Bit(72);
            int offset = (int)x.SignedField(40, 64) + extraOffset;

            Operand lo = Register(x.Ra, RegisterType.Gpr);
            Operand hi = raPair && x.Ra != RegisterConsts.RegisterZeroIndex ? Register(x.Ra + 1, RegisterType.Gpr) : Const(0);

            // desc[URb][Ra.64] (descBit: 76 in LDG / STG, 71 in ATOMG / RED; nvdisasm): URb is a memory descriptor (the compiler's cache policy), not part of the address
            if (uniformForm && !x.Bit(descBit))
            {
                int ur = x.Bits(urLo, urLo + 6);

                if (ur != RegisterConsts.UniformZeroIndex)
                {
                    Operand uLo = Register(ur, RegisterType.Uniform);
                    Operand uHi = x.Bit(72) ? Register(ur + 1, RegisterType.Uniform) : Const(0);

                    Operand sum = context.IAdd(uLo, lo);
                    Operand carry = context.ConditionalSelect(context.ICompareLessUnsigned(sum, uLo), Const(1), Const(0));

                    hi = context.IAdd(context.IAdd(uHi, hi), carry);
                    lo = sum;
                }
            }

            if (offset != 0)
            {
                Operand sum = context.IAdd(lo, Const(offset));
                Operand carry = offset > 0
                    ? context.ConditionalSelect(context.ICompareLessUnsigned(sum, lo), Const(1), Const(0))
                    : context.ConditionalSelect(context.ICompareGreaterUnsigned(sum, lo), Const(-1), Const(0));

                hi = context.IAdd(hi, carry);
                lo = sum;
            }

            return (lo, hi);
        }

        // LDG Rd, [Ra + UR + offset]: size 73..76; the uniform form (0x981) loads only where its predicate (64..67, stored as 7 - P; 67 inverts) holds,
        // and is zero elsewhere
        public static void ALdg(EmitterContext context)
        {
            AmpereOp x = new(context.CurrOp);
            LsSize size = (LsSize)x.Bits(73, 76);
            int count = GetVectorCount(size);
            StorageKind storageKind = GetStorageKind(size);

            Operand pred = null;

            if (x.Opcode == 0x981)
            {
                int p = 7 - x.Bits(64, 67);

                if (p != RegisterConsts.PredicateTrueIndex || x.Bit(67))
                {
                    Operand pr = Register(p, RegisterType.Predicate);
                    pred = x.Bit(67) ? context.BitwiseNot(pr) : pr;
                }
            }

            // The address is read once, before any result is written, the zeros of a false predicate too: the destination may be the address register (LDG.128 R0, [R0.64])
            (Operand[] los, Operand[] his) = (new Operand[count], new Operand[count]);

            for (int index = 0; index < count; index++)
            {
                (Operand lo, Operand hi) = AGlobalAddress(context, x, 90, 32, index * 4, 76);
                (los[index], his[index]) = (context.Copy(lo), context.Copy(hi));
            }

            Operand lblSkip = null;

            if (pred != null)
            {
                for (int index = 0; index < count && x.Rd + index < RegisterConsts.RegisterZeroIndex; index++)
                {
                    context.Copy(Register(x.Rd + index, RegisterType.Gpr), Const(0));
                }

                lblSkip = Label();
                context.BranchIfFalse(lblSkip, pred);
            }

            bool vector = count > 1 && storageKind == StorageKind.GlobalMemory && x.Rd + count <= RegisterConsts.RegisterZeroIndex;
            int group = vector ? ++context.GlobalVectorGroups : 0;

            for (int index = 0; index < count; index++)
            {
                if (x.Rd + index >= RegisterConsts.RegisterZeroIndex)
                {
                    break;
                }

                Operand value = context.Load(storageKind, los[index], his[index]);

                if (vector && value.AsgOp is Operation load)
                {
                    load.GlobalVectorCount = count;
                    load.GlobalVectorWord = index;
                    load.GlobalVectorGroup = group;
                }

                context.Copy(Register(x.Rd + index, RegisterType.Gpr), value);
            }

            if (lblSkip != null)
            {
                context.MarkLabel(lblSkip);
            }
        }

        // STG [Ra + UR + offset], Rb: UR at 64 in the uniform form (0x986)
        public static void AStg(EmitterContext context)
        {
            AmpereOp x = new(context.CurrOp);
            LsSize size = (LsSize)x.Bits(73, 76);

            if (size > LsSize.B128)
            {
                throw AFail(context, $"STG size {size}");
            }

            int count = GetVectorCount(size);
            StorageKind storageKind = GetStorageKind(size);

            for (int index = 0; index < count; index++)
            {
                bool isRz = x.Rb + index >= RegisterConsts.RegisterZeroIndex;
                Operand value = isRz ? Const(0) : Register(x.Rb + index, RegisterType.Gpr);

                (Operand lo, Operand hi) = AGlobalAddress(context, x, 90, 64, index * 4, 76);

                context.Store(storageKind, lo, hi, value);
            }
        }

        // RED [Ra + UR + offset], Rb: type 73..76, operation 87..90
        public static void ARed(EmitterContext context)
        {
            AmpereOp x = new(context.CurrOp);
            (Operand lo, Operand hi) = AGlobalAddress(context, x, 90, 64, 0, 71);
            AtomOp op = (AtomOp)x.Bits(87, 90);

            if (op is AtomOp.Inc or AtomOp.Dec && x.Bits(73, 75) is 0 or 1)
            {
                AGlobalIncDec(context, op, lo, hi, Register(x.Rb, RegisterType.Gpr));
                return;
            }

            EmitAtomicOp(context, StorageKind.GlobalMemory, op, (AtomSize)x.Bits(73, 76), lo, hi, Register(x.Rb, RegisterType.Gpr));
        }

        // ATOMG Rd, [Ra + UR + offset], Rb: operation 87..91; the uniform form keeps Ra's pair bit at 70
        public static void AAtomg(EmitterContext context)
        {
            AmpereOp x = new(context.CurrOp);
            (Operand lo, Operand hi) = AGlobalAddress(context, x, 70, 64, 0, 71);
            AtomOp op = (AtomOp)x.Bits(87, 91);
            Operand value = x.Rb >= RegisterConsts.RegisterZeroIndex ? Const(0) : Register(x.Rb, RegisterType.Gpr);

            Operand res = op is AtomOp.Inc or AtomOp.Dec && x.Bits(73, 75) is 0 or 1
                ? AGlobalIncDec(context, op, lo, hi, value)
                : EmitAtomicOp(context, StorageKind.GlobalMemory, op, (AtomSize)x.Bits(73, 76), lo, hi, value);

            ASet(context, x, res);
        }

        private static Operand AGlobalIncDec(EmitterContext context, AtomOp op, Operand lo, Operand hi, Operand value)
        {
            Operand loop = Label();
            context.MarkLabel(loop);
            Operand cur = context.Load(StorageKind.GlobalMemory, lo, hi);
            Operand next = op == AtomOp.Inc
                ? context.ConditionalSelect(context.ICompareGreaterOrEqualUnsigned(cur, value), Const(0), context.IAdd(cur, Const(1)))
                : context.ConditionalSelect(context.BitwiseOr(context.ICompareEqual(cur, Const(0)), context.ICompareGreaterUnsigned(cur, value)), value, context.IAdd(cur, Const(-1)));
            Operand prev = context.AtomicCompareAndSwap(StorageKind.GlobalMemory, lo, hi, cur, next);
            context.BranchIfFalse(loop, context.ICompareEqual(prev, cur));

            return cur;
        }

        // ATOMG.CAS Rd, [Ra + offset], Rb (expected), Rc (new value, 64..71) (0x3a9): PTX atom.cas, Rd the old value. 32 bits only (73..76 = 0)
        public static void AAtomgCas(EmitterContext context)
        {
            AmpereOp x = new(context.CurrOp);

            if (x.Bits(73, 76) != 0)
            {
                throw AFail(context, $"ATOMG.CAS size {x.Bits(73, 76)}");
            }

            (Operand lo, Operand hi) = AGlobalAddress(context, x, 70, 64, 0, 71);
            Operand expected = context.Copy(x.Rb >= RegisterConsts.RegisterZeroIndex ? Const(0) : Register(x.Rb, RegisterType.Gpr));
            Operand value = x.Bits(64, 72) >= RegisterConsts.RegisterZeroIndex ? Const(0) : Register(x.Bits(64, 72), RegisterType.Gpr);

            ASet(context, x, context.AtomicCompareAndSwap(StorageKind.GlobalMemory, lo, hi, expected, value));
        }

        // MEMBAR: the order of this thread's memory operations
        public static void AMembar(EmitterContext context)
        {
            context.MemoryBarrier();
        }

        // ERRBAR, after a MEMBAR: waits for errors of earlier memory operations to be reported, which here is nothing to do
        public static void AErrbar(EmitterContext context)
        {
        }

        // ATOMS.CAS Rd, [Ra + offset], Rb (expected), Rc (new value): Rd = 1 when the swap happened, not the old value (Fire Emblem Fortune's Weave's only use is a retry loop for a float add that repeats until Rd == 1).
        // Only the 32-bit form (operation 3 at 87..91, size 0) occurs
        public static void AAtomsCas(EmitterContext context)
        {
            AmpereOp x = new(context.CurrOp);
            Operand ra = x.Ra >= RegisterConsts.RegisterZeroIndex ? Const(0) : AStride(context, x, Register(x.Ra, RegisterType.Gpr));
            Operand offset = context.ShiftRightU32(context.IAdd(ra, Const((int)x.SignedField(40, 64))), Const(2));
            Operand expected = context.Copy(x.Rb >= RegisterConsts.RegisterZeroIndex ? Const(0) : Register(x.Rb, RegisterType.Gpr));
            Operand value = x.Rc >= RegisterConsts.RegisterZeroIndex ? Const(0) : Register(x.Rc, RegisterType.Gpr);
            Operand old = context.AtomicCompareAndSwap(StorageKind.SharedMemory, Const(context.ResourceManager.SharedMemoryId), offset, expected, value);

            ASet(context, x, !x.Bit(87) ? old : context.ConditionalSelect(context.ICompareEqual(old, expected), Const(1), Const(0)));
        }

        // ---- local and shared memory ----

        // A shared or local address register's stride, bits 78..79: it counts elements of 1, 4, 8 or 16 bytes (Fire Emblem Fortune's Weave has 1 on all its 32-bit and 2 on all its 64-bit accesses with a
        // register, whose code bounds that register by the element count). The field is a scale, not the access size: Pokemon Pokopia has 3 on 3,312 shared accesses of 4, 8 and 16 bytes
        private static Operand AStride(EmitterContext context, AmpereOp x, Operand ra)
        {
            int stride = x.Bits(78, 80);

            return stride == 0 ? ra : context.ShiftLeft(ra, Const(stride + 1));
        }

        // The 32-bit address of a local / shared access: Ra by its stride, plus the uniform register (at urLo in the uniform form, bit 91). LDSM keeps its mode in the stride's bits, so it passes
        // stride: false: scaled by that mode, Donkey Kong Bananza's upscaler read its transposed matrices (LDSM.MT88) four times too far along and the picture came out as an 8 x 8 lattice of garbage
        private static Operand ALocalAddress(EmitterContext context, AmpereOp x, int urLo, bool stride = true)
        {
            Operand ra = Register(x.Ra, RegisterType.Gpr);
            Operand addr = x.Ra == RegisterConsts.RegisterZeroIndex ? Const(0) : stride ? AStride(context, x, ra) : ra;

            if (x.Bit(91) && x.Bits(urLo, urLo + 6) != RegisterConsts.UniformZeroIndex)
            {
                addr = context.IAdd(addr, Register(x.Bits(urLo, urLo + 6), RegisterType.Uniform));
            }

            return addr;
        }

        // LDL / LDS Rd, [Ra + UR + offset]: UR at 32, size 73..76, offset 40..64
        public static void ALdLocalShared(EmitterContext context)
        {
            AmpereOp x = new(context.CurrOp);
            StorageKind kind = x.Opcode == AmpereOpcodes.Ldl ? StorageKind.LocalMemory : StorageKind.SharedMemory;

            EmitLoad(context, kind, (LsSize2)x.Bits(73, 76), ALocalAddress(context, x, 32), x.Rd, (int)x.SignedField(40, 64));
        }

        // STL / STS [Ra + UR + offset], Rb: UR at 64
        public static void AStLocalShared(EmitterContext context)
        {
            AmpereOp x = new(context.CurrOp);
            StorageKind kind = x.Opcode is 0x387 or 0x987 ? StorageKind.LocalMemory : StorageKind.SharedMemory;

            EmitStore(context, kind, (LsSize2)x.Bits(73, 76), ALocalAddress(context, x, 64), x.Rb, (int)x.SignedField(40, 64));
        }

        // ATOMS Rd, [Ra + offset], Rb: an atomic on shared memory, its operation (87..91) and size (73..76) as ATOMG's, its offset in bytes as STS's (Pokemon Pokopia's 51 compute shaders: ADD on
        // counters at the end of their shared memory, MAX; Splatoon Raiders has 6)
        public static void AAtoms(EmitterContext context)
        {
            AmpereOp x = new(context.CurrOp);
            bool one = x.Opcode == 0xf8c;

            // 0xf8c, ATOMS.POPC.INC: an increment by 1 with no source register, the operation field 10 (the hardware sums the warp's lanes on one address; per lane an add of 1). Its one user is
            // Pokemon Pokopia's luminance histogram, hist[bin]++ (2118ab534fac88c6): the field for Rb names a register the shader never wrote on three of its four paths. Other encodings stop here
            if (one ? x.Bits(87, 91) != 10 || !x.Bit(91) || x.Rd != RegisterConsts.RegisterZeroIndex : x.Bit(91))
            {
                throw AFail(context, "ATOMS with a uniform register");
            }

            Operand offset = context.ShiftRightU32(context.IAdd(ALocalAddress(context, x, 64), Const((int)x.SignedField(40, 64))), Const(2));
            Operand id = Const(context.ResourceManager.SharedMemoryId);

            if (one)
            {
                EmitAtomicOp(context, StorageKind.SharedMemory, AtomOp.Add, (AtomSize)x.Bits(73, 76), id, offset, Const(1));
                return;
            }

            Operand value = x.Rb >= RegisterConsts.RegisterZeroIndex ? Const(0) : Register(x.Rb, RegisterType.Gpr);
            AtomOp op = (AtomOp)x.Bits(87, 91);

            if (op is AtomOp.Inc or AtomOp.Dec && x.Bits(73, 75) is 0 or 1)
            {
                Operand loop = Label();
                context.MarkLabel(loop);
                Operand cur = context.Load(StorageKind.SharedMemory, id, offset);
                Operand next = op == AtomOp.Inc
                    ? context.ConditionalSelect(context.ICompareGreaterOrEqualUnsigned(cur, value), Const(0), context.IAdd(cur, Const(1)))
                    : context.ConditionalSelect(context.BitwiseOr(context.ICompareEqual(cur, Const(0)), context.ICompareGreaterUnsigned(cur, value)), value, context.IAdd(cur, Const(-1)));
                Operand prev = context.AtomicCompareAndSwap(StorageKind.SharedMemory, id, offset, cur, next);
                context.BranchIfFalse(loop, context.ICompareEqual(prev, cur));
                ASet(context, x, cur);
                return;
            }

            Operand res = EmitAtomicOp(context, StorageKind.SharedMemory, op, (AtomSize)x.Bits(73, 76), id, offset, value);

            ASet(context, x, res);
        }

        // ---- surfaces ----

        private static (int Handle, int CbufSlot, bool Bindless) ASurfaceHandle(EmitterContext context, AmpereOp x)
        {
            if (x.Opcode is 0x394 or 0x396 or 0x3a0 or 0x998 or 0x99a or 0x99c or 0x99e)
            {
                return (0, TextureOperation.DefaultCbufSlot, true);
            }

            (int handle, int cbufSlot) = ATexHandle(context, x);

            return (handle, cbufSlot, false);
        }

        // SULD Rd, [Ra] (0xb97 formatted with a channel mask at 72..76, 0xb99 binary with a size at 73..76) and SUST [Ra], Rb (0xb9b, 0xb9d): the handle as
        // a texture's (40..59), the dimension at 61..64 (1D, 1D buffer, 1D array, 2D, 2D array, 3D: Maxwell's SuDim). 0x998..0x99e: the same with the handle in Rc
        public static void ASurface(EmitterContext context)
        {
            AmpereOp x = new(context.CurrOp);
            (int handle, int cbufSlot, bool bindless) = ASurfaceHandle(context, x);
            bool formatted = x.Opcode is 0xb97 or 0xb9b or 0x998 or 0x99c;
            SuDim dim = (SuDim)x.Bits(61, 64);
            SuSize size = formatted ? 0 : (SuSize)x.Bits(73, 76);
            SuRgba mask = formatted ? (SuRgba)x.Bits(72, 76) : 0;

            if (x.Opcode is 0xb97 or 0xb99 or 0x998 or 0x99a)
            {
                EmitSuld(context, CacheOpLd.Ca, dim, size, handle, mask, x.Ra, x.Rd, x.Rc, formatted, false, bindless, cbufSlot);
            }
            else
            {
                EmitSust(context, CacheOpSt.Wb, dim, size, handle, mask, x.Ra, x.Rb, x.Rc, formatted, false, bindless, cbufSlot);
            }
        }

        public static void ASuatom(EmitterContext context)
        {
            AmpereOp x = new(context.CurrOp);
            (int handle, int cbufSlot, bool bindless) = ASurfaceHandle(context, x);

            if (x.Bits(81, 84) != 7)
            {
                throw AFail(context, "SUATOM with a predicate result");
            }

            EmitSuatom(context, (SuDim)x.Bits(61, 64), 0, (SuatomOp)x.Bits(87, 91), (SuatomSize)x.Bits(73, 76), handle, x.Ra, x.Rb, x.Rc, x.Rd, false, isBindless: bindless, compareAndSwap: false, cbufSlot: cbufSlot);
        }

        public static void ASuatomCas(EmitterContext context)
        {
            AmpereOp x = new(context.CurrOp);
            (int handle, int cbufSlot, bool bindless) = ASurfaceHandle(context, x);

            if (x.Bits(81, 84) != 7)
            {
                throw AFail(context, "SUATOM.CAS with a predicate result");
            }

            EmitSuatom(context, (SuDim)x.Bits(61, 64), 0, 0, (SuatomSize)x.Bits(73, 76), handle, x.Ra, x.Rb, x.Rc, x.Rd, false, isBindless: bindless, compareAndSwap: true, cbufSlot: cbufSlot);
        }

        public static void ASured(EmitterContext context)
        {
            AmpereOp x = new(context.CurrOp);
            int size = x.Bits(73, 76);
            (int handle, int cbufSlot, bool bindless) = ASurfaceHandle(context, x);

            if (size >= 6)
            {
                throw AFail(context, $"SURED size {size}");
            }

            if (size == (int)SuatomSize.U64)
            {
                EmitSuatom(context, (SuDim)x.Bits(61, 64), 0, (SuatomOp)x.Bits(87, 91), SuatomSize.U64, handle, x.Ra, x.Rb, x.Rc, RegisterConsts.RegisterZeroIndex, false, isBindless: bindless, compareAndSwap: false, cbufSlot: cbufSlot);
                return;
            }

            EmitSured(context, (SuDim)x.Bits(61, 64), 0, (RedOp)x.Bits(87, 90), (SuatomSize)size, handle, x.Ra, x.Rb, x.Rc, x.Bit(72), isBindless: bindless, cbufSlot: cbufSlot);
        }

        // BAR.SYNC: the workgroup barrier
        public static void ABar(EmitterContext context)
        {
            AmpereOp x = new(context.CurrOp);

            if (x.Bits(77, 80) != 0 && x.Bits(77, 80) != 4)
            {
                throw AFail(context, $"BAR mode {x.Bits(77, 80)}");
            }

            context.Barrier();
        }

        // ---- textures ----

        // Texture dimension (61..64) → Maxwell's TexDim
        private static TexDim ATexDim(EmitterContext context, int dim)
        {
            return dim switch
            {
                0 => TexDim._1d,
                4 => TexDim.Array1d,
                1 => TexDim._2d,
                5 => TexDim.Array2d,
                2 => TexDim._3d,
                3 => TexDim.Cube,
                7 => TexDim.ArrayCube,
                _ => throw AFail(context, $"texture dimension {dim}"),
            };
        }

        // The constant buffer word that holds the texture handle (40..59: word offset 0..14, bank 14..19). NVN keeps the handle table in c[2]
        // (0x20 + 8 slot), the texture buffer Ryujinx assumes; NVN2 compute's handles in c[0] are mapped there (AMapC0); a handle in another bank is passed
        // with its bank.
        private static (int Handle, int CbufSlot) ATexHandle(EmitterContext context, AmpereOp x)
        {
            (int bank, int offset) = AMapC0(context, x.Bits(54, 59), x.Bits(40, 54) * 4);

            return (offset >> 2, bank == 2 ? TextureOperation.DefaultCbufSlot : bank);
        }

        // The two source blocks of a texture instruction from Ra and Rb (n0 and n1 registers). With .SCR (60) the whole sequence was spread over the two
        // registers instead (4 → 2 + 2, 3 → 2 + 1, 2 → 1 + 1; NAK try_scalarize_tex).
        private static (List<Operand> A, List<Operand> B) ATexBlocks(EmitterContext context, AmpereOp x, int n0, int n1)
        {
            List<Operand> seq = [];

            void Take(int reg, int n)
            {
                for (int k = 0; k < n; k++)
                {
                    seq.Add(reg + k >= RegisterConsts.RegisterZeroIndex ? Const(0) : context.Copy(Register(reg + k, RegisterType.Gpr)));
                }
            }

            if (x.Bit(60))
            {
                int total = n0 + n1;

                if (total > 4)
                {
                    throw AFail(context, "texture .SCR with more than four sources");
                }

                int k0 = total >= 3 ? 2 : 1;

                Take(x.Ra, System.Math.Min(k0, total));
                Take(x.Rb, total - System.Math.Min(k0, total));
            }
            else
            {
                Take(x.Ra, n0);
                Take(x.Rb, n1);
            }

            return (seq.GetRange(0, n0), seq.GetRange(n0, seq.Count - n0));
        }

        // The results (mask 72..76) of a texture instruction to their registers: in order to Rd, Rd + 1, ...; with a second destination (64..72) the first
        // two to Rd and the others to it. .F16 (79): two results a register, packed as halves (the first two to Rd, the others to the second destination or
        // Rd + 1).
        private static void ATexResults(EmitterContext context, AmpereOp x, Operand[] results, bool f16)
        {
            int d0 = x.Rd;
            int d1 = x.Rc;
            bool split = d1 != RegisterConsts.RegisterZeroIndex;

            void Write(int reg, Operand value)
            {
                if (reg < RegisterConsts.RegisterZeroIndex)
                {
                    context.Copy(Register(reg, RegisterType.Gpr), value);
                }
            }

            if (d0 == RegisterConsts.RegisterZeroIndex)
            {
                return;
            }

            if (f16)
            {
                for (int pair = 0; pair * 2 < results.Length; pair++)
                {
                    Operand lo = results[pair * 2];
                    Operand hi = pair * 2 + 1 < results.Length ? results[pair * 2 + 1] : ConstF(0);
                    Write(pair == 0 ? d0 : split ? d1 : d0 + 1, context.PackHalf2x16(lo, hi));
                }

                return;
            }

            for (int i = 0; i < results.Length; i++)
            {
                Write(!split || i < 2 ? d0 + i : d1 + i - 2, results[i]);
            }
        }

        // TEX, TLD, TLD4, TMML, TXD. Source blocks (NAK nak_nir_lower_tex, SM70): A = array index, coordinates (TXD: coordinates, then the array index
        // with the offsets in its high half); B = LOD / bias, offset, depth reference, sample (TXD: the derivatives, x and y interleaved). The results are
        // read into locals, then written in Ampere's layout.
        public static void ATex(EmitterContext context)
        {
            AmpereOp x = new(context.CurrOp);
            int opcode = x.Opcode;

            // TEX through a handle in a register, not named by its offset: the compiler's form for a handle it read itself, usually from a table at a computed offset. BindlessElimination takes the
            // handle from there, as for Maxwell's TEX.B. The other fields are those of the bound form. The family (from upstream Banana Native eden/v0.3.42): 0xb60 + 3n are TEX, TLD4,
            // TLD, TMML, TXD bound; 0xf60 + 3n the same with the handle in a uniform register at 40..46 (other fields 0xb60 + 3n's); 0x361 + 3n (bit 59 set) the same with the handle
            // in a register, the first of the second source block, before the LOD (a census of Fire Emblem Fortune's Weave's 3,327 0x361: of the sources that an LDC just wrote,
            // always that place, with and without .SCR); Rc stays the second destination in all of them. 0xf63: TLD4 (Lichii b8c812b #112, f26ad43 #150), with a depth reference and
            // offsets as 0xb63 (Star Fox: 2 pixel shaders). 0xf6c: TXD (Star Fox: 281 of its 2,856 shaders, the Ampere instruction it stopped at). 0xf66 TLD (PRAGMATA: 17 shaders),
            // 0xf69 and 0x36a TMML (Kirby Air Riders: 4,776 pixel shaders), 0x364 and 0x367 TLD4 and TLD.
            Operand boundHandle = null;
            bool handleInB = opcode is 0x361 or 0x364 or 0x367 or 0x36a;
            // 0x36d is TXD with the handle in a register too, but it leads the first block, the coordinates after it: the second holds only the derivatives (upstream: PRAGMATA's
            // pixel shader b8246ccc36f8d648: Ra = R0, the texture word ORed with a separate sampler's; R1, R2 the coordinates; Rb = R20..R23, four products of the gradients)
            bool handleInA = opcode == 0x36d;
            bool bindless = handleInB || handleInA || opcode is 0xf60 or 0xf63 or 0xf66 or 0xf6c or 0xf69;

            if (opcode is 0xf60 or 0xf63 or 0xf66 or 0xf6c or 0xf69)
            {
                int ur = x.Bits(40, 46);

                boundHandle = ur == RegisterConsts.UniformZeroIndex ? Const(0) : context.Copy(Register(ur, RegisterType.Uniform));
            }

            if (bindless)
            {
                opcode = opcode is 0xf63 or 0xf66 or 0xf6c or 0xf69 ? opcode - 0x400 : opcode is 0x364 or 0x367 or 0x36a or 0x36d ? opcode + 0x7ff : 0xb60;
            }

            TexDim dim = ATexDim(context, x.Bits(61, 64));
            SamplerType type = ConvertSamplerType(dim);
            bool isArray = type.HasFlag(SamplerType.Array);
            int coords = type.Dimensions;
            int mask = x.Bits(72, 76);
            bool f16 = x.Bit(79) && opcode != 0xb6c;

            if (x.Bits(81, 84) != RegisterConsts.PredicateTrueIndex && opcode != 0xb69)
            {
                throw AFail(context, "texture residency predicate");
            }

            TextureFlags flags = TextureFlags.None;
            int lod = 0;
            bool offset = false, depth = false, ms = false, ptp = false;
            int n1 = 0;

            switch (opcode)
            {
                case 0xb60: // TEX: lod 87..90 (0 auto, 1 zero, 2 bias, 3 level), AOFFI 76, depth reference 78
                    lod = x.Bits(87, 90);
                    offset = x.Bit(76);
                    depth = x.Bit(78);
                    if (lod > 3)
                    {
                        throw AFail(context, $"TEX lod mode {lod}");
                    }

                    n1 = (lod >= 2 ? 1 : 0) + (offset ? 1 : 0) + (depth ? 1 : 0);
                    break;
                case 0xb66: // TLD: lod 87..90 (1 zero, 3 level), AOFFI 76, multisample 78
                    lod = x.Bits(87, 90);
                    offset = x.Bit(76);
                    ms = x.Bit(78);
                    if (lod is not 1 and not 3)
                    {
                        throw AFail(context, $"TLD lod mode {lod}");
                    }

                    flags |= TextureFlags.IntCoords;
                    n1 = (lod == 3 ? 1 : 0) + (offset ? 1 : 0) + (ms ? 1 : 0);
                    break;
                case 0xb63: // TLD4: offset mode 76..78 (1 AOFFI, 2 per texel), depth reference 78, component 87..89
                    int offMode = x.Bits(76, 78);
                    depth = x.Bit(78);
                    if (offMode == 3)
                    {
                        throw AFail(context, "TLD4 offset mode 3");
                    }

                    offset = offMode != 0;
                    ptp = offMode == 2;
                    flags |= TextureFlags.Gather;
                    n1 = (offMode == 2 ? 2 : offMode) + (depth ? 1 : 0);
                    break;
                case 0xb6c: // TXD: AOFFI 76
                    offset = x.Bit(76);
                    flags |= TextureFlags.Derivatives;
                    break;
            }

            (int handle, int cbufSlot) = bindless ? (0, TextureOperation.DefaultCbufSlot) : ATexHandle(context, x);
            List<Operand> sources = [];
            Operand arrayIndex = null;
            bool is1DTo2D = false;

            if (bindless)
            {
                flags |= TextureFlags.Bindless;
            }

            if (opcode == 0xb6c)
            {
                int n0 = coords + (isArray || offset ? 1 : 0);
                (List<Operand> a, List<Operand> b) = ATexBlocks(context, x, n0 + (handleInA ? 1 : 0), 2 * coords);

                if (handleInA)
                {
                    boundHandle = a[0];
                    a = a.GetRange(1, a.Count - 1);
                }

                // The handle leads the sources, as in the other bindless forms (BindlessElimination reads it there)
                if (bindless)
                {
                    sources.Add(boundHandle);
                }

                sources.AddRange(a.GetRange(0, coords));

                if (Sample1DAs2D && (type & SamplerType.Mask) == SamplerType.Texture1D)
                {
                    sources.Add(ConstF(0));
                    type = SamplerType.Texture2D | (type & SamplerType.Array);
                    is1DTo2D = true;
                }

                if (isArray)
                {
                    arrayIndex = context.BitwiseAnd(a[coords], Const(0xffff));
                }

                if (isArray)
                {
                    sources.Add(arrayIndex);
                }

                sources.AddRange(b);

                if (is1DTo2D)
                {
                    sources.Add(ConstF(0));
                    sources.Add(ConstF(0));
                }

                if (offset)
                {
                    for (int i = 0; i < coords; i++)
                    {
                        sources.Add(context.BitfieldExtractS32(a[coords], Const(16 + i * 4), Const(4)));
                    }

                    if (is1DTo2D)
                    {
                        sources.Add(Const(0));
                    }

                    flags |= TextureFlags.Offset;
                }
            }
            else
            {
                int n0 = coords + (isArray ? 1 : 0);
                (List<Operand> a, List<Operand> b) = ATexBlocks(context, x, n0, n1 + (handleInB ? 1 : 0));
                int ia = 0, ib = 0;

                if (handleInB)
                {
                    boundHandle = b[ib++];
                }

                if (bindless)
                {
                    sources.Add(boundHandle);
                }

                if (isArray)
                {
                    arrayIndex = a[ia++];
                }

                for (int i = 0; i < coords; i++)
                {
                    sources.Add(a[ia++]);
                }

                // nxnative: as on Maxwell (InstEmitTexture.cs), the descriptor decides between a 1D texture and a texture buffer, and with no type answer (no game's NVN2 shaders have one)
                // a plain fetch reads 2D at (x & 0x3FFF, x >> 14): a 1D texture, one row on the host, reads (x, 0) as before, and the host binds a texture buffer as rows of 16384 texels over
                // the same memory (nvn_mtl.m tbuf_as_2d). Every other 1D form cannot be a texture buffer and reads row 0. Pokemon Pokopia's KTGL light lists read 0 before this, as a dummy
                if (Sample1DAs2D && (type & SamplerType.Mask) == SamplerType.Texture1D)
                {
                    bool plainFetch = opcode == 0xb66 && !isArray && lod == 1 && !offset && !ms;

                    if (!plainFetch || context.TranslatorContext.GpuAccessor.QuerySamplerType(handle) != SamplerType.TextureBuffer)
                    {
                        if (plainFetch)
                        {
                            Operand fetchX = sources[^1];
                            sources[^1] = context.BitwiseAnd(fetchX, Const(0x3FFF));
                            sources.Add(context.ShiftRightU32(fetchX, Const(14)));
                            context.TranslatorContext.GpuAccessor.RecordTexelFetch1D(handle);
                        }
                        else
                        {
                            sources.Add(opcode == 0xb66 ? Const(0) : ConstF(0));
                        }

                        type = SamplerType.Texture2D | (type & SamplerType.Array);
                        is1DTo2D = true;
                    }
                }

                if (isArray)
                {
                    sources.Add(arrayIndex);
                }

                Operand lodValue = null;

                if ((opcode == 0xb60 && lod >= 2) || (opcode == 0xb66 && lod == 3))
                {
                    lodValue = b[ib++];
                }

                Operand off0 = offset ? b[ib++] : null;
                Operand off1 = ptp ? b[ib++] : null;

                if (depth)
                {
                    sources.Add(b[ib++]);
                    type |= SamplerType.Shadow;
                }

                // nxnative: the sample index is the register after the depth reference, but its source sits where an explicit LOD would, before the offsets:
                // the order TexturePass.InsertConstOffsets and the SPIR-V / GLSL code generators read (it was appended after the offsets, so a multisample
                // fetch with AOFFI read offset x as the sample index)
                if (ms)
                {
                    sources.Add(b[ib++]);
                    type |= SamplerType.Multisample;
                }

                if (opcode == 0xb60 || opcode == 0xb66)
                {
                    if (!ms && (lod == 1 || lod == 3))
                    {
                        sources.Add(lodValue ?? (opcode == 0xb66 ? Const(0) : ConstF(0)));
                        flags |= TextureFlags.LodLevel;
                    }
                }

                if (offset && opcode != 0xb63)
                {
                    for (int i = 0; i < coords; i++)
                    {
                        sources.Add(context.BitfieldExtractS32(off0, Const(i * 4), Const(4)));
                    }

                    if (is1DTo2D)
                    {
                        sources.Add(Const(0));
                    }

                    flags |= TextureFlags.Offset;
                }
                else if (offset)
                {
                    int texels = ptp ? 4 : 1;

                    for (int i = 0; i < coords * texels; i++)
                    {
                        Operand packed = (i >> 2 & 1) == 0 ? off0 : off1;
                        sources.Add(context.BitfieldExtractS32(packed, Const((i & 3) * 8), Const(6)));
                    }

                    flags |= ptp ? TextureFlags.Offsets : TextureFlags.Offset;
                }

                if (opcode == 0xb60 && lod == 2)
                {
                    sources.Add(lodValue);
                    flags |= TextureFlags.LodBias;
                }

                if (opcode == 0xb63 && !depth)
                {
                    sources.Add(Const(x.Bits(87, 89)));
                }

                if (opcode == 0xb66 && type == SamplerType.Texture1D && lod == 1 && !offset)
                {
                    if (context.TranslatorContext.GpuAccessor.QuerySamplerType(handle) == SamplerType.TextureBuffer)
                    {
                        type = SamplerType.TextureBuffer;
                        sources.RemoveAt(sources.Count - 1);
                        flags &= ~TextureFlags.LodLevel;
                    }
                }
            }

            int count = BitOperations.PopCount((uint)mask);
            Operand[] results = new Operand[count];

            for (int i = 0; i < count; i++)
            {
                results[i] = Local();
            }

            if (opcode == 0xb69)
            {
                ATmml(context, type, flags, handle, cbufSlot, mask, results, sources.ToArray());
            }
            else
            {
                SetBindingPair setAndBinding = bindless ? default : context.ResourceManager.GetTextureOrImageBinding(
                    Instruction.TextureSample,
                    type,
                    TextureFormat.Unknown,
                    flags,
                    cbufSlot,
                    handle);

                context.TextureSample(type, flags, setAndBinding, mask, results, sources.ToArray());
            }

            ATexResults(context, x, results, f16);
        }

        // TMML: the LOD a sample would use, x and y in 8.8 fixed point (as Maxwell's)
        private static void ATmml(EmitterContext context, SamplerType type, TextureFlags flags, int handle, int cbufSlot, int mask, Operand[] results, Operand[] sources)
        {
            // A handle in a register (0xf69, 0x36a): bound later by BindlessElimination, as the other bindless forms and Maxwell's TMML.B
            SetBindingPair setAndBinding = (flags & TextureFlags.Bindless) != 0 ? default
                : context.ResourceManager.GetTextureOrImageBinding(Instruction.Lod, type, TextureFormat.Unknown, flags, cbufSlot, handle);
            int r = 0;

            for (int comp = 0; comp < 4; comp++)
            {
                if ((mask & (1 << comp)) == 0)
                {
                    continue;
                }

                if (comp >= 2)
                {
                    context.Copy(results[r++], Const(0));
                    continue;
                }

                Operand res = context.Lod(type, flags, setAndBinding, comp ^ 1, sources);
                // Banana Native: unsigned 24.8 with a negative LOD (a magnified texture) clamped to 0, as the hardware returns it
                context.Copy(results[r++], context.FP32ConvertToU32(context.FPMultiply(context.FPMaximum(res, ConstF(0.0f)), ConstF(256.0f))));
            }
        }

        // TXQ Rd, Ra: query 62..64 (dimensions with Ra the LOD, texture type); results as the other texture instructions
        public static void ATxq(EmitterContext context)
        {
            AmpereOp x = new(context.CurrOp);
            int query = x.Bits(62, 64);
            int mask = x.Bits(72, 76);
            // 0x370 is to 0xb6f as 0x361 to 0xb60: the handle in a register, Ra, with the LOD after it (Fire Emblem Fortune's Weave's lighting: MOV R1c, R64; MOV R1d, RZ; TXQ R1d, R1c). The shape
            // has no field here and the size query does not depend on it, so 2D, as Maxwell's bindless TXQ
            // 0xf6f is to 0xb6f as 0xf60 to 0xb60: the handle in a uniform register at 40..46, Ra the LOD (upstream Banana Native: PRAGMATA's 12 shaders, the size of a texture whose
            // handle a ULDC read)
            bool inUniform = x.Opcode == 0xf6f;
            bool bindless = x.Opcode == 0x370 || inUniform;
            (int handle, int cbufSlot) = bindless ? (0, TextureOperation.DefaultCbufSlot) : ATexHandle(context, x);
            SamplerType type = bindless ? SamplerType.Texture2D : context.TranslatorContext.GpuAccessor.QuerySamplerType(handle);
            TextureFlags flags = bindless ? TextureFlags.Bindless : TextureFlags.None;

            // A size query that asks for component 2 (the depth or the layer count) of a texture typed plain 2D: a 2D texture has no such component (the SPIR-V size
            // vector has two, and spirv-val refuses the extract: 74 of Zelda: Ocarina of Time's effect shaders, whose slots 4 and 5 are only queried, so the answer
            // table's 2D fallback typed them). The query is the shader's evidence that the texture has layers: it is declared a 2D array, which a plain 2D texture
            // also binds as (a one-layer array view), and the query then answers the real count
            if (query == 0 && (mask & 4) != 0 && (type & SamplerType.Mask) == SamplerType.Texture2D && (type & (SamplerType.Array | SamplerType.Multisample)) == 0)
            {
                type |= SamplerType.Array;
            }

            int count = BitOperations.PopCount((uint)mask);
            Operand[] results = new Operand[count];

            for (int i = 0; i < count; i++)
            {
                results[i] = Local();
            }

            Operand Src(int reg) => reg >= RegisterConsts.RegisterZeroIndex ? Const(0) : context.Copy(Register(reg, RegisterType.Gpr));

            Operand Ur(int ur) => ur == RegisterConsts.UniformZeroIndex ? Const(0) : context.Copy(Register(ur, RegisterType.Uniform));

            Operand[] sources = inUniform ? [Ur(x.Bits(40, 46)), Src(x.Ra)] : bindless ? [Src(x.Ra), Src(x.Ra + 1)] : [Src(x.Ra)];

            if (query == 0)
            {
                SetBindingPair setAndBinding = bindless ? default : context.ResourceManager.GetTextureOrImageBinding(
                    Instruction.TextureQuerySize, type, TextureFormat.Unknown, TextureFlags.None, cbufSlot, handle);
                int r = 0;

                for (int comp = 0; comp < 4; comp++)
                {
                    if ((mask & (1 << comp)) != 0)
                    {
                        context.Copy(results[r++], context.TextureQuerySize(type, flags, setAndBinding, comp, sources));
                    }
                }
            }
            else if (query == 1)
            {
                SetBindingPair setAndBinding = bindless ? default : context.ResourceManager.GetTextureOrImageBinding(
                    Instruction.TextureQuerySamples, type, TextureFormat.Unknown, TextureFlags.None, cbufSlot, handle);
                int r = 0;

                for (int comp = 0; comp < 4; comp++)
                {
                    if ((mask & (1 << comp)) != 0)
                    {
                        context.Copy(results[r++], comp == 2 ? context.TextureQuerySamples(type, flags, setAndBinding, sources) : Const(0));
                    }
                }
            }
            else
            {
                throw AFail(context, $"TXQ query {query}");
            }

            ATexResults(context, x, results, false);
        }
    }
}
