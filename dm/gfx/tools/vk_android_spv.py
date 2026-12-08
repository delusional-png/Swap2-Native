"""SPIR-V reading and the few rewrites the Android Vulkan library needs (vk_android_build.py): the descriptor set / binding renumbering into the Vulkan ABI
(dm/gfx/nvn/dmsh_abi_vk.h), vertex outputs that start as (0, 0, 0, 1), the GL depth and alpha test constants, the integer-output and dual-source variants, the
viewport mask of an emulated passthrough geometry shader, and the facts the reflection reads (resources, vertex inputs, colour outputs, capabilities). The translator's modules are taken as they come; every rewrite keeps the module valid for spirv-val --target-env vulkan1.3."""
import collections, heapq, struct

MAGIC = 0x07230203
# opcodes
OP_NAME, OP_EXTENSION, OP_EXT_INST_IMPORT, OP_EXT_INST, OP_ENTRY_POINT, OP_EXECUTION_MODE, OP_CAPABILITY = 5, 10, 11, 12, 15, 16, 17
OP_TYPE_VOID, OP_TYPE_BOOL, OP_TYPE_INT, OP_TYPE_FLOAT, OP_TYPE_VECTOR, OP_TYPE_IMAGE, OP_TYPE_SAMPLER, OP_TYPE_SAMPLED_IMAGE = 19, 20, 21, 22, 23, 25, 26, 27
OP_TYPE_ARRAY, OP_TYPE_RUNTIME_ARRAY, OP_TYPE_STRUCT, OP_TYPE_POINTER = 28, 29, 30, 32
OP_CONSTANT, OP_CONSTANT_COMPOSITE, OP_FUNCTION, OP_FUNCTION_END, OP_VARIABLE, OP_LOAD, OP_STORE = 43, 44, 54, 56, 59, 61, 62
OP_ACCESS_CHAIN, OP_IN_BOUNDS_ACCESS_CHAIN, OP_DECORATE, OP_MEMBER_DECORATE = 65, 66, 71, 72
OP_COMPOSITE_EXTRACT, OP_COMPOSITE_INSERT, OP_COPY_OBJECT, OP_BITCAST, OP_FADD, OP_FMUL = 81, 82, 83, 124, 129, 133
OP_SAMPLED_IMAGE = 86
OP_EMIT_VERTEX, OP_EMIT_STREAM_VERTEX, OP_LABEL, OP_RETURN, OP_RETURN_VALUE, OP_IMAGE_TEXEL_POINTER = 218, 220, 248, 253, 254, 60
OP_SPEC_CONSTANT_FALSE, OP_SELECT, OP_IMAGE_READ, OP_IMAGE_WRITE = 49, 169, 98, 99
# decorations, storage classes, builtins
DEC_SPEC_ID, DEC_BLOCK, DEC_BUFFER_BLOCK, DEC_BUILTIN, DEC_LOCATION, DEC_BINDING, DEC_SET = 1, 2, 3, 11, 30, 33, 34
SC_UNIFORM_CONSTANT, SC_INPUT, SC_UNIFORM, SC_OUTPUT, SC_FUNCTION, SC_PUSH_CONSTANT, SC_STORAGE_BUFFER = 0, 1, 2, 3, 7, 9, 12
BUILTIN_POSITION = 0
# VkDescriptorType
VK_SAMPLER, VK_COMBINED, VK_SAMPLED_IMAGE, VK_STORAGE_IMAGE, VK_UNIFORM_TEXEL, VK_STORAGE_TEXEL, VK_UNIFORM_BUFFER, VK_STORAGE_BUFFER = 0, 1, 2, 3, 4, 5, 6, 7
DIM_BUFFER = 5
EXEC_MODELS = {0: 'vs', 1: 'hs', 2: 'ds', 3: 'gs', 4: 'ps', 5: 'cs', 5364: 'ts', 5365: 'ms'}
CAPS = {1: 'Shader', 2: 'Geometry', 3: 'Tessellation', 25: 'ImageGatherExtended', 27: 'StorageImageMultisample', 34: 'ImageCubeArray', 35: 'SampleRateShading',
        43: 'Sampled1D', 44: 'Image1D', 45: 'SampledCubeArray', 46: 'SampledBuffer', 47: 'ImageBuffer', 48: 'ImageMSArray', 49: 'StorageImageExtendedFormats', 50: 'ImageQuery',
        51: 'DerivativeControl', 52: 'InterpolationFunction', 54: 'GeometryStreams', 4427: 'DrawParameters', 9: 'Float16', 10: 'Float64', 11: 'Int64', 12: 'Int64Atomics', 22: 'Int16', 39: 'Int8', 32: 'ClipDistance', 33: 'CullDistance', 53: 'TransformFeedback',
        55: 'StorageImageReadWithoutFormat', 56: 'StorageImageWriteWithoutFormat', 57: 'MultiViewport', 61: 'GroupNonUniform', 62: 'GroupNonUniformVote',
        63: 'GroupNonUniformArithmetic', 64: 'GroupNonUniformBallot', 65: 'GroupNonUniformShuffle', 66: 'GroupNonUniformShuffleRelative', 67: 'GroupNonUniformClustered',
        68: 'GroupNonUniformQuad', 4423: 'SubgroupBallotKHR', 4431: 'SubgroupVoteKHR', 5251: 'GeometryShaderPassthroughNV', 5254: 'ShaderViewportIndexLayerEXT',
        5255: 'ShaderViewportMaskNV', 5347: 'PhysicalStorageBufferAddresses', 5363: 'FragmentShaderSampleInterlockEXT', 5372: 'FragmentShaderShadingRateInterlockEXT',
        5378: 'FragmentShaderPixelInterlockEXT', 5379: 'DemoteToHelperInvocation', 6022: 'CooperativeMatrixKHR', 6033: 'AtomicFloat32AddEXT',
        5013: 'ImageGatherBiasLodAMD', 5568: 'IntegerFunctions2INTEL', 5283: 'MeshShadingEXT'}


def string_at(words, i):
    """A nul-terminated literal string starting at words[i] → (text, index of the word after it)"""
    out = bytearray()
    while i < len(words):
        b = struct.pack('<I', words[i]); i += 1
        if 0 in b: out += b[:b.index(0)]; break
        out += b
    return out.decode('utf-8', 'replace'), i


def lit_string(text):
    b = text.encode() + b'\0'
    b += b'\0' * (-len(b) % 4)
    return list(struct.unpack('<%dI' % (len(b) // 4), b))


class Module:
    def __init__(self, data):
        if len(data) % 4 or len(data) < 20: raise ValueError('not a SPIR-V module (length)')
        w = list(struct.unpack('<%dI' % (len(data) // 4), data))
        if w[0] != MAGIC: raise ValueError('not a SPIR-V module (magic)')
        self.header, self.ins, i = w[:5], [], 5
        while i < len(w):
            n = w[i] >> 16
            if not n or i + n > len(w): raise ValueError('malformed SPIR-V instruction at word %d' % i)
            self.ins.append(w[i:i + n]); i += n
        self.index()

    def index(self):
        self.names, self.decos, self.types, self.consts, self.vars, self.caps, self.exts = {}, {}, {}, {}, {}, [], []
        self.entry = None; self.modes = []
        for x in self.ins:
            op = x[0] & 0xffff
            if op == OP_NAME: self.names[x[1]] = string_at(x, 2)[0]
            elif op == OP_DECORATE: self.decos.setdefault(x[1], {})[x[2]] = x[3:]
            elif op == OP_CAPABILITY: self.caps.append(x[1])
            elif op == OP_EXTENSION: self.exts.append(string_at(x, 1)[0])
            elif op == OP_ENTRY_POINT: self.entry = x
            elif op == OP_EXECUTION_MODE: self.modes.append(x[2:])
            elif 19 <= op <= 39: self.types[x[1]] = x
            elif op == OP_CONSTANT: self.consts[x[2]] = (x[1], x[3:])
            elif op == OP_VARIABLE and len(x) >= 4: self.vars[x[2]] = (x[1], x[3])

    def data(self):
        return struct.pack('<%dI' % (5 + sum(len(x) for x in self.ins)), *self.header, *(v for x in self.ins for v in x))

    def new_id(self):
        i = self.header[3]; self.header[3] += 1; return i

    @property
    def model(self): return EXEC_MODELS.get(self.entry[1]) if self.entry else None

    def entry_point(self):   # the OpEntryPoint instruction
        if self.entry is None: raise ValueError('module has no OpEntryPoint')
        return self.entry

    def interface(self):
        e = self.entry_point(); _, k = string_at(e, 3)
        return e[k:]

    def op(self, ident): return self.types[ident][0] & 0xffff if ident in self.types else None

    def pointee(self, ptr):   # OpTypePointer → (storage class, type)
        t = self.types[ptr]; return t[2], t[3]

    def strip_arrays(self, t):
        """(element type, descriptor count): count 0 for a runtime array"""
        count = 1
        while self.op(t) in (OP_TYPE_ARRAY, OP_TYPE_RUNTIME_ARRAY):
            x = self.types[t]
            if self.op(t) == OP_TYPE_RUNTIME_ARRAY: count = 0; t = x[2]; continue
            n = self.consts.get(x[3], (0, [0]))[1][0]
            count *= n; t = x[2]
        return t, count

    def int_type(self, t):   # (width, signed) of an OpTypeInt, or None
        x = self.types.get(t)
        return (x[2], x[3]) if x and x[0] & 0xffff == OP_TYPE_INT else None

    def scalar_of(self, t):   # the component type of a scalar or vector
        return self.types[t][2] if self.op(t) == OP_TYPE_VECTOR else t

    def find_type(self, op, *operands):
        for i, x in self.types.items():
            if x[0] & 0xffff == op and x[2:] == list(operands): return i
        return None

    def add_type(self, op, *operands):
        """An existing type with these operands, or a new one placed after the last type / constant declaration"""
        i = self.find_type(op, *operands)
        if i is not None: return i
        i = self.new_id(); x = [(2 + len(operands)) << 16 | op, i, *operands]
        self._insert_decl(x); self.types[i] = x
        return i

    def add_const(self, ty, value):
        for i, (t, v) in self.consts.items():
            if t == ty and v == [value]: return i
        i = self.new_id(); x = [4 << 16 | OP_CONSTANT, ty, i, value]
        self._insert_decl(x); self.consts[i] = (ty, [value])
        return i

    def _insert_decl(self, x):   # after the last type, constant or global variable: before the first function
        at = next(k for k, y in enumerate(self.ins) if y[0] & 0xffff == OP_FUNCTION)
        self.ins.insert(at, x)

    def resources(self):
        """Descriptor variables → [{id, name, set, binding, desc, count, dim, rw}] in declaration order"""
        out = []
        for vid, (ptr, sc) in self.vars.items():
            d = self.decos.get(vid, {})
            if DEC_BINDING not in d: continue
            _, t = self.pointee(ptr)
            elem, count = self.strip_arrays(t)
            e = {'id': vid, 'name': self.names.get(vid, ''), 'set': d.get(DEC_SET, [0])[0], 'binding': d[DEC_BINDING][0], 'count': count, 'dim': None}
            eop = self.op(elem)
            if sc == SC_UNIFORM and self.op(elem) == OP_TYPE_STRUCT:
                e['desc'] = VK_STORAGE_BUFFER if DEC_BUFFER_BLOCK in self.decos.get(elem, {}) else VK_UNIFORM_BUFFER
            elif sc == SC_STORAGE_BUFFER: e['desc'] = VK_STORAGE_BUFFER
            elif sc == SC_UNIFORM_CONSTANT:
                if eop == OP_TYPE_SAMPLER: e['desc'] = VK_SAMPLER
                else:
                    img = self.types[elem][2] if eop == OP_TYPE_SAMPLED_IMAGE else elem
                    if self.op(img) != OP_TYPE_IMAGE: raise ValueError(f'resource {e["name"]}: type {eop} is not an image, sampler or block')
                    _, _, sampled_t, dim, depth, arrayed, ms, sampled = self.types[img][:8]
                    e['dim'] = {'dim': dim, 'depth': depth == 1, 'array': bool(arrayed), 'ms': bool(ms), 'type': self.int_type(sampled_t)}
                    if eop == OP_TYPE_SAMPLED_IMAGE: e['desc'] = VK_COMBINED
                    elif sampled == 2: e['desc'] = VK_STORAGE_TEXEL if dim == DIM_BUFFER else VK_STORAGE_IMAGE
                    else: e['desc'] = VK_UNIFORM_TEXEL if dim == DIM_BUFFER else VK_SAMPLED_IMAGE
            else: raise ValueError(f'resource {e["name"]}: storage class {sc}')
            out.append(e)
        return out

    def set_binding(self, vid, s, b):
        for x in self.ins:
            if x[0] & 0xffff == OP_DECORATE and x[1] == vid:
                if x[2] == DEC_SET: x[3] = s
                elif x[2] == DEC_BINDING: x[3] = b
        d = self.decos.setdefault(vid, {})
        if DEC_SET not in d:   # a resource without a set decoration is in set 0: give it its set explicitly
            at = next(k for k, y in enumerate(self.ins) if y[0] & 0xffff == OP_DECORATE and y[1] == vid)
            self.ins.insert(at, [4 << 16 | OP_DECORATE, vid, DEC_SET, s])
        d[DEC_SET] = [s]; d[DEC_BINDING] = [b]

    def io(self, sc):
        """Location-decorated Input / Output variables of the entry point → {location: (variable, value type)}"""
        out = {}
        for vid in self.interface():
            ptr, c = self.vars.get(vid, (None, None))
            if c != sc: continue
            d = self.decos.get(vid, {})
            if DEC_LOCATION in d: out[d[DEC_LOCATION][0]] = (vid, self.pointee(ptr)[1])
        return out

    def builtin_var(self, sc, builtin):
        """(variable, member index or None) of a builtin in the interface: a variable decorated with it, or a block member"""
        for vid in self.interface():
            ptr, c = self.vars.get(vid, (None, None))
            if c != sc: continue
            if self.decos.get(vid, {}).get(DEC_BUILTIN) == [builtin]: return vid, None
            t = self.pointee(ptr)[1]
            for x in self.ins:
                if x[0] & 0xffff == OP_MEMBER_DECORATE and x[1] == t and x[3] == DEC_BUILTIN and x[4] == builtin: return vid, x[2]
        return None, None

    def entry_function(self): return self.entry_point()[2]

    def function_range(self, fid):   # (index of OpFunction, index of OpFunctionEnd)
        a = next(k for k, x in enumerate(self.ins) if x[0] & 0xffff == OP_FUNCTION and x[2] == fid)
        return a, next(k for k in range(a, len(self.ins)) if self.ins[k][0] & 0xffff == OP_FUNCTION_END)

    def uses(self):
        """id → [instruction indices that take it as an operand] (operand positions are not decoded: a literal equal to an id counts too, which only widens the search)"""
        u = {}
        for k, x in enumerate(self.ins):
            for v in x[1:]: u.setdefault(v, []).append(k)
        return u


def defined_id(x):
    """The result id of an instruction with a result type (or a type / label), else None: [opcode, type, result, ...] for most"""
    op = x[0] & 0xffff
    if 19 <= op <= 39 or op in (OP_LABEL, OP_EXT_INST_IMPORT): return x[1]
    if op in (OP_LOAD, OP_ACCESS_CHAIN, OP_IN_BOUNDS_ACCESS_CHAIN, OP_COMPOSITE_EXTRACT, OP_COPY_OBJECT, OP_BITCAST, OP_VARIABLE, OP_CONSTANT, OP_CONSTANT_COMPOSITE): return x[2]
    return None


def first_block_insert_point(m, fid):
    """The index in m.ins right after the entry function's first label and its OpVariable declarations"""
    a, _ = m.function_range(fid)
    k = next(k for k in range(a, len(m.ins)) if m.ins[k][0] & 0xffff == OP_LABEL) + 1
    while m.ins[k][0] & 0xffff == OP_VARIABLE: k += 1
    return k


def vec4_const(m, f32, vals):
    vt = m.add_type(OP_TYPE_VECTOR, f32, 4)
    ids = [m.add_const(f32, struct.unpack('<I', struct.pack('<f', v))[0]) for v in vals]
    for i, x in enumerate(m.ins):
        if x[0] & 0xffff == OP_CONSTANT_COMPOSITE and x[1] == vt and x[3:] == ids: return x[2]
    c = m.new_id(); m._insert_decl([7 << 16 | OP_CONSTANT_COMPOSITE, vt, c, *ids])
    return c


def init_outputs(m, extra_locations=()):
    """Vertex outputs start as (0, 0, 0, 1) before the body runs, as an unwritten component reads on the hardware (dmsh_build.py vs_init); extra_locations get new
    vec4 outputs holding that value, for paired pixel shaders that read what this shader does not write (vs_pad). → the locations added"""
    outs = m.io(SC_OUTPUT)
    f32 = m.find_type(OP_TYPE_FLOAT, 32)
    if f32 is None: return []
    one = vec4_const(m, f32, (0.0, 0.0, 0.0, 1.0))
    vt = m.find_type(OP_TYPE_VECTOR, f32, 4)
    added = []
    for loc in sorted(set(extra_locations) - set(outs)):
        ptr = m.add_type(OP_TYPE_POINTER, SC_OUTPUT, vt)
        v = m.new_id(); m._insert_decl([4 << 16 | OP_VARIABLE, ptr, v, SC_OUTPUT]); m.vars[v] = (ptr, SC_OUTPUT)
        at = next(k for k, y in enumerate(m.ins) if y[0] & 0xffff == OP_DECORATE)
        m.ins.insert(at, [4 << 16 | OP_DECORATE, v, DEC_LOCATION, loc]); m.decos[v] = {DEC_LOCATION: [loc]}
        name = lit_string(f'dm_pad{loc}'); m.ins.insert(at, [(2 + len(name)) << 16 | OP_NAME, v, *name])
        ep = m.entry; ep.append(v); ep[0] = len(ep) << 16 | OP_ENTRY_POINT
        outs[loc] = (v, vt); added.append(loc)
    k = first_block_insert_point(m, m.entry_function())
    stores = [[3 << 16 | OP_STORE, v, one] for loc, (v, t) in sorted(outs.items()) if t == vt]
    m.ins[k:k] = stores
    return added


def gl_depth(m, spec_id):
    """The GL depth convention (near = -w, NVN's default) under a specialization constant: z' = fma(z, 0.5, w * 0.5) of the position output, selected when the bool
    constant spec_id is true (default false: z as translated, NVN's near = 0), before every return of the entry function or before every vertex a geometry shader emits
    (dmsh_build.py vs_depth, the same arithmetic; there it is a second entry point). → True when the module writes a position"""
    pos, member = m.builtin_var(SC_OUTPUT, BUILTIN_POSITION)
    if pos is None: return False
    f32 = m.find_type(OP_TYPE_FLOAT, 32); vt = m.find_type(OP_TYPE_VECTOR, f32, 4)
    pvec = m.add_type(OP_TYPE_POINTER, SC_OUTPUT, vt)
    half = m.add_const(f32, 0x3f000000)
    i32 = m.find_type(OP_TYPE_INT, 32, 1) or m.add_type(OP_TYPE_INT, 32, 1)
    midx = m.add_const(i32, member) if member is not None else None
    glsl = ensure_glsl(m)
    boolean = m.add_type(OP_TYPE_BOOL)
    spec = m.new_id(); m._insert_decl([3 << 16 | OP_SPEC_CONSTANT_FALSE, boolean, spec])
    at = next(k for k, y in enumerate(m.ins) if y[0] & 0xffff == OP_DECORATE)
    m.ins.insert(at, [4 << 16 | OP_DECORATE, spec, DEC_SPEC_ID, spec_id]); m.decos[spec] = {DEC_SPEC_ID: [spec_id]}
    name = lit_string('dm_gl_depth'); m.ins.insert(next(k for k, y in enumerate(m.ins) if y[0] & 0xffff in (OP_NAME, OP_DECORATE, OP_MEMBER_DECORATE)), [(2 + len(name)) << 16 | OP_NAME, spec, *name])
    a, e = m.function_range(m.entry_function())
    stop = (OP_EMIT_VERTEX, OP_EMIT_STREAM_VERTEX) if m.model == 'gs' else (OP_RETURN, OP_RETURN_VALUE)
    out, n = [], 0
    for k, x in enumerate(m.ins):
        if a < k < e and x[0] & 0xffff in stop:
            p = pos
            if midx is not None: p = m.new_id(); out.append([5 << 16 | OP_ACCESS_CHAIN, pvec, p, pos, midx])
            v, z, w, wh, z2, z3, v2 = (m.new_id() for _ in range(7))
            out += [[4 << 16 | OP_LOAD, vt, v, p], [5 << 16 | OP_COMPOSITE_EXTRACT, f32, z, v, 2], [5 << 16 | OP_COMPOSITE_EXTRACT, f32, w, v, 3],
                    [5 << 16 | OP_FMUL, f32, wh, w, half], [8 << 16 | OP_EXT_INST, f32, z2, glsl, 50, z, half, wh],   # GLSL.std.450 50: Fma
                    [6 << 16 | OP_SELECT, f32, z3, spec, z2, z], [6 << 16 | OP_COMPOSITE_INSERT, vt, v2, z3, v, 2], [3 << 16 | OP_STORE, p, v2]]
            n += 1
        out.append(x)
    m.ins = out
    return n > 0


def value_uses(m):
    """id → [(instruction, operand position)] for the instructions of function bodies whose operands are ids at known positions"""
    u = {}
    for x in m.ins:
        op = x[0] & 0xffff
        if op in (OP_LOAD,): ids = [(3, x[3])]
        elif op == OP_STORE: ids = [(1, x[1]), (2, x[2])]
        elif op in (OP_ACCESS_CHAIN, OP_IN_BOUNDS_ACCESS_CHAIN): ids = [(p, x[p]) for p in range(3, len(x))]
        elif op == OP_COMPOSITE_EXTRACT: ids = [(3, x[3])]
        elif op in (OP_COPY_OBJECT, OP_BITCAST): ids = [(3, x[3])]
        elif op == OP_ENTRY_POINT or op == OP_NAME or op == OP_DECORATE or op == OP_MEMBER_DECORATE: continue
        else: ids = [(p, x[p]) for p in range(1, len(x))]   # conservative: every word may be an id
        for p, v in ids: u.setdefault(v, []).append((x, p))
    return u


def integer_only_inputs(m):
    """Vertex inputs declared float that the shader only uses as integer bits (dmsh_build.py int_inputs, here on the SPIR-V): every value loaded from the input, whole or
    by component, is only bit-cast to an integer type, copied, or stored to a function variable whose loads are such values in turn. → {location: 'uint'}"""
    u = value_uses(m)
    def int_bits(val, seen):
        if val in seen: return True
        seen.add(val)
        users = u.get(val, [])
        if not users: return False
        for x, p in users:
            op = x[0] & 0xffff
            if op == OP_BITCAST and m.int_type(m.scalar_of(x[1])): continue
            if op in (OP_COPY_OBJECT, OP_COMPOSITE_EXTRACT) and p == 3:
                if not int_bits(x[2], seen): return False
                continue
            if op == OP_STORE and p == 2:   # into a local: its loads must be integer uses too
                var = x[1]
                if m.vars.get(var, (0, None))[1] != SC_FUNCTION: return False
                loads = [y[2] for y, q in u.get(var, []) if y[0] & 0xffff == OP_LOAD and q == 3]
                if any(y[0] & 0xffff not in (OP_LOAD, OP_STORE) for y, _ in u.get(var, [])): return False
                if not all(int_bits(l, seen) for l in loads): return False
                continue
            return False
        return True
    out = {}
    for loc, (var, t) in m.io(SC_INPUT).items():
        if m.int_type(m.scalar_of(t)): continue
        vals, ok = [], True
        for x, p in u.get(var, []):
            op = x[0] & 0xffff
            if op == OP_LOAD and p == 3: vals.append(x[2])
            elif op in (OP_ACCESS_CHAIN, OP_IN_BOUNDS_ACCESS_CHAIN) and p == 3:
                for y, q in u.get(x[2], []):
                    if y[0] & 0xffff == OP_LOAD and q == 3: vals.append(y[2])
                    else: ok = False
            else: ok = False
        if ok and vals and all(int_bits(v, set()) for v in vals): out[str(loc)] = 'uint'
    return out


def int_outputs(m):
    """Colour outputs (fragment Output locations) some store writes from integer bits (a bit cast of an integer value, whole or through an access chain)"""
    u = value_uses(m); defs = {}
    for x in m.ins:
        d = defined_id(x)
        if d is not None: defs[d] = x
    found = set()
    for loc, (var, _) in m.io(SC_OUTPUT).items():
        ptrs = [var] + [x[2] for x, p in u.get(var, []) if x[0] & 0xffff in (OP_ACCESS_CHAIN, OP_IN_BOUNDS_ACCESS_CHAIN) and p == 3]
        for ptr in ptrs:
            for x, p in u.get(ptr, []):
                if x[0] & 0xffff == OP_STORE and p == 1:
                    d = defs.get(x[2])
                    if d and d[0] & 0xffff == OP_BITCAST: found.add(loc)   # the translator bit-casts only between integers and floats
    return found


def functions_named(m):
    return {m.names.get(x[2], ''): x[2] for x in m.ins if x[0] & 0xffff == OP_FUNCTION}


def ensure_glsl(m):
    """The GLSL.std.450 import's id, added before OpMemoryModel when the module has none"""
    for x in m.ins:
        if x[0] & 0xffff == OP_EXT_INST_IMPORT and string_at(x, 2)[0] == 'GLSL.std.450': return x[1]
    i = m.new_id(); s = lit_string('GLSL.std.450')
    at = next(k for k, x in enumerate(m.ins) if x[0] & 0xffff == 14)   # OpMemoryModel
    m.ins.insert(at, [(2 + len(s)) << 16 | OP_EXT_INST_IMPORT, i, *s])
    return i


SUBGROUP_OPS = set(range(333, 367)) | {4421, 4422, 4428, 4429, 4430, 4432}   # OpGroupNonUniform*, the KHR ballot / vote instructions
SUBGROUP_BUILTINS = {36, 37, 40, 41, 4416, 4417, 4418, 4419, 4420}   # SubgroupSize, NumSubgroups, SubgroupId, SubgroupLocalInvocationId, the lane masks
CAP_SUBGROUP = {61, 62, 63, 64, 65, 66, 67, 68, 4423, 4431}
CAP_FLOAT64, CAP_INTERLOCK = 10, {5363, 5372, 5378}
OP_TYPE_FLOAT64_WIDTH = 64
INTERLOCK_OPS, INTERLOCK_MODES = {5364, 5365}, {5366, 5367, 5368, 5369, 5370, 5371}   # Begin / EndInvocationInterlockEXT; the interlock execution modes


def subgroup_used(m):
    return any(x[0] & 0xffff in SUBGROUP_OPS for x in m.ins) or any(d.get(DEC_BUILTIN, [None])[0] in SUBGROUP_BUILTINS for d in m.decos.values()) or \
        any(x[0] & 0xffff == OP_MEMBER_DECORATE and x[3] == DEC_BUILTIN and x[4] in SUBGROUP_BUILTINS for x in m.ins)


def strip_unused_caps(m):
    """Capabilities the translator declares in every module whatever it uses (its host answers say the device has them), dropped where nothing needs them, so a module asks the device
    only for what it uses: Float64 without a 64-bit float type (the phone has no shaderFloat64; a shader that used doubles was already lowered, Program.cs softfloat64), fragment shader
    interlock without an interlock instruction (with its extension and modes), the subgroup capabilities without a subgroup instruction or builtin. → names of those dropped"""
    drop = set()
    if not any(x[0] & 0xffff == OP_TYPE_FLOAT and x[2] == 64 for x in m.ins): drop.add(CAP_FLOAT64)
    if not any(x[0] & 0xffff in INTERLOCK_OPS for x in m.ins): drop |= CAP_INTERLOCK
    if not subgroup_used(m): drop |= CAP_SUBGROUP
    drop &= set(m.caps)
    keep = []
    for x in m.ins:
        op = x[0] & 0xffff
        if op == OP_CAPABILITY and x[1] in drop: continue
        if op == OP_EXTENSION and drop & CAP_INTERLOCK and string_at(x, 1)[0] == 'SPV_EXT_fragment_shader_interlock': continue
        if op == OP_EXECUTION_MODE and drop & CAP_INTERLOCK and x[2] in INTERLOCK_MODES: continue
        keep.append(x)
    m.ins = keep; m.index()
    return sorted(CAPS.get(c, str(c)) for c in drop)


GLSL_PRECISE = {37: 79, 40: 80, 43: 81}   # GLSL.std.450 FMin / FMax / FClamp → NMin / NMax / NClamp
GLSL_INVERSE_SQRT = 32                    # GLSL.std.450 InverseSqrt; 80 above is NMax


def safe_inversesqrt(m):
    """A scalar InverseSqrt of 0 gives Inf on Vulkan and the next 0*Inf is NaN (Maxwell's RSQ gives a finite value). Put NMax(x, smallest normal) before each
    scalar float InverseSqrt so a degenerate normal (dot 0) becomes a large finite inverse instead. → instructions rewritten."""
    sets = {x[1] for x in m.ins if x[0] & 0xffff == OP_EXT_INST_IMPORT and string_at(x, 2)[0] == 'GLSL.std.450'}
    if not sets: return 0
    glsl = next(iter(sets))
    ft = m.find_type(OP_TYPE_FLOAT, 32)
    if not ft: return 0
    sites = [x for x in m.ins if len(x) == 6 and x[0] & 0xffff == OP_EXT_INST and x[1] == ft and x[3] == glsl and x[4] == GLSL_INVERSE_SQRT
             and m.int_type(ft) is None and m.op(ft) == OP_TYPE_FLOAT]
    if not sites: return 0
    tiny = m.add_const(ft, 0x00800000)
    out, n = [], 0
    for x in m.ins:
        if x in sites:
            r = m.new_id()
            out.append([7 << 16 | OP_EXT_INST, ft, r, glsl, 80, x[5], tiny])
            out.append([x[0], x[1], x[2], x[3], x[4], r])
            n += 1
        else:
            out.append(x)
    m.ins = out
    m.index()
    return n


def precise_minmax(m):
    """min, max and clamp with Maxwell's NaN results: FMNMX returns the other operand of a NaN and saturation gives 0, which GLSL.std.450's NMin / NMax / NClamp
    define and FMin / FMax / FClamp leave to the device (dmsh_build.py precise, the same rule for Metal's fast:: functions). → instructions rewritten"""
    glsl = {x[1] for x in m.ins if x[0] & 0xffff == OP_EXT_INST_IMPORT and string_at(x, 2)[0] == 'GLSL.std.450'}
    n = 0
    for x in m.ins:
        if x[0] & 0xffff == OP_EXT_INST and x[3] in glsl and x[4] in GLSL_PRECISE and m.op(x[1]) != OP_TYPE_INT and m.op(m.scalar_of(x[1])) == OP_TYPE_FLOAT:
            x[4] = GLSL_PRECISE[x[4]]; n += 1
    return n


def const_int(m, ident):
    c = m.consts.get(ident)
    return c[1][0] if c and m.int_type(c[0]) else None


def block_rows(m, vid):
    """The 16-byte rows of a uniform block declared as vec4[n] (the translator's constant buffers) that the shader reads: (sorted byte offsets of rows read at
    constant indices, whether any index is computed), from the access chains on the variable"""
    rows, dyn = set(), False
    for x in m.ins:
        if x[0] & 0xffff in (OP_ACCESS_CHAIN, OP_IN_BOUNDS_ACCESS_CHAIN) and x[3] == vid:
            if len(x) < 6: dyn = True; continue
            r = const_int(m, x[5])
            if r is None: dyn = True
            else: rows.add(r * 16 + (4 * const_int(m, x[6]) if len(x) > 6 and const_int(m, x[6]) is not None else 0))
        elif x[0] & 0xffff == OP_LOAD and x[3] == vid: dyn = True   # the whole block
    return sorted(rows), dyn


CAP_READ_WITHOUT_FORMAT, CAP_WRITE_WITHOUT_FORMAT = 55, 56


def formatless_storage_caps(m):
    """The capabilities a read or write of a storage image declared with format Unknown needs, which the translator leaves out (its images take the format of the answer
    table, and without an answer it declares none). → names of those added (the device features shaderStorageImageRead / WriteWithoutFormat)"""
    imgs = {i for i, x in m.types.items() if x[0] & 0xffff == OP_TYPE_IMAGE and x[7] == 2 and x[8] == 0}   # sampled 2 = storage, format 0 = Unknown
    if not imgs: return []
    typed = {}
    for x in m.ins:
        if x[0] & 0xffff == OP_LOAD and x[1] in imgs: typed[x[2]] = True
    need = set()
    for x in m.ins:
        op = x[0] & 0xffff
        if op == OP_IMAGE_READ and x[3] in typed: need.add(CAP_READ_WITHOUT_FORMAT)
        elif op == OP_IMAGE_WRITE and x[1] in typed: need.add(CAP_WRITE_WITHOUT_FORMAT)
    need -= set(m.caps)
    if not need: return []
    at = max(k for k, y in enumerate(m.ins) if y[0] & 0xffff == OP_CAPABILITY) + 1
    for c in sorted(need): m.ins.insert(at, [2 << 16 | OP_CAPABILITY, c])
    m.index()
    return sorted(CAPS[c] for c in need)


def maybe_ids(x):
    """The words of a function-body instruction that may be ids (the literal operands of the instructions whose literals could pass for an id left out; others whole)"""
    op = x[0] & 0xffff
    if op == OP_EXT_INST: return [x[1], x[3]] + x[5:]
    if op == OP_COMPOSITE_EXTRACT: return x[1:4]
    if op in (OP_COMPOSITE_INSERT, 79): return x[1:5]   # 79: OpVectorShuffle
    if op == 251: return [x[1]] + x[2:3] + x[4::2]   # OpSwitch: selector, default, the targets after each literal
    mask_at = {87: 5, 88: 5, 91: 5, 92: 5, 95: 5, 98: 5, 89: 6, 90: 6, 93: 6, 94: 6, 96: 6, 97: 6, 99: 4}.get(op)   # image sample / fetch / gather / read / write: the image operands mask
    if mask_at is not None and len(x) > mask_at: return x[1:mask_at] + x[mask_at + 1:]
    return x[1:]


SC_PRIVATE = 6
BUILTIN_VIEWPORT_MASK_NV = 5253
CAP_VIEWPORT_MASK_NV, CAP_VIEWPORT_INDEX_LAYER = 5255, 5254


def private_viewport_mask(m):
    """A geometry shader whose passthrough Ryujinx emulates (Program.cs gs_passthrough false: the device has no SPV_NV_geometry_shader_passthrough) keeps NVN's viewport mask
    output (0x3a0) for one use: it emits the primitive only when the mask is not 0 (EmitterContext.PrepareForReturn; a cull, as the hardware sends a primitive with an empty mask
    to no viewport). Without SPV_NV_viewport_array2 (Adreno) the ViewportMaskNV output becomes a Private variable of the same type: the cull stays, the mask leaves the
    shader. What is lost is the routing of a primitive to the viewports the mask names (a single-viewport draw sees no difference). → True when rewritten"""
    var = next((v for v, d in m.decos.items() if d.get(DEC_BUILTIN) == [BUILTIN_VIEWPORT_MASK_NV] and m.vars.get(v, (0, None))[1] == SC_OUTPUT), None)
    if var is None: return False
    ptr, _ = m.vars[var]; t = m.pointee(ptr)[1]
    pptr = m.add_type(OP_TYPE_POINTER, SC_PRIVATE, t)
    chains, in_fn = [], False   # access chains on the variable; any other use in a function body but a load or store is not the shape this rewrite knows
    for x in m.ins:
        op = x[0] & 0xffff
        in_fn = (in_fn or op == OP_FUNCTION) and op != OP_FUNCTION_END
        if op in (OP_ACCESS_CHAIN, OP_IN_BOUNDS_ACCESS_CHAIN) and x[3] == var:
            if m.pointee(x[1])[0] != SC_OUTPUT: raise ValueError('viewport mask access chain not in Output')
            chains.append(x)
        elif in_fn and var in maybe_ids(x) and op not in (OP_LOAD, OP_STORE): raise ValueError(f'viewport mask used by opcode {op}')
    twins = {}   # Output pointer type of a chain → its Private twin (added after the scan: add_type inserts into m.ins)
    for x in chains:
        if x[1] not in twins: twins[x[1]] = m.add_type(OP_TYPE_POINTER, SC_PRIVATE, m.pointee(x[1])[1])
        x[1] = twins[x[1]]
    keep = []
    for x in m.ins:
        op = x[0] & 0xffff
        if op == OP_DECORATE and x[1] == var: continue
        if op == OP_VARIABLE and x[2] == var: continue   # declared again below, after its new pointer type
        if op == OP_ENTRY_POINT and m.header[1] < 0x10400:   # before SPIR-V 1.4 the interface lists only Input / Output variables (the translator writes 1.3)
            _, k = string_at(x, 3)
            x = x[:k] + [v for v in x[k:] if v != var]; x[0] = len(x) << 16 | OP_ENTRY_POINT
        keep.append(x)
    m.ins = keep; m._insert_decl([4 << 16 | OP_VARIABLE, pptr, var, SC_PRIVATE]); m.index()
    if not any(d.get(DEC_BUILTIN) == [BUILTIN_VIEWPORT_MASK_NV] for d in m.decos.values()) and \
            not any(x[0] & 0xffff == OP_MEMBER_DECORATE and x[3] == DEC_BUILTIN and x[4] == BUILTIN_VIEWPORT_MASK_NV for x in m.ins):
        layer = CAP_VIEWPORT_INDEX_LAYER in m.caps
        m.ins = [x for x in m.ins if not (x[0] & 0xffff == OP_CAPABILITY and x[1] == CAP_VIEWPORT_MASK_NV) and
                 not (x[0] & 0xffff == OP_EXTENSION and not layer and string_at(x, 1)[0] == 'SPV_NV_viewport_array2')]
        m.index()
    return True


OP_CONSTANT_TRUE, OP_CONSTANT_FALSE, OP_SPEC_CONSTANT, OP_CONSTANT_NULL = 41, 42, 50, 46
OP_IEQUAL, OP_FORD_EQUAL, OP_FUNORD_NOT_EQUAL, OP_FORD_LESS, OP_FORD_GREATER, OP_FORD_LESS_EQUAL, OP_FORD_GREATER_EQUAL = 170, 180, 183, 184, 186, 188, 190
OP_SELECTION_MERGE, OP_BRANCH_CONDITIONAL, OP_KILL = 247, 250, 252
DEC_INDEX = 32


def _float_vec(m, t):
    """(component count, float32 type) of a float scalar or vector type, else None"""
    s = m.scalar_of(t)
    if m.op(s) != OP_TYPE_FLOAT or m.types[s][2] != 32: return None
    return (m.types[t][3] if m.op(t) == OP_TYPE_VECTOR else 1), s


def const_written_outputs(m):
    """Colour outputs (locations) every store to which, whole or by component, writes a constant: a clear drawn into an integer target writes 0 that way
    (dmsh_build.py fs_uint's second rule). → the locations, empty unless every output written is such"""
    consts = {x[2] for x in m.ins if x[0] & 0xffff in (OP_CONSTANT, OP_CONSTANT_COMPOSITE, OP_CONSTANT_NULL)}
    outs = m.io(SC_OUTPUT); ptrs = {}
    for loc, (var, _) in outs.items(): ptrs[var] = loc
    for x in m.ins:
        if x[0] & 0xffff in (OP_ACCESS_CHAIN, OP_IN_BOUNDS_ACCESS_CHAIN) and x[3] in ptrs: ptrs[x[2]] = ptrs[x[3]]
    stored = {}
    for x in m.ins:
        if x[0] & 0xffff == OP_STORE and x[1] in ptrs: stored.setdefault(ptrs[x[1]], []).append(x[2] in consts)
    return set(stored) if stored and all(all(v) for v in stored.values()) else set()


def retype_outputs(m, locs):
    """The fragment outputs at locs, declared float, retyped to the unsigned integer vector of the same width: every store bit-casts its value, every load bit-casts back
    (dmsh_build.py fs_uint: the same bits, nothing converted). An integer attachment takes only an integer output (Vulkan: the numeric class must match). → locations retyped"""
    outs = m.io(SC_OUTPUT); u32 = m.add_type(OP_TYPE_INT, 32, 0)
    want = {}
    for loc in sorted(locs):
        if loc not in outs: continue
        var, t = outs[loc]; fv = _float_vec(m, t)
        if fv: want[var] = (loc, t, fv[0])
    if not want: return []
    def utype(n): return u32 if n == 1 else m.add_type(OP_TYPE_VECTOR, u32, n)
    newptr = {var: m.add_type(OP_TYPE_POINTER, SC_OUTPUT, utype(n)) for var, (_, _, n) in want.items()}
    ptr_of = {var: (t, utype(n)) for var, (_, t, n) in want.items()}   # pointer id → (float value type, uint value type)
    chains = []
    for x in m.ins:
        if x[0] & 0xffff in (OP_ACCESS_CHAIN, OP_IN_BOUNDS_ACCESS_CHAIN) and x[3] in ptr_of:
            et = m.pointee(x[1])[1]; fv = _float_vec(m, et)
            if not fv: raise ValueError('colour output access chain to a non-float')
            chains.append((x, et, fv[0]))
    for x, et, n in chains:
        ptr_of[x[2]] = (et, utype(n)); x[1] = m.add_type(OP_TYPE_POINTER, SC_OUTPUT, utype(n))
    out, in_fn = [], False
    for x in m.ins:
        op = x[0] & 0xffff
        in_fn = (in_fn or op == OP_FUNCTION) and op != OP_FUNCTION_END
        if op == OP_VARIABLE and x[2] in want: continue   # declared again below, after its new pointer type
        if op == OP_STORE and x[1] in ptr_of:
            v = m.new_id(); out.append([4 << 16 | OP_BITCAST, ptr_of[x[1]][1], v, x[2]]); out.append([3 << 16 | OP_STORE, x[1], v, *x[3:]]); continue
        if op == OP_LOAD and x[3] in ptr_of:
            v = m.new_id(); out.append([x[0], ptr_of[x[3]][1], v, *x[3:]]); out.append([4 << 16 | OP_BITCAST, x[1], x[2], v]); continue
        if op in (OP_STORE, OP_LOAD) or op in (OP_ACCESS_CHAIN, OP_IN_BOUNDS_ACCESS_CHAIN): out.append(x); continue
        if in_fn and any(v in ptr_of for v in maybe_ids(x)):
            raise ValueError(f'colour output used by opcode {op}')
        out.append(x)
    m.ins = out
    for var in want: m._insert_decl([4 << 16 | OP_VARIABLE, newptr[var], var, SC_OUTPUT])
    m.index()
    return sorted(loc for loc, _, _ in want.values())


DEC_PER_PRIMITIVE, CAP_MESH_SHADING = 5271, 5283   # PerPrimitiveEXT, MeshShadingEXT (SPV_EXT_mesh_shader)


def per_primitive_inputs(m, locs):
    """The inputs of a pixel shader that a mesh program writes per primitive (shader_split.py mesh_facts: the flat inputs of the mesh's pixel shader): Vulkan matches a
    PerPrimitiveEXT mesh output only with an input decorated the same, so each such input gets PerPrimitiveEXT, and the module the capability and extension. Done only for a
    shader drawn with mesh programs alone (vk_android_build.py MESH_PRIM): it is not valid in a vertex pipeline any more. → the locations decorated"""
    ins = m.io(SC_INPUT)
    done = sorted(l for l in locs if l in ins)
    if not done: return []
    at = next(k for k, y in enumerate(m.ins) if y[0] & 0xffff == OP_DECORATE)
    for l in done: m.ins.insert(at, [3 << 16 | OP_DECORATE, ins[l][0], DEC_PER_PRIMITIVE])
    if CAP_MESH_SHADING not in m.caps:
        k = max(k for k, y in enumerate(m.ins) if y[0] & 0xffff == OP_CAPABILITY)
        m.ins.insert(k + 1, [2 << 16 | OP_CAPABILITY, CAP_MESH_SHADING])
    if 'SPV_EXT_mesh_shader' not in m.exts:
        k = max(k for k, y in enumerate(m.ins) if y[0] & 0xffff in (OP_CAPABILITY, OP_EXTENSION))
        e = lit_string('SPV_EXT_mesh_shader'); m.ins.insert(k + 1, [(1 + len(e)) << 16 | OP_EXTENSION, *e])
    if m.header[1] < 0x10400:   # the extension needs SPIR-V 1.4, whose entry point lists every global variable it uses, not only Input / Output: all of them are listed
        m.header[1] = 0x10400
        have = set(m.interface())
        glob = [x[2] for x in m.ins if x[0] & 0xffff == OP_VARIABLE and x[3] != SC_FUNCTION and x[2] not in have]
        k = m.ins.index(m.entry)
        m.ins[k] = m.entry + glob; m.ins[k][0] = len(m.ins[k]) << 16 | OP_ENTRY_POINT
        m.index(); buffer_block_to_storage(m)
    m.index()
    return done


OP_PTR_ACCESS_CHAIN, DEC_BLOCK_ = 67, 2


def buffer_block_to_storage(m):
    """SPIR-V 1.4 has no BufferBlock: a Uniform-class block decorated BufferBlock (this translator's storage buffers) becomes a StorageBuffer-class Block, and every pointer
    into it (its variables, the access chains from them) gets a StorageBuffer pointer type of the same pointee. → the number of blocks rewritten"""
    blocks = {x[1] for x in m.ins if x[0] & 0xffff == OP_DECORATE and x[2] == DEC_BUFFER_BLOCK}
    if not blocks: return 0
    def sb_ptr(uptr):   # the StorageBuffer pointer of a Uniform pointer type's pointee, declared right after it (a global variable may use it)
        t = m.types[uptr][3]
        i = m.find_type(OP_TYPE_POINTER, SC_STORAGE_BUFFER, t)
        if i is not None: return i
        i = m.new_id(); x = [4 << 16 | OP_TYPE_POINTER, i, SC_STORAGE_BUFFER, t]
        m.ins.insert(m.ins.index(m.types[uptr]) + 1, x); m.types[i] = x
        return i
    def elem(t):   # an array of blocks (a descriptor array): its element
        while m.op(t) in (OP_TYPE_ARRAY, OP_TYPE_RUNTIME_ARRAY): t = m.types[t][2]
        return t
    ptrs = {i: sb_ptr(i) for i, x in list(m.types.items()) if x[0] & 0xffff == OP_TYPE_POINTER and x[2] == SC_UNIFORM and elem(x[3]) in blocks}
    sb = set()
    for x in list(m.ins):   # a copy: sb_ptr may insert a pointer type
        op = x[0] & 0xffff
        if op == OP_DECORATE and x[1] in blocks and x[2] == DEC_BUFFER_BLOCK: x[2] = DEC_BLOCK_
        elif op == OP_VARIABLE and x[1] in ptrs and x[3] == SC_UNIFORM: x[1] = ptrs[x[1]]; x[3] = SC_STORAGE_BUFFER; sb.add(x[2])
        elif op in (OP_ACCESS_CHAIN, OP_IN_BOUNDS_ACCESS_CHAIN, OP_PTR_ACCESS_CHAIN, OP_COPY_OBJECT) and x[3] in sb:
            x[1] = sb_ptr(x[1]); sb.add(x[2])
    m.index()
    return len(blocks)


def dual_source(m):
    """Dual-source blending (dmsh_build.py fs_dual): NVN's SRC1 factors read output 1 as target 0's second source; Vulkan reads it only from Location 0 Index 1. For a shader
    writing exactly colours 0 and 1: output 1 moved to Location 0, Index 1. → True when rewritten"""
    outs = m.io(SC_OUTPUT)
    if sorted(outs) != [0, 1]: return False
    var = outs[1][0]
    for k, x in enumerate(m.ins):
        if x[0] & 0xffff == OP_DECORATE and x[1] == var and x[2] == DEC_LOCATION:
            x[3] = 0; m.ins.insert(k + 1, [4 << 16 | OP_DECORATE, var, DEC_INDEX, 1]); break
    m.index()
    return True


ALPHA_CMP = {2: OP_FORD_LESS, 3: OP_FORD_EQUAL, 4: OP_FORD_LESS_EQUAL, 5: OP_FORD_GREATER, 6: OP_FUNORD_NOT_EQUAL, 7: OP_FORD_GREATER_EQUAL}   # NVN_ALPHA_FUNC_* → comparison of alpha with the reference


def alpha_test(m, spec_id):
    """NVN's alpha test (ColorStateSetAlphaTest / SetAlphaRef; dmsh_alpha.py on Metal): colour 0's alpha compared with a reference before blending, the fragment dropped when the
    comparison fails. The function is a uint specialization constant spec_id (NVN_ALPHA_FUNC_*: 1 never, 2 less … 7 gequal, 8 always; default 0 = no test, which the driver
    folds away), part of the pipeline as the colour state is; the reference is per draw, the float bits of the support buffer's word 0 (Ryujinx's unused alpha_test field), so a
    reference that changes every draw (a dissolve) keeps the pipeline. The test runs before every return of the entry function. → True when added (a float vec4 colour 0 and
    the support buffer present)"""
    outs = m.io(SC_OUTPUT)
    if 0 not in outs: return False
    c0, t = outs[0]; fv = _float_vec(m, t)
    if not fv or fv[0] != 4: return False
    f32 = fv[1]
    sb = next((v for v, (p, sc) in m.vars.items() if sc == SC_UNIFORM and m.names.get(v) == 'support_buffer'), None)
    if sb is None: return False
    st = m.pointee(m.vars[sb][0])[1]
    if m.op(st) != OP_TYPE_STRUCT or m.int_type(m.types[st][2]) != (32, 0): return False
    u32 = m.types[st][2]; i32 = m.find_type(OP_TYPE_INT, 32, 1) or m.add_type(OP_TYPE_INT, 32, 1)
    boolean = m.add_type(OP_TYPE_BOOL); pu = m.add_type(OP_TYPE_POINTER, SC_UNIFORM, u32)
    zero = m.add_const(i32, 0)
    fconst = {n: m.add_const(u32, n) for n in [1] + list(ALPHA_CMP)}
    spec = m.new_id(); m._insert_decl([4 << 16 | OP_SPEC_CONSTANT, u32, spec, 0])
    t_ = next((x[2] for x in m.ins if x[0] & 0xffff == OP_CONSTANT_TRUE and x[1] == boolean), None)
    if t_ is None: t_ = m.new_id(); m._insert_decl([3 << 16 | OP_CONSTANT_TRUE, boolean, t_])
    f_ = next((x[2] for x in m.ins if x[0] & 0xffff == OP_CONSTANT_FALSE and x[1] == boolean), None)
    if f_ is None: f_ = m.new_id(); m._insert_decl([3 << 16 | OP_CONSTANT_FALSE, boolean, f_])
    at = next(k for k, y in enumerate(m.ins) if y[0] & 0xffff == OP_DECORATE)
    m.ins.insert(at, [4 << 16 | OP_DECORATE, spec, DEC_SPEC_ID, spec_id])
    name = lit_string('dm_alpha_func'); m.ins.insert(next(k for k, y in enumerate(m.ins) if y[0] & 0xffff in (OP_NAME, OP_DECORATE)), [(2 + len(name)) << 16 | OP_NAME, spec, *name])
    vt = t; a, e = m.function_range(m.entry_function()); out, n = [], 0
    for k, x in enumerate(m.ins):
        if a < k < e and x[0] & 0xffff == OP_RETURN:
            col, al, pw, rw, ref = (m.new_id() for _ in range(5))
            out += [[4 << 16 | OP_LOAD, vt, col, c0], [5 << 16 | OP_COMPOSITE_EXTRACT, f32, al, col, 3],
                    [5 << 16 | OP_ACCESS_CHAIN, pu, pw, sb, zero], [4 << 16 | OP_LOAD, u32, rw, pw], [4 << 16 | OP_BITCAST, f32, ref, rw]]
            res = t_   # an unknown function (0, 8 always) passes
            for fn in [1] + list(ALPHA_CMP):
                is_fn, cmp_, r2 = m.new_id(), m.new_id(), m.new_id()
                out.append([5 << 16 | OP_IEQUAL, boolean, is_fn, spec, fconst[fn]])
                if fn == 1: cmp_ = f_
                else: out.append([5 << 16 | ALPHA_CMP[fn], boolean, cmp_, al, ref])
                out.append([6 << 16 | OP_SELECT, boolean, r2, is_fn, cmp_, res]); res = r2
            ok, kill = m.new_id(), m.new_id()
            out += [[3 << 16 | OP_SELECTION_MERGE, ok, 0], [4 << 16 | OP_BRANCH_CONDITIONAL, res, ok, kill],
                    [2 << 16 | OP_LABEL, kill], [1 << 16 | OP_KILL], [2 << 16 | OP_LABEL, ok]]
            n += 1
        out.append(x)
    m.ins = out; m.index()
    return n > 0


POOL_VAR_SUFFIX = '_cb0_40000000'   # the name ending vk_android_build.py classify reads as the texture / sampler pool (POOL_SUFFIX)
POOL_TEX_LEN, POOL_SAMP_LEN = 1 << 20, 1 << 12   # the pools' ID ranges (dmsh_abi_vk.h DMSH_VK_POOL_TEX_COUNT / DMSH_VK_POOL_SAMP_COUNT)
UBO_WORDS = 4096   # a uniform buffer as the translator declares it: 4096 16-byte rows (64 KiB)


def _literal_word(op, k):
    """Whether word k of a function-body instruction of opcode op is a literal, not an id (vka_spvpatch.c pf_lit's table): an extended instruction's number, memory
    and image operand masks, composite indices, shuffle components, merge and branch-weight literals, switch case values"""
    if op == OP_EXT_INST: return k == 4
    if op == OP_LOAD: return k >= 4
    if op == OP_STORE: return k >= 3
    if op == 79: return k >= 5                      # OpVectorShuffle
    if op == OP_COMPOSITE_EXTRACT: return k >= 4
    if op == OP_COMPOSITE_INSERT: return k >= 5
    if op == 247: return k == 2                     # OpSelectionMerge
    if op == 246: return k >= 3                     # OpLoopMerge
    if op == 250: return k >= 4                     # OpBranchConditional
    if op == 251: return k >= 3 and not (k - 3) & 1   # OpSwitch: its literals
    if op in (87, 88, 91, 92, 95, 98): return k == 5   # image operands' mask (the operands after it are ids)
    if op in (89, 90, 93, 94, 96, 97): return k == 6
    return False


def _id_words(x):
    """The words of a function-body instruction that are ids (literals left out)"""
    op = x[0] & 0xffff
    return [v for k, v in enumerate(x) if k and not _literal_word(op, k)]


def ubo_handle_tables(m, specs):
    """A texture array the shader indexes with a handle's position in the game's own uniform buffer (Ryujinx's BindlessToArray over a uniform slot: element k is the handle at
    byte off + 8 k of c[3 + slot]). The translator sizes it to every handle a 64 KiB buffer holds, 8,192 (Program.cs QueryTextureArrayLengthFromBuffer), which the replay
    cannot bind as descriptors (one per element, every draw). So the shader reads the table itself, as the Metal build's pool_arrays has it: each access chain into the array
    and its load become a load of that handle word from the uniform buffer (its <prefix>_c<n> block, added when the shader has none), its texture ID (low 20 bits) indexing
    the texture pool (set 1 binding 0) and its sampler ID (high 12 bits; or the sampler word ORed in, or a constant ID) the sampler pool (binding 1), joined by OpSampledImage
    before each use (a sampled image must be made in the block that uses it). The new variables are named so that classify reads them as CBUF, TEX_POOL and SAMP_POOL, and
    the replay binds them as it binds those (its texture pool reads reported as any pool read's: vka_spvpatch.c vka_spv_pool_fb). Like every pool read, the IDs index the
    pool's table as the game wrote them, without the bound pool's base (vka_bind.c vka_drv_fill).
    A single texture (not an array) is read the same way from its handle word at byte off: vk_android_build.py pool_textures moves enough of them for a stage with more set-0
    bindings than its range (VK STAGE_BINDINGS) to fit.
    specs: {array variable: {'prefix': stage prefix, 'slot': uniform slot, 'off': byte offset of element 0, 'samp': None (the sampler ID is the same word's high 12 bits),
    ('id', sampler ID) or (slot, byte offset) of one sampler word ORed into every element's handle}}. An array used other than through one-index access chains that are
    loaded and the loads used by image instructions is left as it is. → the number of arrays rewritten"""
    if not specs: return 0
    OP_IADD_, OP_SHR, OP_SHL, OP_OR, OP_AND, OP_PHI, OP_CALL_ = 128, 194, 196, 197, 199, 245, 57
    DEC_ARRAY_STRIDE, DEC_OFFSET, DEC_NONUNIFORM = 6, 35, 5300
    users = collections.defaultdict(list)   # id → indices of the instructions in function bodies that take it as an operand
    body = False
    for k, x in enumerate(m.ins):
        body = body or x[0] & 0xffff == OP_FUNCTION
        if body:
            for v in _id_words(x): users[v].append(k)
    plans = {}
    def plain_loads(p, skip):   # the loads of pointer p whose values only image instructions use, or None when p (or a load of it) is used otherwise
        out = []
        for j in users.get(p, ()):
            if j == skip: continue   # (an access chain itself: its result is among its words)
            ld = m.ins[j]
            if ld[0] & 0xffff != OP_LOAD or ld[3] != p: return None
            cons = [c_ for c_ in users.get(ld[2], []) if c_ != j]
            if any(m.ins[c_][0] & 0xffff in (OP_PHI, OP_STORE, OP_CALL_, OP_SELECT, OP_COPY_OBJECT, OP_COMPOSITE_CONSTRUCT) for c_ in cons): return None
            out.append(j)
        return out
    for var, sp in specs.items():
        if var not in m.vars: continue
        ptr, sc = m.vars[var]; arr = m.pointee(ptr)[1]
        single = m.op(arr) in (OP_TYPE_SAMPLED_IMAGE, OP_TYPE_IMAGE)   # one texture, its handle at byte off (pool_textures)
        if sc != SC_UNIFORM_CONSTANT or not (single or m.op(arr) == OP_TYPE_ARRAY): continue
        elem = arr if single else m.types[arr][2]
        img = m.types[elem][2] if m.op(elem) == OP_TYPE_SAMPLED_IMAGE else elem if m.op(elem) == OP_TYPE_IMAGE else None
        if img is None or m.types[img][3] == DIM_BUFFER or m.types[img][7] != 1: continue
        ok = True
        if single: ok = plain_loads(var, None) is not None
        else:
            for k in users.get(var, ()):
                ac = m.ins[k]
                if ac[0] & 0xffff not in (OP_ACCESS_CHAIN, OP_IN_BOUNDS_ACCESS_CHAIN) or len(ac) != 5 or ac[3] != var or plain_loads(ac[2], k) is None: ok = False; break
        if ok: plans[var] = (sp, elem, img, single)
    if not plans: return 0
    # declarations first: they move the function bodies
    u32 = m.add_type(OP_TYPE_INT, 32, 0)
    c = lambda v: m.add_const(u32, v)
    cbufs, pools, decl_names, decl_decos, new_vars, strided = {}, {}, [], [], [], set()
    def named(name, sc_):
        return next((v for v, (p, s) in m.vars.items() if s == sc_ and m.names.get(v) == name), None)
    def cbuf(prefix, slot):   # (variable, scalar type, pointer to the scalar) of uniform slot `slot`'s block
        if (prefix, slot) in cbufs: return cbufs[prefix, slot]
        v = named(f'{prefix}_c{slot + 3}', SC_UNIFORM)
        if v is not None:   # the translator's own block: one member, 4096 rows of 4 32-bit components
            st = m.pointee(m.vars[v][0])[1]
            row = m.types[st][2] if m.op(st) == OP_TYPE_STRUCT and len(m.types[st]) == 3 else None
            vec = m.types[row][2] if row is not None and m.op(row) == OP_TYPE_ARRAY else None
            if vec is None or m.op(vec) != OP_TYPE_VECTOR or m.types[vec][3] != 4 or m.consts.get(m.types[row][3], (0, [0]))[1][0] != UBO_WORDS: v = None
            else: sca = m.types[vec][2]
        if v is None:
            sca = u32; vec = m.add_type(OP_TYPE_VECTOR, u32, 4); row = m.add_type(OP_TYPE_ARRAY, vec, c(UBO_WORDS))
            st = m.new_id(); x = [3 << 16 | OP_TYPE_STRUCT, st, row]; m._insert_decl(x); m.types[st] = x
            if DEC_ARRAY_STRIDE not in m.decos.get(row, {}) and row not in strided: decl_decos.append([4 << 16 | OP_DECORATE, row, DEC_ARRAY_STRIDE, 16]); strided.add(row)
            decl_decos.extend([[3 << 16 | OP_DECORATE, st, DEC_BLOCK], [5 << 16 | OP_MEMBER_DECORATE, st, 0, DEC_OFFSET, 0]])
            v = m.new_id(); m._insert_decl([4 << 16 | OP_VARIABLE, m.add_type(OP_TYPE_POINTER, SC_UNIFORM, st), v, SC_UNIFORM])
            decl_names.append([2 + len(lit_string(f'{prefix}_c{slot + 3}')) << 16 | OP_NAME, v, *lit_string(f'{prefix}_c{slot + 3}')])
            decl_decos.extend([[4 << 16 | OP_DECORATE, v, DEC_SET, 0], [4 << 16 | OP_DECORATE, v, DEC_BINDING, 0x7000 + len(new_vars)]]); new_vars.append(v)
        cbufs[prefix, slot] = (v, sca, m.add_type(OP_TYPE_POINTER, SC_UNIFORM, sca))
        return cbufs[prefix, slot]
    def pool(prefix, ty, n, tag):   # (variable, pointer to an element) of the texture or sampler pool read as an array of `ty`
        if (ty, n) in pools: return pools[ty, n]
        at = m.add_type(OP_TYPE_ARRAY, ty, c(n)); pt = m.add_type(OP_TYPE_POINTER, SC_UNIFORM_CONSTANT, at)
        v = next((v for v, (p, s) in m.vars.items() if p == pt and m.names.get(v, '').endswith(POOL_VAR_SUFFIX) and DEC_BINDING in m.decos.get(v, {})), None)
        if v is None:
            v = m.new_id(); m._insert_decl([4 << 16 | OP_VARIABLE, pt, v, SC_UNIFORM_CONSTANT])
            nm = f'{prefix}_{tag}{len(pools)}{POOL_VAR_SUFFIX}'
            decl_names.append([2 + len(lit_string(nm)) << 16 | OP_NAME, v, *lit_string(nm)])
            decl_decos.extend([[4 << 16 | OP_DECORATE, v, DEC_SET, 0], [4 << 16 | OP_DECORATE, v, DEC_BINDING, 0x7000 + len(new_vars)]]); new_vars.append(v)
        pools[ty, n] = (v, m.add_type(OP_TYPE_POINTER, SC_UNIFORM_CONSTANT, ty))
        return pools[ty, n]
    smp_t = m.add_type(OP_TYPE_SAMPLER)
    for sp, elem, img, _ in plans.values():
        cbuf(sp['prefix'], sp['slot']); pool(sp['prefix'], img, POOL_TEX_LEN, 'tpool')
        if m.op(elem) == OP_TYPE_SAMPLED_IMAGE: pool(sp['prefix'], smp_t, POOL_SAMP_LEN, 'spool')
        if isinstance(sp['samp'], tuple) and sp['samp'][0] != 'id': cbuf(sp['prefix'], sp['samp'][0])
    for v in (0, 1, 2, 3, 20, 0xfffff): c(v)
    for sp, _, _, single in plans.values():
        if single: c(sp['off'] // 16); c(sp['off'] // 4 & 3)
        else: c(sp['off'] // 4)
        if isinstance(sp['samp'], tuple): (c(sp['samp'][1]) if sp['samp'][0] == 'id' else (c(sp['samp'][1] // 16), c(sp['samp'][1] // 4 & 3)))
    if decl_decos:
        at = max(k for k, x in enumerate(m.ins) if x[0] & 0xffff in (OP_DECORATE, OP_MEMBER_DECORATE)) + 1
        m.ins[at:at] = decl_decos
    if decl_names:
        names = [k for k, x in enumerate(m.ins) if x[0] & 0xffff == OP_NAME]
        at = names[-1] + 1 if names else next(k for k, x in enumerate(m.ins) if x[0] & 0xffff in (OP_DECORATE, OP_MEMBER_DECORATE))
        m.ins[at:at] = decl_names
    if m.header[1] >= 0x10400:   # SPIR-V 1.4 on: every global variable the entry point uses is in its interface (a reused block the shader did not read before as well)
        have = set(m.interface())
        add = list(dict.fromkeys(v for v in [x[0] for x in cbufs.values()] + [x[0] for x in pools.values()] if v not in have))
        if add: m.entry.extend(add); m.entry[0] = len(m.entry) << 16 | OP_ENTRY_POINT
    m.index()
    # the bodies, at the instructions' indices from here on
    rtype, body = {i: t for i, (t, _) in m.consts.items()}, False   # a value's type: its result type
    for x in m.ins:
        op = x[0] & 0xffff; body = body or op == OP_FUNCTION
        if body and len(x) > 2 and op not in NO_RESULT_OPS and op not in (OP_LABEL, OP_NAME, OP_DECORATE): rtype[x[2]] = x[1]
    ins_of = lambda op, ty, *w: (lambda r: (r, [(3 + len(w)) << 16 | op, ty, r, *w]))(m.new_id())
    def word(code, prefix, slot, w):   # the handle word at 32-bit word index w (an id) of a uniform slot's block → u32
        v, sca, pt = cbufs[prefix, slot]
        r1, i1 = ins_of(OP_SHR, u32, w, c(2)); r2, i2 = ins_of(OP_AND, u32, w, c(3))
        r3, i3 = ins_of(OP_ACCESS_CHAIN, pt, v, c(0), r1, r2); r4, i4 = ins_of(OP_LOAD, sca, r3)
        code += [i1, i2, i3, i4]
        if sca == u32: return r4
        r5, i5 = ins_of(OP_BITCAST, u32, r4); code.append(i5); return r5
    def word_at(code, prefix, slot, off):   # the word at constant byte offset off of a uniform slot's block → u32
        v, sca, pt = cbufs[prefix, slot]
        r3, i3 = ins_of(OP_ACCESS_CHAIN, pt, v, c(0), c(off // 16), c(off // 4 & 3)); r4, i4 = ins_of(OP_LOAD, sca, r3); code += [i3, i4]
        if sca == u32: return r4
        r5, i5 = ins_of(OP_BITCAST, u32, r4); code.append(i5); return r5
    f0 = next(k for k, x in enumerate(m.ins) if x[0] & 0xffff == OP_FUNCTION)
    drop, at_load, before = set(), {}, collections.defaultdict(list)
    gone, dead, body_decos = set(plans), set(plans), []
    for var, (sp, elem, img, single) in plans.items():
        tv, tpt = pools[img, POOL_TEX_LEN]
        combined = m.op(elem) == OP_TYPE_SAMPLED_IMAGE
        if single: sites = [(None, None, [k for k, x in enumerate(m.ins) if x[0] & 0xffff == OP_LOAD and x[3] == var])]
        else:
            sites = []
            for k_ac in [k for k, x in enumerate(m.ins) if len(x) == 5 and x[0] & 0xffff in (OP_ACCESS_CHAIN, OP_IN_BOUNDS_ACCESS_CHAIN) and x[3] == var]:
                drop.add(k_ac); ac_id = m.ins[k_ac][2]; dead.add(ac_id)
                sites.append((ac_id, m.ins[k_ac][4], [k for k, x in enumerate(m.ins) if x[0] & 0xffff == OP_LOAD and x[3] == ac_id]))
        for ac_id, idx, lds in sites:
            for k_ld in lds:
                ld = m.ins[k_ld]; code = []
                nu = (ac_id is not None and DEC_NONUNIFORM in m.decos.get(ac_id, {})) or DEC_NONUNIFORM in m.decos.get(ld[2], {})
                if single: h = word_at(code, sp['prefix'], sp['slot'], sp['off'])
                else:
                    ity = rtype.get(idx, u32)
                    ku = idx
                    if ity != u32: ku, i0 = ins_of(OP_BITCAST, u32, idx); code.append(i0)
                    w, i1 = ins_of(OP_SHL, u32, ku, c(1)); code.append(i1)
                    if sp['off']: w, i2 = ins_of(OP_IADD_, u32, w, c(sp['off'] // 4)); code.append(i2)
                    h = word(code, sp['prefix'], sp['slot'], w)
                s = sp['samp']
                if isinstance(s, tuple) and s[0] != 'id':   # one sampler word ORed into every handle (handle type 1)
                    h2 = word_at(code, sp['prefix'], s[0], s[1])
                    h, i6 = ins_of(OP_OR, u32, h, h2); code.append(i6)
                tid, i7 = ins_of(OP_AND, u32, h, c(0xfffff)); pi, i8 = ins_of(OP_ACCESS_CHAIN, tpt, tv, tid); code += [i7, i8]
                if nu: body_decos.append([3 << 16 | OP_DECORATE, pi, DEC_NONUNIFORM])
                if not combined:
                    if nu and DEC_NONUNIFORM not in m.decos.get(ld[2], {}): body_decos.append([3 << 16 | OP_DECORATE, ld[2], DEC_NONUNIFORM])
                    code.append([4 << 16 | OP_LOAD, img, ld[2], pi]); at_load[k_ld] = code; continue
                dead.add(ld[2])
                im, i9 = ins_of(OP_LOAD, img, pi); code.append(i9)
                if isinstance(s, tuple) and s[0] == 'id': sid = c(s[1])
                else: sid, i10 = ins_of(OP_SHR, u32, h, c(20)); code.append(i10)
                sv, spt = pools[smp_t, POOL_SAMP_LEN]
                ps_, i11 = ins_of(OP_ACCESS_CHAIN, spt, sv, sid); sm, i12 = ins_of(OP_LOAD, smp_t, ps_); code += [i11, i12]
                if nu: body_decos.extend([[3 << 16 | OP_DECORATE, d, DEC_NONUNIFORM] for d in (im, ps_, sm)])
                at_load[k_ld] = code
                for kc in sorted({k for k in range(f0, len(m.ins)) if k != k_ld and ld[2] in _id_words(m.ins[k])}):   # a sampled image made right before each use
                    r, i13 = ins_of(OP_SAMPLED_IMAGE, elem, im, sm)
                    if nu: body_decos.append([3 << 16 | OP_DECORATE, r, DEC_NONUNIFORM])
                    x = m.ins[kc]; xo = x[0] & 0xffff
                    x[1:] = [r if v == ld[2] and not _literal_word(xo, j) else v for j, v in enumerate(x[1:], 1)]
                    before[kc].append(i13)
    out = []
    for k, x in enumerate(m.ins):
        op = x[0] & 0xffff
        if k in drop or (op == OP_VARIABLE and len(x) > 2 and x[2] in gone) or (op in (OP_NAME, OP_DECORATE) and x[1] in dead): continue
        if op == OP_ENTRY_POINT and gone & set(x[3:]):
            _, n = string_at(x, 3); x = x[:n] + [v for v in x[n:] if v not in gone]; x[0] = len(x) << 16 | OP_ENTRY_POINT
        out += before.get(k, [])
        out += at_load[k] if k in at_load else [x]
    if body_decos:
        at = max(k for k, x in enumerate(out) if x[0] & 0xffff in (OP_DECORATE, OP_MEMBER_DECORATE)) + 1
        out[at:at] = body_decos
    m.ins = out
    m.index()
    return len(plans)


OP_FUNCTION_PARAMETER, OP_FUNCTION_CALL = 55, 57
OP_IADD, OP_ISUB, OP_IMUL, OP_SHR_LOGICAL, OP_SHR_ARITH, OP_SHL_LOGICAL, OP_BITWISE_OR, OP_BITWISE_XOR, OP_BITWISE_AND = 128, 130, 132, 194, 195, 196, 197, 198, 199
OP_CONTROL_BARRIER, OP_GROUP_NON_UNIFORM_SHUFFLE = 224, 345
SC_WORKGROUP, SCOPE_SUBGROUP, SEM_ACQ_REL_WORKGROUP = 4, 3, 0x8 | 0x100
BUILTIN_SUBGROUP_SIZE, BUILTIN_SUBGROUP_ID, BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID = 36, 40, 41
CAP_GROUP_NON_UNIFORM, EXEC_MODE_LOCAL_SIZE = 61, 17
VN_OPS = {OP_IADD, OP_ISUB, OP_IMUL, OP_SHR_LOGICAL, OP_SHR_ARITH, OP_SHL_LOGICAL, OP_BITWISE_OR, OP_BITWISE_XOR, OP_BITWISE_AND}


def input_builtin(m, builtin, ty):
    """The Input variable of a builtin (a plain variable), added with its decoration and in the entry point's interface when the module has none → its id"""
    v, member = m.builtin_var(SC_INPUT, builtin)
    if v is not None and member is None: return v
    p = m.add_type(OP_TYPE_POINTER, SC_INPUT, ty); v = m.new_id()
    m._insert_decl([4 << 16 | OP_VARIABLE, p, v, SC_INPUT])
    m.ins.insert(next(k for k, x in enumerate(m.ins) if x[0] & 0xffff == OP_DECORATE), [4 << 16 | OP_DECORATE, v, DEC_BUILTIN, builtin])
    k = next(k for k, x in enumerate(m.ins) if x[0] & 0xffff == OP_ENTRY_POINT)
    m.ins[k] = m.ins[k] + [v]; m.ins[k][0] = len(m.ins[k]) << 16 | OP_ENTRY_POINT
    m.index()
    return v


BUILTIN_BASE_INSTANCE, CAP_DRAW_PARAMETERS = 4425, 4427
C0_BASE_INSTANCE_ROW, C0_BASE_INSTANCE_COMP = 0x644 // 16, 0x644 % 16 // 4   # dmsh_abi.h DMSH_C0_BASE_INSTANCE: row 100 of the vec4 block, component y


def base_instance(m, c0):
    """The driver segment's base-instance word (c0 + 0x644, row 100 component y of the vec4 block c0) read from the BaseInstance builtin in a vertex shader
    (dmsh_build.py vs_base_instance, the same rule on Metal). GLSLC adds that word to Maxwell's instance ID where a shader needs the absolute instance; the replay writes it
    from the draw's CPU record (vka_bind.c), whose base instance is 0 for an indirect draw, while each draw of an indirect (count) command has its own firstInstance, which
    the GPU may have written earlier in the submission. Mario Kart World's vegetation (one vkCmdDrawIndexedIndirectCount, up to 76 draws) found its 80-byte instance records at
    (InstanceIndex - BaseInstance + c0[100].y) * 80 + 32 and took the first draw's. A load of the word becomes a load of BaseInstance bit-cast to the load's type; a load of
    the whole row 100 gets the word inserted as component 1. The base-vertex word (0x640) needs nothing: the translator reads Maxwell's vertex ID as VertexIndex, which holds
    vertexOffset already. → (loads rewritten, reads left as they were: a computed row or component index, the whole block or array, a chain used otherwise than by a load)"""
    if m.model != 'vs': return 0, 0
    chains, left = {}, 0   # access chain → component it reads (None: the whole row)
    for x in m.ins:
        op = x[0] & 0xffff
        if op in (OP_ACCESS_CHAIN, OP_IN_BOUNDS_ACCESS_CHAIN) and x[3] == c0:
            idx = [const_int(m, i) for i in x[4:]]
            if len(idx) < 2 or None in idx[:2]: left += 1; continue   # the whole array, or a computed row that may be 100
            if idx[1] != C0_BASE_INSTANCE_ROW: continue
            if len(idx) == 2: chains[x[2]] = None
            elif idx[2] is None: left += 1
            elif idx[2] == C0_BASE_INSTANCE_COMP: chains[x[2]] = idx[2]
        elif op == OP_LOAD and x[3] == c0: left += 1
    loads, in_fn = [], False
    for x in m.ins:
        op = x[0] & 0xffff
        in_fn = (in_fn or op == OP_FUNCTION) and op != OP_FUNCTION_END
        if not in_fn: continue
        if op == OP_LOAD and x[3] in chains: loads.append(x)
        elif op not in (OP_ACCESS_CHAIN, OP_IN_BOUNDS_ACCESS_CHAIN) or x[2] not in chains:
            for v in maybe_ids(x):
                if v in chains: chains.pop(v); left += 1   # (a pointer passed on: left alone)
    loads = [x for x in loads if x[3] in chains]
    for x in loads:   # the loaded value: a 32-bit scalar (the word) or a vector of them (the row)
        s = m.scalar_of(x[1])
        if m.op(s) not in (OP_TYPE_INT, OP_TYPE_FLOAT) or m.types[s][2] != 32: chains.pop(x[3], None); left += 1
    loads = [x for x in loads if x[3] in chains]
    if not loads: return 0, left
    v, member = m.builtin_var(SC_INPUT, BUILTIN_BASE_INSTANCE)
    if v is None or member is not None:
        v = input_builtin(m, BUILTIN_BASE_INSTANCE, m.find_type(OP_TYPE_INT, 32, 1) or m.add_type(OP_TYPE_INT, 32, 1))
    ity = m.pointee(m.vars[v][0])[1]
    done = {id(x) for x in loads}; out = []
    for x in m.ins:
        if id(x) not in done: out.append(x); continue
        b = m.new_id(); out.append([4 << 16 | OP_LOAD, ity, b, v])
        if chains[x[3]] is None:   # the whole row: loaded as it was, the word put in
            s = m.scalar_of(x[1]); r, w = m.new_id(), m.new_id()
            out.append([x[0], x[1], r, *x[3:]])
            out.append([4 << 16 | (OP_COPY_OBJECT if s == ity else OP_BITCAST), s, w, b])
            out.append([6 << 16 | OP_COMPOSITE_INSERT, x[1], x[2], w, r, C0_BASE_INSTANCE_COMP])
        else: out.append([4 << 16 | (OP_COPY_OBJECT if x[1] == ity else OP_BITCAST), x[1], x[2], b])
    gone = {c for c, comp in chains.items() if comp is not None}   # the word's chains, now unused (the build's report counts reads by access chain)
    m.ins = [x for x in out if not (x[0] & 0xffff in (OP_ACCESS_CHAIN, OP_IN_BOUNDS_ACCESS_CHAIN) and x[2] in gone)]
    if CAP_DRAW_PARAMETERS not in m.caps:
        at = max(k for k, x in enumerate(m.ins) if x[0] & 0xffff == OP_CAPABILITY); m.ins.insert(at + 1, [2 << 16 | OP_CAPABILITY, CAP_DRAW_PARAMETERS])
        if m.header[1] < 0x10300 and 'SPV_KHR_shader_draw_parameters' not in m.exts:   # (core from SPIR-V 1.3, which the translator writes)
            e = lit_string('SPV_KHR_shader_draw_parameters'); m.ins.insert(at + 2, [(1 + len(e)) << 16 | OP_EXTENSION, *e])
    m.index()
    return len(loads), left


def workgroup_bytes(m):
    """Bytes of the module's Workgroup variables (arrays of 32-bit scalars or vectors, as the translator declares them); None for another type"""
    n = 0
    for vid, (ptr, sc) in m.vars.items():
        if sc != SC_WORKGROUP: continue
        t, count = m.strip_arrays(m.pointee(ptr)[1])
        comps = m.types[t][3] if m.op(t) == OP_TYPE_VECTOR else 1
        s = m.scalar_of(t)
        if m.op(s) not in (OP_TYPE_INT, OP_TYPE_FLOAT) or m.types[s][2] != 32 or not count: return None
        n += 4 * comps * count
    return n


class BlockValues:
    """Value numbers within a block of the translator's code, which keeps its registers in Function variables: a load of a variable numbers as the value last stored to it in
    the block, or as (variable, version, block) with a version that every store and every call taking it as an argument moves; bit casts and copies keep their operand's
    number; integer arithmetic numbers by its operation and operands' numbers, a load of an Input variable (or of a constant index into one) by the variable. Two values
    with one number hold the same bits in every lane. The block is in a load's number because versions follow the program's order, not its paths: a load in an earlier
    block (whose id a later block may use) and a reload here with no store between them in that order can still differ, when a loop's back edge reaches this block from
    a store later in the order. see(x) before x is passed on; block() at each label; function() at each OpFunction"""
    def __init__(self, m): self.m = m; self.inptr = {}; self.blk = 0; self.function()
    def function(self): self.fvars, self.fbase, self.ver, self.stored, self.vn = set(), {}, {}, {}, {}
    def block(self): self.stored = {}; self.blk += 1
    def __call__(self, i): return self.vn.get(i, i)
    def key_of_var(self, p):   # the number of what a load of Function variable p would give here
        b = self.fbase.get(p, p)
        return self(self.stored[p]) if p in self.stored else ('ld', b, self.ver.get(b, 0), self.blk)
    def bump(self, p):
        b = self.fbase.get(p, p); self.ver[b] = self.ver.get(b, 0) + 1; self.stored.pop(b, None)
    def see(self, x):
        m, op = self.m, x[0] & 0xffff
        if op == OP_FUNCTION: self.function()
        elif op == OP_LABEL: self.block()
        elif (op == OP_VARIABLE and len(x) > 3 and x[3] == SC_FUNCTION) or (op == OP_FUNCTION_PARAMETER and m.op(x[1]) == OP_TYPE_POINTER and m.types[x[1]][2] == SC_FUNCTION):
            self.fvars.add(x[2])   # a local variable, or the translator's pointer argument (written only through a store here or by a call)
        elif op in (OP_ACCESS_CHAIN, OP_IN_BOUNDS_ACCESS_CHAIN) and (x[3] in self.fvars or x[3] in self.fbase): self.fbase[x[2]] = self.fbase.get(x[3], x[3])
        elif op == OP_STORE and (x[1] in self.fvars or x[1] in self.fbase):
            self.bump(x[1])
            if x[1] in self.fvars: self.stored[x[1]] = x[2]
        elif op == OP_LOAD and x[3] in self.fvars: self.vn[x[2]] = self.key_of_var(x[3])
        elif op == OP_LOAD and (x[3] in self.inptr or m.vars.get(x[3], (0, 0))[1] == SC_INPUT): self.vn[x[2]] = ('in', self.inptr.get(x[3], x[3]))
        elif op in (OP_ACCESS_CHAIN, OP_IN_BOUNDS_ACCESS_CHAIN) and m.vars.get(x[3], (0, 0))[1] == SC_INPUT and all(i in m.consts for i in x[4:]): self.inptr[x[2]] = (x[3], *x[4:])
        elif op in (OP_BITCAST, OP_COPY_OBJECT): self.vn[x[2]] = self(x[3])
        elif op in VN_OPS: self.vn[x[2]] = (op, self(x[3]), self(x[4]))
        elif op == OP_FUNCTION_CALL:
            for p in x[4:]:
                if p in self.fvars or p in self.fbase: self.bump(p)

OP_PHI, OP_TERMINATE_INVOCATION, OP_DEMOTE_TO_HELPER = 245, 4416, 5380
SHUFFLE_TYPED = {OP_LOAD, OP_BITCAST, OP_COPY_OBJECT, OP_COMPOSITE_EXTRACT, OP_SELECT, OP_EXT_INST, OP_PHI, OP_GROUP_NON_UNIFORM_SHUFFLE} | VN_OPS   # [opcode, type, result, ...]


def is_shuffle32(m, x):
    """An OpGroupNonUniformShuffle of a 32-bit scalar at subgroup scope (the translator's warp shuffles; shuffle_cse and shuffle_lds take these)"""
    return (x[0] & 0xffff == OP_GROUP_NON_UNIFORM_SHUFFLE and m.op(x[1]) in (OP_TYPE_INT, OP_TYPE_FLOAT) and m.types[x[1]][2] == 32
            and m.consts.get(x[3], (0, [0]))[1] == [SCOPE_SUBGROUP])


SHUFFLE_KEEP = None   # shared shuffle results a block keeps for later repeats (None: every one); see shuffle_cse


def shuffle_cse(m, keep=SHUFFLE_KEEP):
    """The 32-bit subgroup shuffles of a module with their constant addends taken out, and a shuffle that repeats an earlier one in its block replaced by that one's result
    (before shuffle_lds, and in the base module, which Qualcomm's driver shuffles natively). The translator's LDSM computes a row address as Ra + UR + the instruction's offset
    and shuffles it once per matrix (InstEmitAmpereTensor.cs ALdsm: 4 shuffles for .x4, 2 a matrix for .MT88), and the LDSMs of a block read one base at different offsets,
    so no two of their shuffles were alike: agl's and NDVE's networks shuffled 216-992 times a thread (Zelda: Ocarina of Time) and shuffle_lds stored each address apart.
    (1) A shuffle of x + c, with c an OpConstant, becomes shuffle(x) + c: lane L reads lane i's x + c, which is lane i's x plus the same c, and the adds wrap mod 2^32 either
    way; an inactive source lane gives an undefined value either way. The walk from the shuffled value to the add goes through bit casts, copies and loads of a register stored
    earlier in the block (BlockValues), each of which keeps the 32 bits, and repeats for nested constants; x is the add's operand, so it is defined wherever the add's result
    is. (2) A shuffle whose value and index have the value numbers of an earlier shuffle's in the block (BlockValues: the same bits in every lane) takes that one's result,
    bit-cast to its type when they differ: one block runs with one set of invocations, so the two read the same lanes. A demote to helper invocation ends the sharing, and so
    does a call of a function that may kill, terminate or demote an invocation (itself or through its calls); other calls leave the set as it was. Neither is done downstream: Ryujinx's optimizer has no value numbering, and NIR's shuffle intrinsic is not reorderable, so nir_opt_cse leaves it.
    keep (1 or more, or None): at most that many results are kept for later repeats, the most recently used (a repeat of a dropped one shuffles again); a kept result stays live until its last
    use, so with keep=None a long block can hold many of them across thousands of instructions (the register pressure hmma_lds's keep bounds for its gathers).
    → (shuffles with their constants taken out, shuffles that take an earlier one's result); the module is rewritten in place, unchanged when both are 0"""
    if not any(is_shuffle32(m, x) for x in m.ins): return 0, 0
    defs, rtype = {}, {i: t for i, (t, _) in m.consts.items()}
    for x in m.ins:
        op = x[0] & 0xffff
        if op in (OP_IADD, OP_BITCAST, OP_COPY_OBJECT): defs[x[2]] = x
        if op in SHUFFLE_TYPED and len(x) > 2: rtype[x[2]] = x[1]
    def int32(t): return (m.int_type(t) or (0,))[0] == 32
    alias = {}   # a load of a register → the id stored to it earlier in the load's block (which therefore dominates the load)
    def split(v):   # → (x, [(type, constant)] innermost first): v's 32 bits are x + c1 + c2 ... (mod 2^32)
        adds = []
        while True:
            i = v
            while True:   # through loads of a register stored in this block, bit casts and copies: the same 32 bits
                i = alias.get(i, i); d = defs.get(i)
                if d is None or d[0] & 0xffff == OP_IADD: break
                i = d[3]
            if d is None or not int32(d[1]): break
            if d[4] in m.consts and int32(rtype.get(d[3])): base, c = d[3], d[4]
            elif d[3] in m.consts and int32(rtype.get(d[4])): base, c = d[4], d[3]
            else: break
            adds.append((d[1], c)); v = base
        return v, adds[::-1]
    ends, cur, calls = set(), None, {}   # functions that may end or demote an invocation, themselves or through a call: a call of one ends the sharing
    for x in m.ins:
        op = x[0] & 0xffff
        if op == OP_FUNCTION: cur = x[2]; calls[cur] = set()
        elif op in (OP_KILL, OP_TERMINATE_INVOCATION, OP_DEMOTE_TO_HELPER): ends.add(cur)
        elif op == OP_FUNCTION_CALL: calls[cur].add(x[3])
    while True:
        more = {f for f, c in calls.items() if f not in ends and c & ends}
        if not more: break
        ends |= more
    out, V, memo = [], BlockValues(m), {}
    factored = reused = 0
    def em(op, ty, *ops):
        r = m.new_id(); out.append([(3 + len(ops)) << 16 | op, ty, r, *ops]); return r
    for x in m.ins:
        op = x[0] & 0xffff
        if op in (OP_FUNCTION, OP_LABEL, OP_DEMOTE_TO_HELPER) or (op == OP_FUNCTION_CALL and x[3] in ends): memo = {}
        if op == OP_LOAD and x[3] in V.stored: alias[x[2]] = V.stored[x[3]]
        if not is_shuffle32(m, x): V.see(x); out.append(x); continue
        ty, res, scope, val, idx = x[1:6]
        base, adds = split(val)
        key = (V(base), V(idx))
        if key in memo: s, st = memo[key] = memo.pop(key); reused += 1   # (now the most recently used)
        else:
            if keep is not None and memo and len(memo) >= keep: memo.pop(next(iter(memo)))   # (the least recently used is dropped)
            if not adds: memo[key] = (res, ty); V.see(x); out.append(x); continue   # (the first of its kind, as it was)
            st = rtype[base]; s = em(OP_GROUP_NON_UNIFORM_SHUFFLE, st, scope, base, idx); memo[key] = (s, st)
        if adds and not int32(st): s, st = em(OP_BITCAST, adds[0][0], s), adds[0][0]   # (an earlier float shuffle of the same bits)
        for t, c in adds: s, st = em(OP_IADD, t, s, c), t
        factored += bool(adds)
        y = [4 << 16 | (OP_COPY_OBJECT if st == ty else OP_BITCAST), ty, res, s]
        V.see(y); out.append(y)
    if factored or reused: m.ins = out; m.index()
    return factored, reused


# ---- Subgroup-uniform control flow (shuffle_lds: which shuffles every lane of the subgroup reaches together) ----
# What a value's result is uniform across the subgroup from: the ops below compute it from their id operands alone; the group operations listed give every lane one
# result when every lane is there (Reduce: group operation 0); the built-ins listed are one value a subgroup (SubgroupId: per subgroup)
UNI_PURE = (set(range(109, 125)) | set(range(126, 162)) | set(range(164, 206)) | {83, 80, 156, 157, 158, 159, 160, 161})   # conversions, arithmetic, logic, compares, bit ops
UNI_GROUP_ALL = {334, 335, 336, 338, 339, 343, 344}   # All, Any, AllEqual, BroadcastFirst, Ballot, BallotFindLSB / MSB: (type, id, scope, operand...)
UNI_GROUP_REDUCE = {342} | set(range(349, 363))       # BallotBitCount and the arithmetic / bitwise group operations: uniform with Reduce only
UNI_BUILTINS = {24, 25, 26, 36, 38, 40}               # NumWorkgroups, WorkgroupSize, WorkgroupId, SubgroupSize, NumSubgroups, SubgroupId
UNI_MEMORY = {SC_UNIFORM_CONSTANT, SC_UNIFORM, SC_PUSH_CONSTANT}


def _cfg(body):
    """{label: [successor labels ('exit' for a return, kill or unreachable)]}, [labels in order], {label: [instructions]}, {label: (its conditional branch's condition
    or switch selector, or None)} of one function's body"""
    succ, order, ins, cond, cur = {}, [], {}, {}, None
    for x in body:
        op = x[0] & 0xffff
        if op == OP_LABEL: cur = x[1]; order.append(cur); succ[cur], ins[cur], cond[cur] = [], [], None; continue
        if cur is None: continue
        ins[cur].append(x)
        if op == OP_BRANCH: succ[cur] = [x[1]]
        elif op == OP_BRANCH_CONDITIONAL: succ[cur] = [x[2], x[3]]; cond[cur] = x[1]
        elif op == OP_SWITCH: succ[cur] = [x[2]] + [x[k] for k in range(4, len(x), 2)]; cond[cur] = x[1]
        elif op in (OP_RETURN, OP_RETURN_VALUE, OP_KILL, 255, OP_TERMINATE_INVOCATION): succ[cur] = ['exit']
    return succ, order, ins, cond


def _ipdom(succ, order):
    """{label: its immediate post-dominator ('exit' when only the function's end post-dominates it)}: post-dominator sets as bit masks, by iteration over the blocks"""
    nodes = order + ['exit']; bit = {n: 1 << i for i, n in enumerate(nodes)}; full = (1 << len(nodes)) - 1
    pd = {n: full for n in order}; pd['exit'] = bit['exit']
    changed = True
    while changed:
        changed = False
        for n in reversed(order):
            acc = full
            for s in succ[n] or ['exit']: acc &= pd.get(s, bit['exit'])
            v = acc | bit[n]
            if v != pd[n]: pd[n] = v; changed = True
    out = {}
    for n in order:
        strict = pd[n] & ~bit[n]
        out[n] = max((d for d in nodes if strict & bit[d]), key=lambda d: bin(pd[d]).count('1'))   # the closest: the one with the most post-dominators of its own
    return out


def subgroup_uniform_shuffles(m, debug=None):
    """{id(x): level} of the 32-bit shuffles (is_shuffle32) in the entry point's function whose control flow is uniform: level 0, no conditional branch whose condition
    may differ between the lanes of a subgroup decides whether the block runs, so every lane of the subgroup that entered the function is there; level 1, the conditions
    differ at most between the subgroup's 32-lane halves (the translator's warps: the lane's half, lane & 0x60, and what is computed from it, as a warp's half of a ballot),
    so each half is there whole or not at all. A divergence analysis over
    the translator's code (registers in Function variables): values start uniform and become varying from lane ids, memory other than uniform / push constant, calls,
    shuffles and other varying group results, atomics and image reads, phis at the join of a varying branch, and Function variables stored a varying value or in varying
    code (a memory or image read takes its address's and coordinates' level: every lane there reads one value); a block is varying between a branch on a varying value
    and the branch's immediate post-dominator (a loop on a varying condition, everything after a lane may
    have returned). shuffle_lds rewrites only these: a subgroup barrier where some lanes are not there is undefined (Qualcomm's driver lost the device on Ocarina of Time's
    foliage culling with it, and on Turnip the culled foliage flickered: Castle Town, 2026-11-27)"""
    entry = next((x[2] for x in m.ins if x[0] & 0xffff == OP_ENTRY_POINT), None)
    k0 = next((k for k, x in enumerate(m.ins) if x[0] & 0xffff == OP_FUNCTION and x[2] == entry), None)
    if k0 is None: return set()
    k1 = next(k for k in range(k0, len(m.ins)) if m.ins[k][0] & 0xffff == OP_FUNCTION_END)
    body = m.ins[k0 + 1:k1]
    succ, order, ins, cond = _cfg(body)
    if not order: return set()
    ipd = _ipdom(succ, order)
    builtin = {v: d[DEC_BUILTIN][0] for v, d in m.decos.items() if DEC_BUILTIN in d}
    fvars = {x[2] for x in body if x[0] & 0xffff == OP_VARIABLE and len(x) > 3 and x[3] == SC_FUNCTION}
    has_result = lambda x: len(x) >= 3 and x[1] in m.types and x[0] & 0xffff != OP_STORE   # (an instruction with a result type: its result is x[2])
    base = {}   # access chain → its root variable
    for x in body:
        if x[0] & 0xffff in (OP_ACCESS_CHAIN, OP_IN_BOUNDS_ACCESS_CHAIN, OP_PTR_ACCESS_CHAIN): base[x[2]] = base.get(x[3], x[3])
    root = lambda p: base.get(p, p)
    cval = lambda i: m.consts[i][1][0] if i in m.consts and len(m.consts[i][1]) == 1 else None
    # functions whose results (and what they write through their pointer arguments) are as uniform as their arguments: no lane id or other varying input, no atomic,
    # no group operation, and only calls of such functions (the translator's helpers: texel fetch scaling, the raw memory search and its loads)
    fbody, fn = {}, None
    for x in m.ins:
        op = x[0] & 0xffff
        if op == OP_FUNCTION: fn = x[2]; fbody[fn] = []
        elif op == OP_FUNCTION_END: fn = None
        elif fn is not None: fbody[fn].append(x)
    impure = set()
    for f, xs in fbody.items():
        for x in xs:
            op = x[0] & 0xffff
            if (227 <= op <= 242 or 333 <= op <= 366 or op in (4396, 4397, 5000)
                    or (op == OP_LOAD and m.vars.get(x[3], (0, None))[1] == SC_INPUT and builtin.get(x[3]) not in UNI_BUILTINS)):
                impure.add(f); break
    while True:
        more = {f for f, xs in fbody.items() if f not in impure and any(x[0] & 0xffff == OP_FUNCTION_CALL and x[3] in impure for x in xs)}
        if not more: break
        impure |= more
    called = {p for x in body if x[0] & 0xffff == OP_FUNCTION_CALL and x[3] in impure for p in x[4:]}
    # levels: 0 uniform across the subgroup, 1 uniform within each 32-lane half (the translator's warp: (lane & 0x60), its half of a ballot), 2 varying
    lev, lane, vlev, blev, jlev = {}, set(), {root(p): 2 for p in called if root(p) in fvars}, {}, {}
    L = lambda i: lev.get(i, 0)
    changed = True
    while changed:
        changed = False
        def put(i, v):
            nonlocal changed
            if v > lev.get(i, 0): lev[i] = v; changed = True
        for lab in order:
            bl = blev.get(lab, 0)
            for x in ins[lab]:
                op = x[0] & 0xffff
                if op == OP_STORE:
                    r = root(x[1])
                    if r in fvars:
                        v = max(bl, L(x[2]), L(x[1]))
                        if v > vlev.get(r, 0): vlev[r] = v; changed = True
                    continue
                if not has_result(x) or op == OP_VARIABLE: continue   # (a variable's pointer is one for all; what it holds is vlev's)
                res = x[2]
                if op in (OP_BITCAST, OP_COPY_OBJECT) and x[3] in lane:
                    if res not in lane: lane.add(res); changed = True
                    put(res, 2); continue
                if op == OP_BITWISE_AND and (x[3] in lane or x[4] in lane):   # lane & c with no bit under 32: the lane's half
                    c = cval(x[4] if x[3] in lane else x[3]); v = 1 if c is not None and not c & 0x1f else 2
                elif op == OP_SHR_LOGICAL and x[3] in lane: v = 1 if (cval(x[4]) or 0) >= 5 else 2
                elif op in UNI_PURE or op == OP_SELECT: v = max(L(a) for a in x[3:]) if len(x) > 3 else 0
                elif op == OP_COMPOSITE_EXTRACT: v = L(x[3])
                elif op in (OP_COMPOSITE_INSERT, OP_VECTOR_SHUFFLE): v = max(L(x[3]), L(x[4]))
                elif op == OP_EXT_INST: v = max((L(a) for a in x[5:]), default=0)
                elif op in (OP_ACCESS_CHAIN, OP_IN_BOUNDS_ACCESS_CHAIN, OP_PTR_ACCESS_CHAIN): v = max(L(a) for a in x[3:])
                elif op == OP_LOAD:
                    p_, r = x[3], root(x[3])
                    if r in fvars: v = max(L(p_), vlev.get(r, 0))
                    elif r in m.vars and m.vars[r][1] == SC_INPUT:
                        b_ = builtin.get(r)
                        if b_ == BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID and res not in lane: lane.add(res); changed = True
                        v = 0 if b_ in UNI_BUILTINS else 2
                    else: v = L(p_)   # memory read at one address by every lane there, in step: one value (an atomic is not a load: varying)
                elif 86 <= op <= 107: v = max((L(a) for a in x[3:]), default=0)
                elif op == OP_FUNCTION_CALL and x[3] not in impure:   # its result and what it writes through its pointers: the arguments' level (and the code's)
                    v = max([bl] + [max(L(a), vlev.get(root(a), 0)) for a in x[4:]])
                    for a in x[4:]:
                        if root(a) in fvars and v > vlev.get(root(a), 0): vlev[root(a)] = v; changed = True   # images: one texel read at the same coordinates (and sampler) by every lane there
                elif op == OP_PHI:   # its incoming values, the code they come from, and the branch it joins: which value a lane takes
                    v = max([L(x[k]) for k in range(3, len(x), 2)] + [blev.get(x[k], 0) for k in range(4, len(x), 2)]
                            + [jl for h, jl in jlev.items() if ipd[h] == lab])
                # one result for every lane there, whatever each lane gives (a ballot of a varying predicate is one mask): as uniform as the code it runs in
                elif op in UNI_GROUP_ALL and m.consts.get(x[3], (0, [0]))[1] == [SCOPE_SUBGROUP]: v = bl
                elif op in UNI_GROUP_REDUCE and m.consts.get(x[3], (0, [0]))[1] == [SCOPE_SUBGROUP] and len(x) > 4 and x[4] == 0: v = bl
                elif op == 337 and m.consts.get(x[3], (0, [0]))[1] == [SCOPE_SUBGROUP]: v = max(bl, L(x[5]))   # Broadcast: as uniform as the lane it reads
                else: v = 2
                put(res, v)
        # the blocks a branch on a non-uniform value decides: from its successors up to (not into) its immediate post-dominator, at that value's level
        for h in order:
            c = cond[h]
            if c is None or L(c) <= jlev.get(h, 0): continue
            jl = jlev[h] = L(c); changed = True
            stop, todo, seen = ipd[h], list(succ[h]), set()
            while todo:
                n = todo.pop()
                if n == stop or n == 'exit' or n in seen: continue
                seen.add(n); blev[n] = max(blev.get(n, 0), jl); todo.extend(succ[n])
    if debug is not None: debug.update(lev=lev, lane=lane, vlev=vlev, blev=blev, jlev=jlev, cond=cond, ins=ins, order=order)   # (for a look at why)
    return {id(x): blev.get(lab, 0) for lab in order if blev.get(lab, 0) < 2 for x in ins[lab] if is_shuffle32(m, x)}


def shuffle_lds(m, shared_max):
    """The 32-bit subgroup shuffles of a compute module through workgroup memory (the library's DMSH_VK_MOD_SHUFFLE_LDS module, for drivers without an arbitrary-index
    shuffle instruction): each lane stores the value at its slot of its subgroup's row (SubgroupId * SubgroupSize + lane), a subgroup barrier, the slot of the lane asked
    for is read. Turnip has no such instruction: ir3 makes each OpGroupNonUniformShuffle a loop of rotates, one pass per distinct (index - lane) in the subgroup, up to 24
    for the translator's LDSM / MOVM gathers (agl's upscaler network on Donkey Kong Bananza: 389 loops, 10.7 ms a dispatch on the Adreno 840 against 2.0 ms this way);
    Qualcomm's driver shuffles natively and is faster with its base module (1.7 ms against 1.9). Two rows alternate, so a store comes after the other row's reads only
    with the barrier of the exchange between them; an exchange of the value a row still holds in the same block reads it without a store or barrier (LDSM's four reads of
    one address, MOVM's two); the last exchange before the block ends or another function is called gets a trailing barrier. Only the shuffles of the entry point's
    subgroup-uniform control flow are rewritten (subgroup_uniform_shuffles): a shuffle that some lanes of the subgroup may not reach keeps the instruction, since the
    exchange's subgroup barrier is undefined there, and a lane that is not there stores nothing for the others to read where the instruction would have read its register
    (the translator makes NVIDIA's predicated instructions branches, so a lane whose predicate is off is not there, yet a SHFL on NVIDIA reads its register: Ocarina of
    Time's foliage culling counted plants from stale slots and they flickered on Turnip, 2026-11-27). The module is rewritten in place.
    → bytes of workgroup memory added (0: not a compute module with such shuffles, or over shared_max with them; the module is then unchanged)"""
    if m.model != 'cs': return 0
    uni = {i: l for i, l in subgroup_uniform_shuffles(m).items() if l == 0}   # (level 1 would rest on a half's lanes running in step: not taken)
    shuf = [x for x in m.ins if is_shuffle32(m, x) and id(x) in uni]
    ls = next((x[1:4] for x in m.modes if x[0] == EXEC_MODE_LOCAL_SIZE), None)   # (m.modes: the entry point's, without its id)
    used = workgroup_bytes(m)
    if not shuf or ls is None or used is None: return 0
    words = -(-ls[0] * ls[1] * ls[2] // 128) * 128   # a row: SubgroupId * SubgroupSize + lane, subgroups of up to 128 lanes
    if used + 8 * words > shared_max: return 0
    u32 = m.add_type(OP_TYPE_INT, 32, 0)
    arr = m.add_type(OP_TYPE_ARRAY, u32, m.add_const(u32, 2 * words))
    p_arr = m.add_type(OP_TYPE_POINTER, SC_WORKGROUP, arr); p_u = m.add_type(OP_TYPE_POINTER, SC_WORKGROUP, u32)
    xs = m.new_id(); m._insert_decl([4 << 16 | OP_VARIABLE, p_arr, xs, SC_WORKGROUP])
    row_off = [None, m.add_const(u32, words)]; C = {v: m.add_const(u32, v) for v in (SCOPE_SUBGROUP, SEM_ACQ_REL_WORKGROUP)}
    sgid, sgsz, sgl = (input_builtin(m, b, u32) for b in (BUILTIN_SUBGROUP_ID, BUILTIN_SUBGROUP_SIZE, BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID))
    if CAP_GROUP_NON_UNIFORM not in m.caps:
        at = max(k for k, x in enumerate(m.ins) if x[0] & 0xffff == OP_CAPABILITY); m.ins.insert(at + 1, [2 << 16 | OP_CAPABILITY, CAP_GROUP_NON_UNIFORM])
    nm = lit_string('dm_shuffle_rows'); m.ins.insert(next(k for k, y in enumerate(m.ins) if y[0] & 0xffff in (OP_NAME, OP_DECORATE)), [(2 + len(nm)) << 16 | OP_NAME, xs, *nm])
    # the exchange's barrier: a subgroup control barrier where the whole subgroup is there (level 0); where only each 32-lane half is known to be there together (level 1),
    # a memory barrier, which needs no lane to wait for another: a half runs in step (its lanes are one wave's), and its reads stay in its half (the translator's index:
    # (lane & 0x60) | a lane of the warp, HelperFunctionManager GenerateSubgroupShuffleIndex)
    barriers = {0: [4 << 16 | OP_CONTROL_BARRIER, C[SCOPE_SUBGROUP], C[SCOPE_SUBGROUP], C[SEM_ACQ_REL_WORKGROUP]],
                1: [3 << 16 | OP_MEMORY_BARRIER, C[SCOPE_SUBGROUP], C[SEM_ACQ_REL_WORKGROUP]]}
    m.index()
    want = {id(x) for x in shuf}
    calls, cur = {}, None   # functions that exchange, themselves or through a call: a call of one ends the caller's run of exchanges
    for x in m.ins:
        op = x[0] & 0xffff
        if op == OP_FUNCTION: cur = x[2]; calls[cur] = [False, set()]
        elif op == OP_GROUP_NON_UNIFORM_SHUFFLE and id(x) in want: calls[cur][0] = True
        elif op == OP_FUNCTION_CALL: calls[cur][1].add(x[3])
    exch = {f for f, (h, _) in calls.items() if h}
    while True:
        more = {f for f, (_, c) in calls.items() if f not in exch and c & exch}
        if not more: break
        exch |= more
    out, trail = [], {}   # trail: positions in out after an exchange's read that take a barrier → its level
    V = BlockValues(m)
    rows, dirty, last, lvl = [None, None], [False, False], None, 0   # the value each row holds in this block, rows read since the last barrier, the last exchange's read, its level
    def close():   # the block ends or a function that exchanges runs: the last exchange gets a trailing barrier, and the rows' contents count as unknown after it
        nonlocal rows, dirty, last
        if last is not None: trail[last] = max(trail.get(last, 0), lvl)
        rows, dirty, last = [None, None], [False, False], None
    def em(op, ty, *ops):
        r = m.new_id(); out.append([(3 + len(ops)) << 16 | op, ty, r, *ops]); return r
    for x in m.ins:
        op = x[0] & 0xffff
        if op in (OP_LABEL, OP_FUNCTION_END) or (op == OP_FUNCTION_CALL and x[3] in exch): close()
        V.see(x)
        if op != OP_GROUP_NON_UNIFORM_SHUFFLE or id(x) not in want: out.append(x); continue
        key = V(x[4])   # (a value number: the same in two shuffles of this block only when every lane's value is the same)
        lvl = uni[id(x)]
        row = next((r for r in (0, 1) if rows[r] == key), None)
        sg = em(OP_IMUL, u32, em(OP_LOAD, u32, sgid), em(OP_LOAD, u32, sgsz))
        if row is None:   # store into a row nothing has read since the last barrier
            clean = [r for r in (0, 1) if not dirty[r]]
            if not clean: trail[last] = max(trail.get(last, 0), lvl); clean = [0, 1]
            row = next((r for r in clean if rows[r] is None), clean[0])
            base = sg if row == 0 else em(OP_IADD, u32, sg, row_off[1])
            v = x[4] if x[1] == u32 else em(OP_BITCAST, u32, x[4])
            out.append([3 << 16 | OP_STORE, em(OP_ACCESS_CHAIN, p_u, xs, em(OP_IADD, u32, base, em(OP_LOAD, u32, sgl))), v])
            out.append(list(barriers[lvl]))
            rows[row] = key; dirty = [False, False]   # the barrier orders every earlier read
        else: base = sg if row == 0 else em(OP_IADD, u32, sg, row_off[1])
        dirty[row] = True
        r = em(OP_LOAD, u32, em(OP_ACCESS_CHAIN, p_u, xs, em(OP_IADD, u32, base, x[5])))
        out.append([4 << 16 | (OP_COPY_OBJECT if x[1] == u32 else OP_BITCAST), x[1], x[2], r])
        last = len(out)
    for k in sorted(trail, reverse=True): out.insert(k, list(barriers[trail[k]]))
    m.ins = out; m.index()
    return 8 * words


HMMA_NAME = 'dmsh_hmma16816_f16'
OP_MEMORY_BARRIER, OP_COMPOSITE_CONSTRUCT, OP_TYPE_FUNCTION_ = 225, 80, 33
GLSL_FMA, GLSL_PACK_HALF_2X16, GLSL_UNPACK_HALF_2X16 = 50, 58, 62
NO_RESULT_OPS = {OP_STORE, OP_CONTROL_BARRIER, OP_MEMORY_BARRIER, OP_RETURN, OP_RETURN_VALUE, 246, 247, 249, 250, 251, 252, OP_FUNCTION_END}


def hmma_helper(m):
    """The translator's HMMA.16816 helper (HelperFunctionManager.GenerateHmma16816F16) when it has the translator's shape: 11 pointer arguments, one block, 8 + 64 accesses
    of one Workgroup array of u32 used by nothing else, two subgroup barriers → {fid, i32, u32, scratch, barrier}, else None"""
    fid = functions_named(m).get(HMMA_NAME)
    if fid is None: return None
    a, e = m.function_range(fid)
    i32 = m.ins[a][1]
    if m.int_type(i32) != (32, 1): return None
    params = [x for x in m.ins[a + 1:e] if x[0] & 0xffff == OP_FUNCTION_PARAMETER]
    if len(params) != 11 or any(m.types.get(p[1], [0, 0, 0, 0])[2:4] != [SC_FUNCTION, i32] for p in params): return None
    body = m.ins[a + 1 + len(params):e]
    if sum(1 for x in body if x[0] & 0xffff == OP_LABEL) != 1: return None
    chains = [x for x in body if x[0] & 0xffff in (OP_ACCESS_CHAIN, OP_IN_BOUNDS_ACCESS_CHAIN)]
    if len(chains) != 8 + 64 or len({x[3] for x in chains}) != 1: return None
    scratch = chains[0][3]; pwu = chains[0][1]
    if m.vars.get(scratch, (0, 0))[1] != SC_WORKGROUP or m.types.get(pwu, [0, 0, 0])[2] != SC_WORKGROUP: return None
    u32 = m.pointee(pwu)[1]; arr = m.pointee(m.vars[scratch][0])[1]
    if m.int_type(u32) != (32, 0) or m.op(arr) != OP_TYPE_ARRAY or m.types[arr][2] != u32 or m.consts[m.types[arr][3]][1][0] % 4: return None
    if any(scratch in x[1:] for k, x in enumerate(m.ins) if not (a <= k <= e) and not (x[0] & 0xffff in (OP_NAME, OP_DECORATE, OP_VARIABLE) or 19 <= x[0] & 0xffff <= 52)):
        return None   # the scratch array is the helper's alone
    groups, cur = [], None   # runs of barrier instructions: two equal ones (the translator's subgroupBarrier, or a memory barrier and an execution barrier)
    for x in body:
        if x[0] & 0xffff in (OP_CONTROL_BARRIER, OP_MEMORY_BARRIER):
            if cur is None: cur = []; groups.append(cur)
            cur.append(list(x))
        else: cur = None
    if len(groups) != 2 or groups[0] != groups[1]: return None
    return {'fid': fid, 'i32': i32, 'u32': u32, 'scratch': scratch, 'barrier': groups[0]}


HMMA_KEEP = 3   # gathers (one A or B fragment pair as f32 rows: 32 registers a lane) a block keeps for later calls; see hmma_lds


def hmma_next_uses(m, a, e, fid):
    """For each call of the helper fid in m.ins[a:e + 1], in order: the index of the next call in its block that takes the same A fragments, and of the next one that
    takes the same B (None: none). The value numbers are hmma_lds's own: the same walk, with each call's D output stored as a value of its own"""
    V, seq, blk = BlockValues(m), [], 0
    for x in m.ins[a:e + 1]:
        op = x[0] & 0xffff
        if op == OP_LABEL: blk += 1
        if not (op == OP_FUNCTION_CALL and x[3] == fid): V.see(x); continue
        args = x[4:15]; key = [V.key_of_var(p) for p in args[:10]]
        seq.append(((blk, 'A', *key[:6]), (blk, 'B', *key[:2], *key[6:8])))
        V.see([3 << 16 | OP_STORE, args[10], ('hmma_d', len(seq))])   # (a value no other one numbers as)
    nxt, seen = [None] * len(seq), {}
    for i in range(len(seq) - 1, -1, -1):
        nxt[i] = tuple(seen.get(q) for q in seq[i])
        for q in seq[i]: seen[q] = i
    return nxt


def hmma_lds(m, keep=HMMA_KEEP):
    """Every call of the translator's HMMA.16816 helper (f16 sources and accumulator) replaced at its call site, with the gathers of A and B shared by the calls of a block
    that take the same fragments. The translator's body stores the lane's 8 fragment words into its warp's 256-word block of the scratch array, then reads 64 words one by one
    (both rows of A, both columns of B, for each output) and converts each half: 240 calls in agl's upscaler network on Donkey Kong Bananza, 35 ms a dispatch on the Adreno
    840 with Qualcomm's driver, 29 ms on Turnip (with its shuffles). Here the block is uvec4 rows: A row-major (16 rows of 8 words) and B transposed (8 rows), each row's k
    words in the order (k-word t, t + 4) for t = 0..3 so a lane's two words of a row are adjacent; C stays in the lane, which is the only one to need it. A gather is the
    stores, a subgroup barrier, 8 uvec4 reads (the lane's two rows of A and two columns of B, converted to f32 once), a barrier; a call whose A (or B) fragments are those of
    an earlier call in the block (the same value numbers, BlockValues) reuses its rows: agl's network multiplies two A tiles by two B tiles, so 8 calls gather 4 A and 6 B.
    The arithmetic is the translator's (f32 FMAs from C over k in order, one rounding to f16), so D is bit for bit the same. 8.0 ms instead of 35 on Qualcomm's driver,
    10.7 ms instead of 29 on Turnip (with shuffle_lds; 13 ms with the translator's body). The helper function is removed.
    A block keeps at most `keep` gathers for later calls (None: every one): the call's own two and, of the others, those whose next use in the block comes soonest
    (hmma_next_uses); a dropped one is gathered again when a call needs it (the fragments are still in the lane's registers, so that is the stores, reads and conversions
    again, the same bits). Keeping every one held up to 1,056 f32 a lane across thousands of instructions in Zelda: Ocarina of Time's straight-line NDVE and NDSR networks
    (the Adreno has 192 registers a fiber), so the drivers spilled them: NDVE d15370a382630d4e (768 calls) had 22.6 KB of scratch a lane on Qualcomm 891.11 and 12,441
    spill stores on Turnip V38; with 3 none and 781. Three is the best of 2, 3, 4 and 6 by the drivers' statistics; agl's NDSR programs run 2.4-5x faster with it on 891.11.
    → number of calls lowered (0: no helper of the translator's shape; the module is then unchanged)"""
    assert keep is None or keep >= 2   # (a call's own two)
    h = hmma_helper(m)
    if h is None: return 0
    fid, i32, u32, scratch = h['fid'], h['i32'], h['u32'], h['scratch']
    glsl = ensure_glsl(m)
    f32 = m.add_type(OP_TYPE_FLOAT, 32); v2f = m.add_type(OP_TYPE_VECTOR, f32, 2); uv4 = m.add_type(OP_TYPE_VECTOR, u32, 4)
    n = m.consts[m.types[m.pointee(m.vars[scratch][0])[1]][3]][1][0]
    arr4 = m.add_type(OP_TYPE_ARRAY, uv4, m.add_const(u32, n // 4))
    p_arr4 = m.add_type(OP_TYPE_POINTER, SC_WORKGROUP, arr4); p_uv4 = m.add_type(OP_TYPE_POINTER, SC_WORKGROUP, uv4); p_u = m.add_type(OP_TYPE_POINTER, SC_WORKGROUP, u32)
    k = next(k for k, x in enumerate(m.ins) if x[0] & 0xffff == OP_VARIABLE and x[2] == scratch)
    x = m.ins.pop(k); x[1] = p_arr4; m._insert_decl(x)   # the scratch array as uvec4s, declared after its new type
    CI = {v: m.add_const(i32, v) for v in (1, 2, 3, 8, 32)}
    CU = {v: m.add_const(u32, v) for v in (0, 1)}
    m.index()
    calls = 0
    for f in [x[2] for x in m.ins if x[0] & 0xffff == OP_FUNCTION and x[2] != fid]:
        a, e = m.function_range(f)
        nxt = hmma_next_uses(m, a, e, fid) if keep is not None else None
        out = []; V = BlockValues(m); cache = {}; due = {}; ci = -1   # due: a kept gather's next use (call index in the function)
        def em(op, ty, *ops):
            r = m.new_id(); out.append([(3 + len(ops)) << 16 | op, ty, r, *ops]); return r
        def I(op, p, q): return em(op, i32, p, q)
        for x in m.ins[a:e + 1]:
            op = x[0] & 0xffff
            if op == OP_LABEL: cache = {}
            if not (op == OP_FUNCTION_CALL and x[3] == fid): V.see(x); out.append(x); continue
            # [OpFunctionCall, i32, result, fid, lane, base, a0..a3, b0, b1, c0, c1, d1 (out)]
            args = x[4:15]
            key = [V.key_of_var(p) for p in args[:10]]
            val = [em(OP_LOAD, i32, p) for p in args[:10]]
            lane, bse = val[0], val[1]
            g = I(OP_SHR_LOGICAL, lane, CI[2]); t = I(OP_BITWISE_AND, lane, CI[3])
            kA = ('A', *key[:6]); kB = ('B', *key[:2], *key[6:8])
            need = [q for q in (kA, kB) if q not in cache]
            ci += 1
            if nxt is not None:   # the kept gathers: this call's, and of the others the ones used soonest
                for q, n in zip((kA, kB), nxt[ci]): due[q] = float('inf') if n is None else n
                for q in sorted((q for q in cache if q not in (kA, kB)), key=lambda q: due[q])[max(0, keep - 2):]: del cache[q]
            if need:
                b4 = I(OP_SHR_LOGICAL, bse, CI[2])   # the warp's block in uvec4s: A rows at 2 r, B rows at 32 + 2 n
                vi = I(OP_SHR_LOGICAL, t, CI[1]); c0 = em(OP_BITCAST, u32, I(OP_SHL_LOGICAL, I(OP_BITWISE_AND, t, CI[1]), CI[1])); c1 = em(OP_IADD, u32, c0, CU[1])
                rowA = lambda r: I(OP_IADD, b4, I(OP_SHL_LOGICAL, r, CI[1]))
                rowB = lambda c: I(OP_IADD, b4, I(OP_IADD, CI[32], I(OP_SHL_LOGICAL, c, CI[1])))
                def st(row, w0, w1):   # the lane's k-words t and t + 4 of a row: components 2 (t & 1) and + 1 of its uvec4 t / 2
                    v4 = I(OP_IADD, row, vi)
                    for c, w in ((c0, w0), (c1, w1)): out.append([3 << 16 | OP_STORE, em(OP_ACCESS_CHAIN, p_u, scratch, v4, c), em(OP_BITCAST, u32, w)])
                g8 = I(OP_IADD, g, CI[8])
                if kA in need: st(rowA(g), val[2], val[4]); st(rowA(g8), val[3], val[5])
                if kB in need: st(rowB(g), val[6], val[7])
                out.extend(list(b) for b in h['barrier'])
                def ld_row(r0):   # a row's 8 words, read as two uvec4, converted to vec2 (lo, hi halves) in k order
                    w = []
                    for p in range(2):
                        v4 = em(OP_LOAD, uv4, em(OP_ACCESS_CHAIN, p_uv4, scratch, I(OP_IADD, r0, CI[1]) if p else r0))
                        w += [em(OP_COMPOSITE_EXTRACT, u32, v4, c) for c in range(4)]
                    return [em(OP_EXT_INST, v2f, glsl, GLSL_UNPACK_HALF_2X16, w[2 * (kw % 4) + kw // 4]) for kw in range(8)]
                if kA in need: cache[kA] = [ld_row(rowA(g)), ld_row(rowA(g8))]
                if kB in need:
                    t2 = I(OP_SHL_LOGICAL, t, CI[1]); cache[kB] = [ld_row(rowB(t2)), ld_row(rowB(I(OP_IADD, t2, CI[1])))]
                out.extend(list(b) for b in h['barrier'])
            A, B = cache[kA], cache[kB]
            d = []
            for q in range(2):   # D rows g, g + 8: the translator's order, C then k = 0..15 per output
                cv = em(OP_EXT_INST, v2f, glsl, GLSL_UNPACK_HALF_2X16, em(OP_BITCAST, u32, val[8 + q]))
                acc = [em(OP_COMPOSITE_EXTRACT, f32, cv, 0), em(OP_COMPOSITE_EXTRACT, f32, cv, 1)]
                for j in range(2):
                    for kw in range(8):
                        for hh in range(2):
                            acc[j] = em(OP_EXT_INST, f32, glsl, GLSL_FMA, em(OP_COMPOSITE_EXTRACT, f32, A[q][kw], hh), em(OP_COMPOSITE_EXTRACT, f32, B[j][kw], hh), acc[j])
                d.append(em(OP_BITCAST, i32, em(OP_EXT_INST, u32, glsl, GLSL_PACK_HALF_2X16, em(OP_COMPOSITE_CONSTRUCT, v2f, *acc))))
            st_out = [3 << 16 | OP_STORE, args[10], d[1]]
            out.append(st_out); V.see(st_out)
            out.append([4 << 16 | OP_COPY_OBJECT, i32, x[2], d[0]])
            calls += 1
        m.ins[a:e + 1] = out
    a, e = m.function_range(fid)   # the helper, no longer called
    gone = {y[2] for y in m.ins[a:e + 1] if len(y) > 2 and (y[0] & 0xffff) not in NO_RESULT_OPS} | {y[1] for y in m.ins[a:e + 1] if y[0] & 0xffff == OP_LABEL}
    del m.ins[a:e + 1]
    m.ins = [y for y in m.ins if not (y[0] & 0xffff in (OP_NAME, OP_DECORATE) and y[1] in gone)]
    m.index()
    return calls


# ---- raw global memory (Ryujinx GlobalToStorage.cs TryGenerateRawStorageOp; dmsh_abi.h DMSH_GMEM_MAP_*): the helpers' temporaries as values, the pool table search as one
# loop, and load calls read through the pool entry kept last. Adapted from Banana Native's promote_locals, loop_pool_search and cache_raw_loads (eden/v0.3.11) to the
# helper this translator emits: a 12-step search over the 4,096-entry table, no chunk hint, no sink word, the hash-set write log. The search runs 13 steps here, over
# the Android host's 8,192-entry table (vka.h VKA_GMEM_MAP_ENTRIES; the Mac host's stays dmsh_abi.h's 4,096): Ocarina of Time's Hyrule Field places more than 4,095
# segments, and the translator's 12 steps never reach an entry past 4,095, whose reads went to no pool and read 0. On a table of at most 4,095 entries the 13 steps
# find what the 12 do (the entries past the last are all ones, never at or below an address). Otherwise nothing here changes what a helper reads or writes; a module
# without a raw helper is left byte for byte as it was (raw_global_memory)
OP_VECTOR_INSERT_DYNAMIC, OP_VECTOR_SHUFFLE, OP_CONVERT_U_TO_PTR, OP_INOT_EQUAL, OP_ULESS_THAN, OP_ULESS_THAN_EQUAL = 78, 79, 120, 171, 176, 178
OP_LOGICAL_OR, OP_LOGICAL_AND, OP_LOOP_MERGE, OP_BRANCH, OP_SWITCH = 166, 167, 246, 249, 251
SC_PHYSICAL_STORAGE_BUFFER, CAP_PHYSICAL_STORAGE_BUFFER, LOOP_DONT_UNROLL = 5349, 5347, 0x2
XL_GMEM_MAP_LOG2 = 12   # the translator's search: GlobalToStorage.GmemMapLog2, dmsh_abi.h DMSH_GMEM_MAP_ENTRIES (1 << 12, the Mac host's table)
GMEM_MAP_LOG2, GMEM_MAP_ENTRY_WORDS = 13, 8   # the Android host's table: vka.h VKA_GMEM_MAP_ENTRIES (1 << 13); dmsh_abi.h DMSH_GMEM_MAP_ENTRY / 4 (GmemMapEntryWords)
GMEM_RUN_WORDS = 4   # the most words of one run cache_raw_loads reads at once (the translator splits a 128-bit global load into four 32-bit raw loads)
GMEM_CACHE_MIN_CALLS = 4   # a module with fewer raw load calls keeps its helper (with the search as a loop): its few inlined helpers cost little

# Function-body instructions by where their operands are ids of values or pointers (value_operands): the rest of their words are a type, the result, a label or a literal
_OPS_NONE = {0, 1, 8, 317, OP_FUNCTION, OP_FUNCTION_PARAMETER, OP_FUNCTION_END, OP_VARIABLE, OP_LABEL, OP_LOOP_MERGE, OP_SELECTION_MERGE, OP_BRANCH, OP_KILL, OP_RETURN, 255,
             OP_EMIT_VERTEX, 219, OP_TERMINATE_INVOCATION, OP_DEMOTE_TO_HELPER, 5364, 5365}
_OPS_FROM_1 = {OP_CONTROL_BARRIER, OP_MEMORY_BARRIER, 228, OP_EMIT_STREAM_VERTEX, 221, 5294, 5295}   # no result, every operand an id: barriers, OpAtomicStore, stream and mesh emits
_OPS_FROM_3 = ({OP_FUNCTION_CALL, OP_IMAGE_TEXEL_POINTER, OP_ACCESS_CHAIN, OP_IN_BOUNDS_ACCESS_CHAIN, OP_PTR_ACCESS_CHAIN, 70, 77, OP_VECTOR_INSERT_DYNAMIC, OP_COMPOSITE_CONSTRUCT,
                OP_COPY_OBJECT, 84, 86, OP_CONVERT_U_TO_PTR, OP_BITCAST, 227, OP_PHI, 365, 366} | set(range(100, 108)) | set(range(109, 118)) | set(range(126, 153))
               | set(range(154, 158)) | set(range(164, 192)) | set(range(194, 206)) | set(range(207, 216)) | set(range(229, 243)) | set(range(333, 342)) | set(range(343, 349)))
_OPS_IMAGE_MASK = {87: 5, 88: 5, 91: 5, 92: 5, 95: 5, 98: 5, 89: 6, 90: 6, 93: 6, 94: 6, 96: 6, 97: 6, 99: 4}   # image sample / fetch / gather / read / write: the image operands mask
_OPS_GROUP_LITERAL = {342} | set(range(349, 365))   # OpGroupNonUniformBallotBitCount and the arithmetic group operations: word 4 is the GroupOperation literal


def value_operands(x):
    """The positions in a function-body instruction of the operands that are ids of values or pointers (types, results, labels and literals left out), so an id is
    replaced only where it is an id: a literal (an image operands mask, a component index, an alignment) may equal one. None for an opcode this table does not know;
    the caller then leaves the function as it is"""
    op, n = x[0] & 0xffff, len(x)
    if op in _OPS_FROM_3: return range(3, n)
    if op == OP_LOAD: return (3,)
    if op in (OP_STORE, 63): return (1, 2)   # (63: OpCopyMemory; memory operands follow)
    if op in _OPS_NONE: return ()
    if op in (OP_BRANCH_CONDITIONAL, OP_SWITCH, OP_RETURN_VALUE): return (1,)
    if op == OP_EXT_INST: return range(5, n)
    if op in (OP_COMPOSITE_EXTRACT, 68): return (3,)   # (68: OpArrayLength)
    if op in (OP_COMPOSITE_INSERT, OP_VECTOR_SHUFFLE): return (3, 4)
    if op in _OPS_FROM_1: return range(1, n)
    if op in _OPS_IMAGE_MASK: return [p for p in range(1 if op == OP_IMAGE_WRITE else 3, n) if p != _OPS_IMAGE_MASK[op]]
    if op in _OPS_GROUP_LITERAL: return [p for p in range(3, n) if p != 4]
    return None


def _known_operands(x):   # value_operands of an instruction the caller has already found it knows
    pos = value_operands(x)
    if pos is None: raise ValueError(f'opcode {x[0] & 0xffff}: value_operands does not know it')
    return pos


def raw_helpers(m):
    """The GlobalToStorage raw helpers of a module: its non-entry functions that make a physical pointer (OpConvertUToPtr) → [function id]"""
    if CAP_PHYSICAL_STORAGE_BUFFER not in m.caps: return []
    ent, out, cur = (m.entry_function() if m.entry else None), [], None
    for x in m.ins:
        op = x[0] & 0xffff
        if op == OP_FUNCTION: cur = x[2]
        elif op == OP_CONVERT_U_TO_PTR and cur != ent and cur not in out: out.append(cur)
    return out


def _dominance(blks, preds):
    """A test dominates(a, b) for a function's blocks (blks in order, the first the entry; preds {block: its predecessors}) that answers as the maximal fixed point of
    dom(b) = {b} | the intersection of dom(p) over b's predecessors, with dom(entry) = {entry} and dom(b) = {b} for a block without predecessors: the dominator tree
    (Cooper, Harvey and Kennedy's iteration) of the blocks reachable from those roots, and every block dominating one that no root reaches (a cycle entered only from
    itself). Memory O(blocks). Banana Native's (eden/v0.3.11 vk_android_spv.py _dominance)"""
    roots = [blks[0]] + [b for b in blks[1:] if not preds[b]]
    succs = {b: [] for b in blks}
    for b in blks[1:]:
        for p in preds[b]: succs[p].append(b)
    post, seen = [], set(roots)
    for r in roots:   # postorder, iteratively (a module has tens of thousands of blocks)
        stack = [(r, iter(succs[r]))]
        while stack:
            b, it = stack[-1]
            for s in it:
                if s not in seen: seen.add(s); stack.append((s, iter(succs[s]))); break
            else: post.append(b); stack.pop()
    num = {b: i for i, b in enumerate(post)}   # postorder number; the virtual root above every root is len(post)
    top, rootset = len(post), set(roots)
    order = [b for b in reversed(post) if b not in rootset]
    num_idom = {top: top}
    for r in roots: num_idom[num[r]] = top
    def meet(a, b):
        while a != b:
            while a < b: a = num_idom[a]
            while b < a: b = num_idom[b]
        return a
    chg = True
    while chg:
        chg = False
        for b in order:
            nb = num[b]; new = None
            for p in preds[b]:
                np_ = num.get(p)
                if np_ is None or np_ not in num_idom: continue   # a predecessor no root reaches, or not reached yet
                new = np_ if new is None else meet(np_, new)
            if new is not None and num_idom.get(nb) != new: num_idom[nb] = new; chg = True
    kids = collections.defaultdict(list)
    for n, d in num_idom.items():
        if n != top: kids[d].append(n)
    pre, out_, t = {}, {}, 0
    stack = [(top, False)]
    while stack:   # entry and exit times in the dominator tree
        n, done = stack.pop()
        if done: out_[n] = t; t += 1; continue
        pre[n] = t; t += 1; stack.append((n, True)); stack.extend((k, False) for k in kids[n])
    def dominates(a, b):
        nb = num.get(b)
        if nb is None: return True   # no root reaches b: every block is in its set
        na = num.get(a)
        if na is None: return False
        return pre[na] <= pre[nb] and out_[nb] <= out_[na]
    return dominates


def _promote_body(m, body):
    """One function's instructions with its single-store Function variables replaced by the stored values (promote_locals) → (the new instructions, the variables
    removed); None when an instruction is not one value_operands knows (the function is then left as it is). body's instructions are changed in place, and only
    when the function is promoted"""
    blks = [x[1] for x in body if x[0] & 0xffff == OP_LABEL]
    fvars = {x[2] for x in body if x[0] & 0xffff == OP_VARIABLE and len(x) == 4 and x[3] == SC_FUNCTION and x[2] not in m.decos}
    bools = {x[2]: True for x in body if x[0] & 0xffff == OP_VARIABLE and x[2] in fvars and m.op(m.pointee(x[1])[1]) == OP_TYPE_BOOL}
    if not fvars or not blks: return body, set()
    preds = {b: set() for b in blks}
    bad, stores, loads, blk = set(), {}, {}, None
    for idx, x in enumerate(body):
        op = x[0] & 0xffff
        if op == OP_LABEL: blk = x[1]; continue
        if op == OP_BRANCH: preds[x[1]].add(blk); continue
        if op == OP_BRANCH_CONDITIONAL: preds[x[2]].add(blk); preds[x[3]].add(blk)
        elif op == OP_SWITCH:
            preds[x[2]].add(blk)
            for t in x[4::2]: preds[t].add(blk)
        elif op == OP_STORE and len(x) == 3 and x[1] in fvars and x[2] not in fvars:
            if x[1] in stores: bad.add(x[1])
            else: stores[x[1]] = (blk, idx, x[2])
            continue
        elif op == OP_LOAD and len(x) == 4 and x[3] in fvars:
            if x[2] in m.decos: bad.add(x[3])   # (a decorated load keeps its instruction)
            loads.setdefault(x[3], []).append((blk, idx, x[2]))
            continue
        pos = value_operands(x)
        if pos is None: return None
        for p in pos:
            if x[p] in fvars: bad.add(x[p])   # any other use (an access chain, a call's argument, a load or store with memory operands): the variable stays
    dominates = _dominance(blks, preds)
    good, remap = set(), {}
    for v in fvars - bad:
        ls = loads.get(v, [])
        if v not in stores:
            if not ls: good.add(v)   # never read or written
            continue
        sblk, sidx, val = stores[v]
        # A bool is promoted only when it is read in its store's own block. Qualcomm's 891.14 refused every compute pipeline that kept many bool values alive across
        # blocks (VK_ERROR_UNKNOWN: Ocarina of Time's d731a68214175cbc and 83df46a0b1b379b4 lost their dispatches from DMSH_VK_CHAIN 96979a7c89ff on; found
        # 2026-11-12 by promoting one class of variable at a time on the phone: ints, floats and same-block bools compile, bools read in other blocks do not). A bool
        # left in its variable costs a load where it is read, as before these passes
        if bools.get(v) and any(lblk != sblk for lblk, _, _ in ls): continue
        if all(dominates(sblk, lblk) and (lblk != sblk or lidx > sidx) for lblk, lidx, _ in ls):
            good.add(v)
            for _, _, lres in ls: remap[lres] = val
    if not good: return body, set()
    for k in list(remap):
        v = remap[k]
        while v in remap: v = remap[v]
        remap[k] = v
    out = []
    for x in body:
        op = x[0] & 0xffff
        if op == OP_VARIABLE and x[2] in good: continue
        if op == OP_STORE and len(x) == 3 and x[1] in good: continue
        if op == OP_LOAD and len(x) == 4 and x[3] in good: continue
        if remap:
            for p in _known_operands(x):
                if x[p] in remap: x[p] = remap[x[p]]
        out.append(x)
    return out, good


def promote_locals(m):
    """Function variables stored once (or never used), whose store dominates every load of them, replaced by the stored value: the translator keeps every
    intermediate in a Function variable (a raw load helper: 164 variables, 164 stores and 230 loads of its 893 instructions), which hides the helper's values from
    the passes below and leaves the driver thousands of variables to clone at each inlined call. Banana Native's promote_locals (eden/v0.3.11) without its helper
    cuts (the log's probes and the inPool branch stay: this ABI has no sink word, and its log is the hash set), and with ids replaced only at id operands
    (value_operands). A variable with another use (an access chain, a call's argument, memory operands) or a decoration stays; so does one read on a path its
    store is not on. → (variables removed, functions left as they were for an instruction value_operands does not know)"""
    m.index()
    gone, skipped = set(), 0
    for f in [x[2] for x in m.ins if x[0] & 0xffff == OP_FUNCTION]:
        a, e = m.function_range(f)
        r = _promote_body(m, m.ins[a:e + 1])
        if r is None: skipped += 1; continue
        if r[1]: m.ins[a:e + 1] = r[0]; gone |= r[1]
    if gone: m.ins = [y for y in m.ins if not (y[0] & 0xffff in (OP_NAME, OP_DECORATE) and y[1] in gone)]
    m.index()
    return len(gone), skipped


def value_params(m, f):
    """Function f's Function-pointer parameters that it only loads, passed by value (the translator passes every helper argument as a pointer to a temporary of the
    caller's): each call loads the temporary before the call, f reads the parameter itself. The same value: f cannot write the caller's temporary but through a
    pointer parameter, and f is rewritten only when every pointer argument of every call of it is a Function variable of its own (no parameter names another's
    variable). → the number of parameters changed (0: f is left as it is)"""
    m.index()
    a, e = m.function_range(f)
    body = m.ins[a:e + 1]
    params, k = [], 1
    while body[k][0] & 0xffff == OP_FUNCTION_PARAMETER: params.append(body[k]); k += 1
    is_ptr = [m.op(p[1]) == OP_TYPE_POINTER for p in params]
    cand = {p[2] for p, ptr in zip(params, is_ptr) if ptr and m.types[p[1]][2] == SC_FUNCTION}
    for x in body[k:]:
        if not cand: return 0
        if x[0] & 0xffff == OP_LOAD and len(x) == 4 and x[3] in cand:
            if x[2] in m.decos: cand.discard(x[3])
            continue
        pos = value_operands(x)
        if pos is None: return 0
        for p in pos: cand.discard(x[p])
    if not cand: return 0
    for x in m.ins:
        if x[0] & 0xffff == OP_FUNCTION_CALL and x[3] == f:
            args = [x[4 + i] for i, ptr in enumerate(is_ptr) if ptr]
            if len(x) != 4 + len(params) or len(set(args)) != len(args) or any(m.vars.get(v, (0, None))[1] != SC_FUNCTION for v in args): return 0
    by_value = {i: m.types[p[1]][3] for i, p in enumerate(params) if p[2] in cand}
    remap, out = {}, []
    for x in body:
        op = x[0] & 0xffff
        if op == OP_FUNCTION_PARAMETER:
            if x[2] in cand: x[1] = m.types[x[1]][3]
        elif op == OP_LOAD and len(x) == 4 and x[3] in cand: remap[x[2]] = x[3]; continue
        elif remap:
            for p in _known_operands(x):
                if x[p] in remap: x[p] = remap[x[p]]
        out.append(x)
    m.ins[a:e + 1] = out
    out[0][4] = m.add_type(OP_TYPE_FUNCTION_, out[0][1], *[x[1] for x in out[1:1 + len(params)]])   # (declared before the functions: positions move)
    new = []
    for x in m.ins:
        if x[0] & 0xffff == OP_FUNCTION_CALL and x[3] == f:
            for i, vty in by_value.items():
                r = m.new_id(); new.append([4 << 16 | OP_LOAD, vty, r, x[4 + i]]); x[4 + i] = r
        new.append(x)
    m.ins = [y for y in new if not (y[0] & 0xffff in (OP_NAME, OP_DECORATE) and y[1] in remap)]
    m.index()
    return len(by_value)


_SEARCH_OPS = {OP_IADD, OP_IMUL, OP_ACCESS_CHAIN, OP_LOAD, OP_BITCAST, OP_COPY_OBJECT, OP_ULESS_THAN, OP_ULESS_THAN_EQUAL, OP_IEQUAL, OP_LOGICAL_AND, OP_LOGICAL_OR,
               OP_BITWISE_AND, OP_BITWISE_OR, OP_SELECT}   # what a step of the search is made of: no write, no call, no branch


def loop_pool_search(m, f):
    """The pool table search of raw helper f (after value_params and promote_locals: n steps in one block, step k taking entry index + 2^(n-k) when its start is at
    or below the address, each OpSelect's false operand the select before it and the first one's the constant 0) made one loop of n iterations with LoopControl
    DontUnroll: one step's instructions, the index and the step two OpPhi of the loop's header (no variable: the driver inlines the helper at every call and would
    clone it there). The n unrolled steps of two table reads each were most of what the driver compiled: a mesh shader of Ocarina of Time calls an 893-instruction
    helper 506 times.
    Done only when every step is the second step's instructions with its own results, its index before and its constant in their places (compared operand by
    operand; the first step with the constant 0 as its index before), the steps follow each other, hold nothing but arithmetic, comparisons and reads through a
    pointer the step made, and nothing outside them uses a step's value but the last index. The loop then runs the same instructions on the same values in the same
    order: iteration k has the index of step k - 1 and the step first >> (k - 1). The translator's search (n = XL_GMEM_MAP_LOG2) becomes a loop of GMEM_MAP_LOG2
    iterations from 2^(GMEM_MAP_LOG2-1): the search over the Android table, which the same steps make; on a table of at most 2^n - 1 entries its first steps never
    take a candidate (their entries start at ~0) and the index after them is 0, as before the translator's first step. → the loop's iterations (0: not this shape;
    f is left as it is)"""
    a, e = m.function_range(f)
    body = m.ins[a:e + 1]
    at = {x[2]: k for k, x in enumerate(body) if len(x) > 2 and (x[0] & 0xffff) not in NO_RESULT_OPS and x[0] & 0xffff != OP_LABEL}
    def cint(i):
        c = m.consts.get(i)
        return c[1][0] if c and len(c[1]) == 1 and m.int_type(c[0]) else None
    def step_of(s, prev):   # (index of its IAdd, the step) when s = Select(c, prev + step, prev)
        if s[0] & 0xffff != OP_SELECT or len(s) != 6 or s[5] != prev or s[4] not in at: return None
        t = body[at[s[4]]]
        if t[0] & 0xffff != OP_IADD or t[3] != prev: return None
        c = cint(t[4])
        return None if c is None else (at[s[4]], c)
    chain = None
    for k, s in enumerate(body):
        if s[0] & 0xffff != OP_SELECT or len(s) != 6 or cint(s[5]) != 0: continue
        st = step_of(s, s[5])
        if st is None: continue
        ch = [(st[0], k, st[1])]
        while True:
            nxt = next((j for j in range(ch[-1][1] + 1, len(body)) if body[j][0] & 0xffff == OP_SELECT and len(body[j]) == 6 and body[j][5] == body[ch[-1][1]][2]), None)
            if nxt is None: break
            st = step_of(body[nxt], body[ch[-1][1]][2])
            if st is None: break
            ch.append((st[0], nxt, st[1]))
        if len(ch) >= 2: chain = ch; break
    if chain is None: return 0
    n, first = len(chain), chain[0][2]
    if first != 1 << (n - 1) or [c[2] for c in chain] != [first >> k for k in range(n)]: return 0
    if any(chain[k + 1][0] != chain[k][1] + 1 for k in range(n - 1)): return 0   # the steps follow each other
    lo_k, hi_k = chain[0][0], chain[-1][1]
    steps = [body[i:j + 1] for i, j, _ in chain]
    tpl = steps[1]
    ity = tpl[-1][1]
    if any(len(s) != len(tpl) for s in steps) or (m.int_type(ity) or (0,))[0] != 32 or tpl[0][1] != ity: return 0
    all_defs, tdefs = {x[2] for s in steps for x in s}, {x[2] for x in tpl}
    last = body[hi_k][2]
    prev = [body[chain[0][1]][5]] + [body[c[1]][2] for c in chain[:-1]]   # each step's index before it: the constant 0, then the select before
    cid = [body[c[0]][4] for c in chain]                                  # each step's constant
    if any(m.consts[c][0] != ity for c in cid) or m.consts[prev[0]][0] != ity: return 0
    chains = set()
    for x in tpl:
        op = x[0] & 0xffff
        if op not in _SEARCH_OPS: return 0
        if op == OP_ACCESS_CHAIN: chains.add(x[2])
        if op == OP_LOAD and (len(x) != 4 or x[3] not in chains): return 0   # a read through a pointer this step made
        if any(v in all_defs and v not in tdefs and v != prev[1] for v in x[3:]): return 0   # the step reads only its own values and its index before
    for j, s in enumerate(steps):
        same = dict(zip((x[2] for x in tpl), (y[2] for y in s)))   # the second step's results → this step's
        for i, (x, y) in enumerate(zip(tpl, s)):
            if x[0] != y[0] or x[1] != y[1]: return 0
            for p in range(3, len(x)):
                want = cid[j] if (i, p) == (0, 4) else same[x[p]] if x[p] in same else prev[j] if x[p] == prev[1] else x[p]
                if y[p] != want: return 0
    for k, x in enumerate(body):
        if lo_k <= k <= hi_k: continue
        pos = value_operands(x)
        if pos is None or any(x[p] in all_defs and x[p] != last for p in pos): return 0   # nothing else reads a step's value but the last index
    if n == XL_GMEM_MAP_LOG2: n, first = GMEM_MAP_LOG2, 1 << (GMEM_MAP_LOG2 - 1)   # the Android table's search
    bty = m.add_type(OP_TYPE_BOOL)   # declarations first (they move the function)
    c0, c1, cfirst = m.add_const(ity, 0), m.add_const(ity, 1), m.add_const(ity, first)
    idx, st, stn, more, lbl_h, lbl_b, lbl_c, lbl_m = (m.new_id() for _ in range(8))
    pre = next(body[j][1] for j in range(lo_k, -1, -1) if body[j][0] & 0xffff == OP_LABEL)
    step = [list(x) for x in tpl]
    for i, x in enumerate(step):
        for p in range(3, len(x)):
            if (i, p) == (0, 4): x[p] = st
            elif x[p] == prev[1]: x[p] = idx
    step[-1][2] = last
    loop = [[2 << 16 | OP_BRANCH, lbl_h],
            [2 << 16 | OP_LABEL, lbl_h], [7 << 16 | OP_PHI, ity, idx, c0, pre, last, lbl_c], [7 << 16 | OP_PHI, ity, st, cfirst, pre, stn, lbl_c],
            [4 << 16 | OP_LOOP_MERGE, lbl_m, lbl_c, LOOP_DONT_UNROLL], [2 << 16 | OP_BRANCH, lbl_b],
            [2 << 16 | OP_LABEL, lbl_b], *step, [5 << 16 | OP_SHR_LOGICAL, ity, stn, st, c1], [5 << 16 | OP_INOT_EQUAL, bty, more, stn, c0], [2 << 16 | OP_BRANCH, lbl_c],
            [2 << 16 | OP_LABEL, lbl_c], [4 << 16 | OP_BRANCH_CONDITIONAL, more, lbl_h, lbl_m],
            [2 << 16 | OP_LABEL, lbl_m]]
    a, e = m.function_range(f)
    body = m.ins[a:e + 1]
    for x in body:   # the block's end is now in the loop's merge block
        if x[0] & 0xffff == OP_PHI: x[4::2] = [lbl_m if p == pre else p for p in x[4::2]]
    body[lo_k:hi_k + 1] = loop
    m.ins[a:e + 1] = body
    gone = all_defs - {x[2] for x in step}
    m.ins = [y for y in m.ins if not (y[0] & 0xffff in (OP_NAME, OP_DECORATE) and y[1] in gone)]
    m.index()
    return n


def _raw_load_helper(m, f):
    """Raw helper f's facts when it is the translator's raw load of a 32-bit word (GlobalToStorage.cs GenerateRawAccess, after value_params and promote_locals), read
    by what it computes and not by its looks: every value of the function is numbered by its operation and its operands' numbers (bit casts and copies keep the
    number: they keep the bits), and the branch condition, the physical pointer and the returned values must have the numbers of this reference, built the same way:
        index = 0; for step = 2^(XL_GMEM_MAP_LOG2-1) .. 1: c = index + step; index = start(c) <= address ? c : index   (start(c): words 8c, 8c + 1 of the table)
        in a pool = address < end(index)                                                                                 (words 8 index + 2, + 3)
        in a pool: return the word at the physical address  address + delta(index)  (words + 4, + 5; the carry into the high word);  else: return 0
    with the 64-bit comparisons and the carry written as the translator writes them. So a function that passes reads exactly what cache_raw_loads' function reads.
    Three blocks, nothing but arithmetic, comparisons, table reads and the one access. → {ret, lo, hi (the types), table, tptr, ity, word, pptr, mem}, else None"""
    a, e = m.function_range(f)
    body = m.ins[a:e + 1]
    if len(body) < 8 or body[1][0] & 0xffff != OP_FUNCTION_PARAMETER or body[2][0] & 0xffff != OP_FUNCTION_PARAMETER or body[3][0] & 0xffff != OP_LABEL: return None
    w32 = lambda t: (m.int_type(t) or (0,))[0] == 32
    bits32 = lambda t: w32(t) or (m.op(t) == OP_TYPE_FLOAT and m.types[t][2] == 32)
    rty, plo, phi = body[0][1], body[1], body[2]
    if not (w32(rty) and w32(plo[1]) and w32(phi[1])): return None
    bty = m.find_type(OP_TYPE_BOOL)
    memo = {}
    def N(*k): return None if None in k else memo.setdefault(k, len(memo))
    vn = {plo[2]: N('p', 0), phi[2]: N('p', 1)}
    def V(i):
        if i in vn: return vn[i]
        c = m.consts.get(i)
        return N('c', c[1][0]) if c and len(c[1]) == 1 and w32(c[0]) else None
    labels, rets, ptrs, phys = [], [], {}, {}
    table = tptr = ity = cu = load = merge = branch = None
    last = OP_RETURN_VALUE   # (as after a block: a label comes first)
    for x in body[3:-1]:
        op = x[0] & 0xffff
        if (last in (OP_BRANCH_CONDITIONAL, OP_RETURN_VALUE)) != (op == OP_LABEL): return None   # a block ends with its branch or return, and nothing follows them
        if (last == OP_SELECTION_MERGE) != (op == OP_BRANCH_CONDITIONAL): return None
        last = op
        if op == OP_LABEL: labels.append(x[1])
        elif op in (OP_IADD, OP_IMUL) and w32(x[1]): vn[x[2]] = N(op, V(x[3]), V(x[4]))
        elif op in (OP_ULESS_THAN, OP_ULESS_THAN_EQUAL, OP_IEQUAL, OP_LOGICAL_AND, OP_LOGICAL_OR) and x[1] == bty: vn[x[2]] = N(op, V(x[3]), V(x[4]))
        elif op == OP_SELECT and w32(x[1]): vn[x[2]] = N(op, V(x[3]), V(x[4]), V(x[5]))
        elif op in (OP_BITCAST, OP_COPY_OBJECT) and bits32(x[1]): vn[x[2]] = V(x[3])
        elif op == OP_BITCAST and m.int_type(x[1]) == (64, 0): vn[x[2]] = N('u64', V(x[3]))
        elif op == OP_COMPOSITE_CONSTRUCT and len(x) == 5 and m.op(x[1]) == OP_TYPE_VECTOR and m.types[x[1]][3] == 2 and w32(m.types[x[1]][2]): vn[x[2]] = N('v2', V(x[3]), V(x[4]))
        elif op == OP_ACCESS_CHAIN:
            if len(x) != 6 or m.vars.get(x[3], (0, None))[1] not in (SC_UNIFORM, SC_STORAGE_BUFFER) or m.consts.get(x[4], (0, [1]))[1] != [0] or table not in (None, x[3]): return None
            if tptr not in (None, x[1]) or not w32(m.pointee(x[1])[1]): return None
            table, tptr, ity = x[3], x[1], m.consts[x[4]][0]
            ptrs[x[2]] = V(x[5])
        elif op == OP_LOAD and len(x) == 4 and x[3] in ptrs: vn[x[2]] = N('tw', ptrs[x[3]])
        elif op == OP_LOAD and x[3] in phys and load is None: load = x; vn[x[2]] = N('mem', phys[x[3]])
        elif op == OP_CONVERT_U_TO_PTR and cu is None:
            sc, pt = m.pointee(x[1])
            if sc != SC_PHYSICAL_STORAGE_BUFFER or not w32(pt): return None
            cu = x; phys[x[2]] = N('ptr', V(x[3]))
        elif op == OP_SELECTION_MERGE and merge is None and len(x) == 3: merge = x
        elif op == OP_BRANCH_CONDITIONAL and branch is None and len(x) == 4: branch = x
        elif op == OP_RETURN_VALUE: rets.append((labels[-1], x[1]))
        else: return None
    if len(labels) != 3 or table is None or cu is None or load is None or merge is None or branch is None or last != OP_RETURN_VALUE: return None
    if branch[2:] != labels[1:] or merge[1] != labels[2] or [r[0] for r in rets] != labels[1:]: return None
    lo, hi = N('p', 0), N('p', 1)
    C = lambda v: N('c', v)
    def tw(entry, w): return N('tw', N(OP_IADD, entry, C(w)))
    def below(ah, al, bh, bl, op): return N(OP_LOGICAL_OR, N(OP_ULESS_THAN, ah, bh), N(OP_LOGICAL_AND, N(OP_IEQUAL, ah, bh), N(op, al, bl)))   # (ah:al) < (bh:bl), or <=
    index = C(0)
    for s in range(XL_GMEM_MAP_LOG2 - 1, -1, -1):
        cand = N(OP_IADD, index, C(1 << s)); entry = N(OP_IMUL, cand, C(GMEM_MAP_ENTRY_WORDS))
        index = N(OP_SELECT, below(tw(entry, 1), tw(entry, 0), hi, lo, OP_ULESS_THAN_EQUAL), cand, index)
    found = N(OP_IMUL, index, C(GMEM_MAP_ENTRY_WORDS))
    in_pool = below(hi, lo, tw(found, 3), tw(found, 2), OP_ULESS_THAN)
    host_lo = N(OP_IADD, lo, tw(found, 4))
    host_hi = N(OP_IADD, N(OP_IADD, hi, tw(found, 5)), N(OP_SELECT, N(OP_ULESS_THAN, host_lo, lo), C(1), C(0)))
    word = N('mem', N('ptr', N('u64', N('v2', host_lo, host_hi))))
    if V(branch[1]) != in_pool or vn.get(load[2]) != word or V(rets[0][1]) != word or V(rets[1][1]) != C(0): return None
    return {'ret': rty, 'lo': plo[1], 'hi': phi[1], 'table': table, 'tptr': tptr, 'ity': ity, 'word': m.pointee(cu[1])[1], 'pptr': cu[1], 'mem': load[4:]}


# instructions that may not lie between the calls of one run: they write memory, order memory, end the invocation or call something else
_RUN_BREAKERS = {63, 64, OP_IMAGE_WRITE, 218, 219, 220, 221, OP_CONTROL_BARRIER, OP_MEMORY_BARRIER, OP_KILL, 4416, 4448, 5294, 5295, 5364, 5365, 5380} | set(range(227, 243))


def _store_class(m, defs, p):   # the storage class of the variable a pointer is into (through access chains), or None
    while p in defs and defs[p][0] & 0xffff in (OP_ACCESS_CHAIN, OP_IN_BOUNDS_ACCESS_CHAIN, OP_COPY_OBJECT): p = defs[p][3]
    return m.vars[p][1] if p in m.vars else None


class _Numbers:
    """Value numbers of one function's values for cache_raw_loads' addresses, by BlockValues' rules (a load of a Function variable is the value last stored to it in
    the block, or its (variable, version, block), a version every store, copy and call taking the variable moves; a bit cast or copy is its operand; an OpIAdd is
    its operands' numbers), each number one integer: an id, or a negative number for a load or a sum. Two values with one number hold the same bits; comparing two
    numbers is one comparison whatever the expression's depth (BlockValues' numbers are nested tuples). see(x) for every instruction of the function, in order"""
    def __init__(self): self.tab, self.adds, self.vn, self.fvars, self.fbase, self.ver, self.stored, self.blk = {}, {}, {}, set(), {}, {}, {}, 0
    def __call__(self, i): return self.vn.get(i, i)
    def num(self, *k): return self.tab.setdefault(k, -1 - len(self.tab))
    def bump(self, p):
        b = self.fbase.get(p, p); self.ver[b] = self.ver.get(b, 0) + 1; self.stored.pop(b, None)
    def see(self, m, x):
        op = x[0] & 0xffff
        if op == OP_LABEL: self.stored = {}; self.blk += 1
        elif (op == OP_VARIABLE and x[3] == SC_FUNCTION) or (op == OP_FUNCTION_PARAMETER and m.op(x[1]) == OP_TYPE_POINTER): self.fvars.add(x[2])
        elif op in (OP_ACCESS_CHAIN, OP_IN_BOUNDS_ACCESS_CHAIN) and (x[3] in self.fvars or x[3] in self.fbase): self.fbase[x[2]] = self.fbase.get(x[3], x[3])
        elif op in (OP_STORE, 63, 64) and (x[1] in self.fvars or x[1] in self.fbase):
            self.bump(x[1])
            if op == OP_STORE and x[1] in self.fvars: self.stored[x[1]] = self(x[2])
        elif op == OP_LOAD and x[3] in self.fvars: self.vn[x[2]] = self.stored[x[3]] if x[3] in self.stored else self.num('ld', x[3], self.ver.get(x[3], 0), self.blk)
        elif op in (OP_BITCAST, OP_COPY_OBJECT): self.vn[x[2]] = self(x[3])
        elif op == OP_IADD:
            a, b = self(x[3]), self(x[4])
            self.vn[x[2]] = v = self.num(OP_IADD, a, b); self.adds[v] = (a, b)
        elif op == OP_FUNCTION_CALL:
            for p in x[4:]:
                if p in self.fvars or p in self.fbase: self.bump(p)


def cache_raw_loads(m, helpers):
    """The calls of the raw load helpers (helpers: {function: _raw_load_helper's facts}) replaced by calls of one generated function per helper and run length
    (_cached_load_fn), which reads through the pool table entry of the last access: its start, the end of what it alone answers for and its delta, kept in six
    Function variables of the calling function and passed by pointer. A run is up to GMEM_RUN_WORDS consecutive calls of one helper in one block at one 64-bit
    address + c, c + 4, ... (the translator splits a 128-bit load into four calls and computes each high word with its carry), with nothing between them that writes
    or orders memory, ends the invocation or calls anything; its words are read by one call at the first one's place. A run inside the kept entry reads no table
    word and takes one branch; any other looks each word up as the helper does and keeps the entry it finds. The helper's 12-step search ran at every call:
    Ocarina of Time's mesh shader 17c8ab6419068d4b has 506 of them, each two table reads a step.
    The cache is Function variables, not Private ones (Banana Native's are Private): Qualcomm's 891.x drivers mixed Private temporaries between invocations in the
    mesh fallback (vk_android_mesh.py _localize_generated). It starts empty in each calling function (start ~0, end 0: no address is in it), so a function called
    again looks its first address up again. What is kept is a table entry, never a word read: a store between two loads of one address is read back as before.
    → (calls replaced, {run length: runs}); (0, {}) when the module has fewer than GMEM_CACHE_MIN_CALLS such calls, and it is then unchanged"""
    if not helpers: return 0, {}
    m.index()
    fns = [x[2] for x in m.ins if x[0] & 0xffff == OP_FUNCTION]
    c32 = lambda i: m.consts[i][1][0] if i > 0 and i in m.consts and len(m.consts[i][1]) == 1 and (m.int_type(m.consts[i][0]) or (0,))[0] == 32 else None
    runs = []   # (function, [(index in its body, the call, its address)])
    for f in fns:
        if f in helpers: continue
        a, e = m.function_range(f)
        body = m.ins[a:e + 1]
        if not any(x[0] & 0xffff == OP_FUNCTION_CALL and x[3] in helpers for x in body): continue
        defs = {x[2]: x for x in body if len(x) > 2 and (x[0] & 0xffff) not in NO_RESULT_OPS and x[0] & 0xffff != OP_LABEL}
        V = _Numbers()
        def addr(lo, hi, V=V, defs=defs):   # (bound now: called below, in this iteration)
            """(B, H, c): the call's address is (H:B) + c, c a 32-bit constant, when its low word is B + c and its high word H + (B + c < B ? 1 : 0), as the
            translator writes an address with an offset; else the two words as they are and c = 0. B and H are value numbers (equal numbers hold equal bits)"""
            vl, vh = V(lo), V(hi)
            sl, sh = V.adds.get(vl), V.adds.get(vh)
            k0, k1 = (c32(sl[0]), c32(sl[1])) if sl else (None, None)
            b, c = (sl[1], k0) if sl and k0 is not None and k1 is None else (sl[0], k1) if sl and k1 is not None and k0 is None else (None, None)
            if sh and c is not None:   # (exactly one of the low word's addends a constant)
                for h, s in ((sh[0], sh[1]), (sh[1], sh[0])):
                    s = defs.get(s)
                    if s is None or s[0] & 0xffff != OP_SELECT or c32(s[4]) != 1 or c32(s[5]) != 0: continue
                    lt = defs.get(V(s[3]))
                    if lt is not None and lt[0] & 0xffff == OP_ULESS_THAN and V(lt[3]) == vl and V(lt[4]) == b: return (b, h, c)
            return (vl, vh, 0)
        cur = []
        for k, x in enumerate(body):
            op = x[0] & 0xffff
            if op == OP_FUNCTION_CALL and x[3] in helpers and len(x) == 6:
                ad = addr(x[4], x[5])
                if cur and x[3] == cur[-1][1][3] and ad[:2] == cur[-1][2][:2] and ad[2] == cur[-1][2][2] + 4 and len(cur) < GMEM_RUN_WORDS: cur.append((k, x, ad))
                else:
                    if cur: runs.append((f, cur))
                    cur = [(k, x, ad)]
            elif op == OP_LABEL or op in _RUN_BREAKERS or op == OP_FUNCTION_CALL or (op == OP_STORE and _store_class(m, defs, x[1]) != SC_FUNCTION):
                if cur: runs.append((f, cur))
                cur = []
            V.see(m, x)
        if cur: runs.append((f, cur))
    if sum(len(c) for _, c in runs) < GMEM_CACHE_MIN_CALLS: return 0, {}
    # declarations (they move the functions: positions are taken again below)
    u32 = m.add_type(OP_TYPE_INT, 32, 0)
    T: dict = dict(bool=m.add_type(OP_TYPE_BOOL), u32=u32, v2=m.add_type(OP_TYPE_VECTOR, u32, 2), v4=m.add_type(OP_TYPE_VECTOR, u32, 4), u64=m.add_type(OP_TYPE_INT, 64, 0),
             pfu=m.add_type(OP_TYPE_POINTER, SC_FUNCTION, u32), U={v: m.add_const(u32, v) for v in (0, 1, 4, 8, 12, 0xffffffff)}, z4=None)
    U = T['U']
    if any(len(c) > 1 for _, c in runs): T['z4'] = m.new_id(); m._insert_decl([3 << 16 | OP_CONSTANT_NULL, T['v4'], T['z4']])
    gfns = {}
    for f, h in helpers.items():
        for n in sorted({len(c) for g, c in runs if c[0][1][3] == f}): gfns[f, n] = _cached_load_fn(m, h, n, T)
    done, hist = 0, {}
    for f in fns:
        mine = [c for g, c in runs if g == f]
        if not mine: continue
        a, e = m.function_range(f)
        body = m.ins[a:e + 1]
        cache = [m.new_id() for _ in range(6)]   # start (low, high), kept end (low, high), delta (low, high)
        rep = {}
        for c in mine:
            k0, x0, _ = c[0]; n = len(c); r = m.new_id()
            new = [[12 << 16 | OP_FUNCTION_CALL, u32 if n == 1 else T['v4'], r, gfns[x0[3], n], x0[4], x0[5], *cache]]
            for j, (_, x, _) in enumerate(c):
                w = r
                if n > 1: w = m.new_id(); new.append([5 << 16 | OP_COMPOSITE_EXTRACT, u32, w, r, j])
                new.append([4 << 16 | (OP_COPY_OBJECT if x[1] == u32 else OP_BITCAST), x[1], x[2], w])
            rep[k0] = new
            for k, _, _ in c[1:]: rep[k] = []
            done += n; hist[n] = hist.get(n, 0) + 1
        out = []
        defs = {x[2]: x for x in body if len(x) > 2 and (x[0] & 0xffff) not in NO_RESULT_OPS and x[0] & 0xffff != OP_LABEL}
        out = _sink_raw_calls(m, defs, [rep[k] if k in rep else x for k, x in enumerate(body) if rep.get(k, True)])
        k = next(k for k, x in enumerate(out) if x[0] & 0xffff == OP_LABEL) + 1
        out[k:k] = [[4 << 16 | OP_VARIABLE, T['pfu'], v, SC_FUNCTION] for v in cache]
        while out[k][0] & 0xffff == OP_VARIABLE: k += 1
        out[k:k] = [[3 << 16 | OP_STORE, v, U[0xffffffff] if i < 2 else U[0]] for i, v in enumerate(cache)]   # empty: start ~0, end 0
        m.ins[a:e + 1] = out
    called = {x[3] for x in m.ins if x[0] & 0xffff == OP_FUNCTION_CALL}
    for f in helpers:   # a helper no call is left to
        if f in called: continue
        a, e = m.function_range(f)
        gone = {x[1] if x[0] & 0xffff == OP_LABEL else x[2] for x in m.ins[a:e + 1] if (x[0] & 0xffff) not in NO_RESULT_OPS and len(x) > 2 or x[0] & 0xffff == OP_LABEL}
        del m.ins[a:e + 1]
        m.ins = [y for y in m.ins if not (y[0] & 0xffff in (OP_NAME, OP_DECORATE) and y[1] in gone)]
    m.index()
    return done, hist


_SINK_STOPS = _RUN_BREAKERS | {OP_FUNCTION_CALL, OP_LABEL, OP_PHI, 246, 247, 249, 250, 251, 252, OP_RETURN, OP_RETURN_VALUE, 255, OP_FUNCTION_END}


def _sink_raw_calls(m, defs, items):
    """cache_raw_loads' calls moved down their block: items is a function's body in order, each an instruction or a list (a replaced call with the extracts and casts
    of its words); each list is placed just before the first instruction that uses a value it defines, else before the next one that writes memory other than Function,
    Private or Output variables, calls anything, orders memory, ends the invocation or ends the block (_SINK_STOPS, a store into other memory). A call reads only memory
    no shader stage writes during the draw between those points, and the kept pool entry it updates is a hint every call checks, so each word comes out as before.
    The translator keeps Maxwell's order, every global load early: Ocarina of Time's skinned vertex shader b1f06157308e3b22 reads 70 runs at its start and uses them
    at its end, about 250 values live at once, more than the 192 registers of Turnip's compiler, which then spilled 980 values and reloaded them 1,869 times
    (28,053 instructions); with each read next to its use, none (16,708 instructions) → the body's instructions"""
    out, wait = [], []   # wait: (position, the list, the ids it defines), in order
    def release(need):   # the waiting lists that define an id in need, and those the ids they use need, in their order
        go = [w for w in wait if w[2] & need]
        while go:
            more = set().union(*[{v for y in w[1] for v in y[3:]} for w in go]) - set().union(*[w[2] for w in go])
            extra = [w for w in wait if w not in go and w[2] & more]
            if not extra: break
            go += extra
        for w in sorted(go, key=lambda w: w[0]):
            wait.remove(w); out.extend(w[1])
    for k, it in enumerate(items):
        if isinstance(it[0], list): wait.append((k, it, {y[2] for y in it})); continue
        op = it[0] & 0xffff
        stop = op in _SINK_STOPS or (op == OP_STORE and _store_class(m, defs, it[1]) not in (SC_FUNCTION, SC_OUTPUT, SC_PRIVATE))
        if stop: release(set().union(*[w[2] for w in wait]) if wait else set())
        elif wait: release(set(it[1:]))
        out.append(it)
    release(set().union(*[w[2] for w in wait]) if wait else set())
    return out


def _cached_load_fn(m, h, n, T):
    """cache_raw_loads' function for runs of n words of the load helper with the facts h: (low, high of the first word's address, the six cache variables) → the
    word's bits as a uint for n = 1, else a uvec4 of the n words (the rest 0). What it computes is, word for word, what the helper does (_raw_load_helper's reference):
      hit: start <= address, address of the last word < kept end (and, for n > 1, first <= last: no wrap of the 64-bit address) → each word read at its address +
           delta. The kept range is one the helper's search answers with this entry for every address in it: [start(i), min(end(i), start(i + 1))) of a table sorted
           by start (dmsh_abi.h), so the search's result for such an address is i, the address is below end(i), and the helper reads the same physical word;
      else, for each word: the helper's search as a loop (12 steps of two table reads, DontUnroll), in a pool = address < end(index); in a pool the entry is kept
           (its end cut to the next entry's start; entry 4,095 has none) and the word read at address + delta; in no pool the word is 0 and nothing is read
           (this ABI's table has no sink word to read instead, so the access stays under its branch, as in the helper)."""
    ins = []
    bty, u32, v2, v4, u64, pfu, z4, U = T['bool'], T['u32'], T['v2'], T['v4'], T['u64'], T['pfu'], T['z4'], T['U']
    ity, tptr, table = h['ity'], h['tptr'], h['table']
    tword = m.pointee(tptr)[1]
    first_step, last_entry = 1 << (GMEM_MAP_LOG2 - 1), (1 << GMEM_MAP_LOG2) - 1
    I = {v: m.add_const(ity, v) for v in (0, 1, 2, 3, 4, 5, GMEM_MAP_ENTRY_WORDS, first_step, last_entry)}
    un = m.add_const(u32, n)
    rty = u32 if n == 1 else v4
    fty = m.add_type(OP_TYPE_FUNCTION_, rty, h['lo'], h['hi'], *[pfu] * 6)
    def op(o, *w): ins.append([(len(w) + 1) << 16 | o, *w])
    def val(o, ty, *w):
        r = m.new_id(); ins.append([(len(w) + 3) << 16 | o, ty, r, *w]); return r
    def cast(v, frm, to): return v if frm == to else val(OP_BITCAST, to, v)
    def word(idx, w):   # table word w of entry idx (a value of the index type) → uint
        p = val(OP_ACCESS_CHAIN, tptr, table, I[0], val(OP_IADD, ity, val(OP_IMUL, ity, idx, I[GMEM_MAP_ENTRY_WORDS]), I[w]))
        return cast(val(OP_LOAD, tword, p), tword, u32)
    def lt(ahi, alo, bhi, blo, eq=False):   # (ahi:alo) < (bhi:blo), or <=
        return val(OP_LOGICAL_OR, bty, val(OP_ULESS_THAN, bty, ahi, bhi),
                   val(OP_LOGICAL_AND, bty, val(OP_IEQUAL, bty, ahi, bhi), val(OP_ULESS_THAN_EQUAL if eq else OP_ULESS_THAN, bty, alo, blo)))
    def add64(alo, ahi, blo, bhi):   # the helper's sum: the low words, then the high words and the carry (low sum < low word)
        lo = val(OP_IADD, u32, alo, blo)
        return lo, val(OP_IADD, u32, val(OP_IADD, u32, ahi, bhi), val(OP_SELECT, u32, val(OP_ULESS_THAN, bty, lo, alo), U[1], U[0]))
    def access(alo, ahi):   # the word at a physical address
        p = val(OP_CONVERT_U_TO_PTR, h['pptr'], val(OP_BITCAST, u64, val(OP_COMPOSITE_CONSTRUCT, v2, alo, ahi)))
        return cast(val(OP_LOAD, h['word'], p, *h['mem']), h['word'], u32)
    fid, plo, phi = m.new_id(), m.new_id(), m.new_id()
    pc = [m.new_id() for _ in range(6)]
    E, HOT, COLD, M, LH, LB, LC, LM, SH, SB, SC, SM, AT, AM = (m.new_id() for _ in range(14))
    ins += [[5 << 16 | OP_FUNCTION, rty, fid, 0, fty], [3 << 16 | OP_FUNCTION_PARAMETER, h['lo'], plo], [3 << 16 | OP_FUNCTION_PARAMETER, h['hi'], phi]]
    ins += [[3 << 16 | OP_FUNCTION_PARAMETER, pfu, p] for p in pc]
    op(OP_LABEL, E)
    lu, hu = cast(plo, h['lo'], u32), cast(phi, h['hi'], u32)
    al, ah = [lu], [hu]
    for k in range(1, n):
        x, y = add64(lu, hu, U[4 * k], U[0]); al.append(x); ah.append(y)
    c = [val(OP_LOAD, u32, p) for p in pc]
    hit = val(OP_LOGICAL_AND, bty, lt(c[1], c[0], hu, lu, eq=True), lt(ah[-1], al[-1], c[3], c[2]))
    if n > 1: hit = val(OP_LOGICAL_AND, bty, hit, lt(hu, lu, ah[-1], al[-1], eq=True))
    op(OP_SELECTION_MERGE, M, 0); op(OP_BRANCH_CONDITIONAL, hit, HOT, COLD)
    # every word in the kept entry
    op(OP_LABEL, HOT)
    hv = [access(*add64(al[k], ah[k], c[4], c[5])) for k in range(n)]
    hr = hv[0] if n == 1 else val(OP_COMPOSITE_CONSTRUCT, v4, *hv, *[U[0]] * (4 - n))
    op(OP_BRANCH, M)
    # each word looked up
    op(OP_LABEL, COLD)
    k0, acc, k1, acc2, x0, s0, x1, s1 = (m.new_id() for _ in range(8))
    if n == 1: x, y, into = lu, hu, COLD
    else:
        op(OP_BRANCH, LH)
        op(OP_LABEL, LH)
        ins.append([7 << 16 | OP_PHI, u32, k0, U[0], COLD, k1, LC]); ins.append([7 << 16 | OP_PHI, v4, acc, z4, COLD, acc2, LC])
        op(OP_LOOP_MERGE, LM, LC, LOOP_DONT_UNROLL); op(OP_BRANCH, LB)
        op(OP_LABEL, LB)
        x, y = add64(lu, hu, val(OP_IMUL, u32, k0, U[4]), U[0]); into = LB
    op(OP_BRANCH, SH)
    op(OP_LABEL, SH)   # the search: index = 0; step = 2048 .. 1: candidate = index + step, taken when its start is at or below the address
    ins.append([7 << 16 | OP_PHI, ity, x0, I[0], into, x1, SC]); ins.append([7 << 16 | OP_PHI, ity, s0, I[first_step], into, s1, SC])
    op(OP_LOOP_MERGE, SM, SC, LOOP_DONT_UNROLL); op(OP_BRANCH, SB)
    op(OP_LABEL, SB)
    nx = val(OP_IADD, ity, x0, s0)
    at_or_below = lt(word(nx, 1), word(nx, 0), y, x, eq=True)
    ins.append([6 << 16 | OP_SELECT, ity, x1, at_or_below, nx, x0])
    ins.append([5 << 16 | OP_SHR_LOGICAL, ity, s1, s0, I[1]])
    more = val(OP_INOT_EQUAL, bty, s1, I[0])
    op(OP_BRANCH, SC); op(OP_LABEL, SC); op(OP_BRANCH_CONDITIONAL, more, SH, SM)
    op(OP_LABEL, SM)
    end = [word(x1, 2), word(x1, 3)]
    found = lt(y, x, end[1], end[0])   # in a pool: the address below the entry's end
    op(OP_SELECTION_MERGE, AM, 0); op(OP_BRANCH_CONDITIONAL, found, AT, AM)
    op(OP_LABEL, AT)
    start, dl = [word(x1, 0), word(x1, 1)], [word(x1, 4), word(x1, 5)]
    has_next = val(OP_ULESS_THAN, bty, x1, I[last_entry])
    nxt = val(OP_SELECT, ity, has_next, val(OP_IADD, ity, x1, I[1]), x1)   # (the last entry reads its own start, which is not used)
    ns = [val(OP_SELECT, u32, has_next, word(nxt, w), U[0xffffffff]) for w in (0, 1)]
    cut = lt(ns[1], ns[0], end[1], end[0])   # the next entry starts below this one's end: this one answers only up to there
    kept = [val(OP_SELECT, u32, cut, ns[w], end[w]) for w in (0, 1)]
    for p, v in zip(pc, start + kept + dl): op(OP_STORE, p, v)
    got = access(*add64(x, y, dl[0], dl[1]))
    op(OP_BRANCH, AM)
    op(OP_LABEL, AM)
    g = val(OP_PHI, u32, got, AT, U[0], SM)
    if n == 1:
        op(OP_BRANCH, M); op(OP_LABEL, M)
        op(OP_RETURN_VALUE, val(OP_PHI, rty, hr, HOT, g, AM))
    else:
        ins.append([6 << 16 | OP_VECTOR_INSERT_DYNAMIC, v4, acc2, acc, g, k0])
        ins.append([5 << 16 | OP_IADD, u32, k1, k0, U[1]])
        more2 = val(OP_ULESS_THAN, bty, k1, un)
        op(OP_BRANCH, LC); op(OP_LABEL, LC); op(OP_BRANCH_CONDITIONAL, more2, LH, LM)
        op(OP_LABEL, LM); op(OP_BRANCH, M)
        op(OP_LABEL, M)
        op(OP_RETURN_VALUE, val(OP_PHI, rty, hr, HOT, acc2, LM))
    op(OP_FUNCTION_END)
    m.ins += ins
    return fid


def raw_global_memory(m, tables=None):
    """The raw global memory passes on a module that has a raw helper (raw_helpers), in the order they need: value_params on each helper, promote_locals on the
    module (the helpers' steps and the callers' addresses become values), _raw_load_helper (which helpers are the 32-bit load; tables: the pool table variables the
    reflection found, when given: the helper must read one of them), loop_pool_search on each helper, cache_raw_loads on the load helpers' calls.
    → None for a module without a raw helper, which is not touched (its bytes stay as they were, so its library entry does); else the counts
    {helpers, by_value, promoted, promote_skipped, load_helpers, loops, unlooped, cached, runs, left, untouched}. When no search became a loop and no call was
    replaced (helpers of a shape these passes do not know) the module is left as it was and untouched is 1: promotion alone is not worth a changed module"""
    hs = raw_helpers(m)
    if not hs: return None
    w = Module(m.data())
    st: dict = {'helpers': len(hs), 'by_value': sum(value_params(w, f) for f in hs)}
    st['promoted'], st['promote_skipped'] = promote_locals(w)
    shapes = {f: h for f in hs for h in [_raw_load_helper(w, f)] if h and (tables is None or h['table'] in tables)}
    st['load_helpers'] = len(shapes)
    st['loops'] = sum(1 for f in hs if loop_pool_search(w, f))
    st['unlooped'] = len(hs) - st['loops']
    st['cached'], runs = cache_raw_loads(w, shapes)
    st['runs'] = {str(n): c for n, c in sorted(runs.items())}
    st['left'] = sum(1 for x in w.ins if x[0] & 0xffff == OP_FUNCTION_CALL and x[3] in hs)
    st['untouched'] = int(not st['loops'] and not st['cached'])
    if not st['untouched']: m.header, m.ins = w.header, w.ins; m.index()
    return st


# ---------- Render scale helpers at scale 1 (unit_render_scale) ----------
# The translator wraps the coordinates of every integer-coordinate texture fetch and image access of a compute or pixel shader in a call of TexelFetchScale, and every
# texture size query in TextureSizeUnscale (Ryujinx TexturePass.cs, HelperFunctionManager.cs): the helper reads the texture's render scale from the support buffer and
# returns its argument when the scale is 1.0, as it always is here (the replay writes 1.0 into each render_scale entry, vka_bind.c; this host never scales textures).
# Each call passes its arguments through fresh Function variables, and the driver inlines the helper at every call: Koei Tecmo's KTGL compute shaders call it once
# per fetch coordinate, 2,926 to 5,224 times (Hyrule Warriors: Age of Imprisonment's 0b22caa9738d37f5: 5,224 calls, 49,754 Function variables, 235,667 instructions),
# and Qualcomm's compiler (891.14) took 32-59 s on each of them on the replay thread. Here each call of such a helper becomes the load of its first argument, which is
# what the helper returns at scale 1, and the helper goes; promote_locals then turns the call's temporaries (and every other single-store temporary) into values.
SUPPORT_RENDER_SCALE = 5   # Ryujinx SupportBufferField.RenderScale: the support buffer's member (float4[73], .x read)
GLSL_FABS = 4
F32_ONE = 0x3f800000


def render_scale_helper(m, fid):
    """True when function fid is the translator's TexelFetchScale or TextureSizeUnscale: it returns a 32-bit int, its parameters are Function pointers, it writes
    nothing but its own variables and calls nothing, and its first conditional branch, on (render scale == 1.0) with the scale (or its absolute value) loaded from
    the support buffer's RenderScale member, goes to a block that returns the load of its first parameter"""
    a, e = m.function_range(fid)
    body = m.ins[a:e + 1]
    rt = body[0][1]
    if m.int_type(rt) != (32, 1): return False
    params, k = [], 1
    while body[k][0] & 0xffff == OP_FUNCTION_PARAMETER: params.append(body[k]); k += 1
    if len(params) not in (2, 3) or any(m.op(p[1]) != OP_TYPE_POINTER or m.types[p[1]][2] != SC_FUNCTION for p in params): return False
    if m.pointee(params[0][1])[1] != rt: return False
    sb = next((v for v, (p, sc) in m.vars.items() if sc == SC_UNIFORM and m.names.get(v) == 'support_buffer'), None)
    if sb is None: return False
    own = {x[2] for x in body if x[0] & 0xffff == OP_VARIABLE}
    defs, stores, blocks, cur = {}, {}, {}, None
    for x in body[k:]:
        op = x[0] & 0xffff
        if op == OP_LABEL: cur = x[1]; blocks[cur] = []; continue
        if cur is not None: blocks[cur].append(x)
        if op == OP_STORE:
            if x[1] not in own: return False
            stores.setdefault(x[1], []).append(x[2])
        elif op in (OP_FUNCTION_CALL, OP_IMAGE_WRITE, OP_IMAGE_TEXEL_POINTER, OP_KILL, OP_TERMINATE_INVOCATION, OP_DEMOTE_TO_HELPER, OP_CONTROL_BARRIER, OP_MEMORY_BARRIER, 63) \
                or 227 <= op <= 242 or op in _OPS_FROM_1: return False   # (63 OpCopyMemory, 227-242 atomics)
        if len(x) > 2 and op not in NO_RESULT_OPS: defs[x[2]] = x

    def resolve(i):   # through loads of a variable of its own stored once, and copies
        for _ in range(64):
            x = defs.get(i)
            if x is None: return i, None
            op = x[0] & 0xffff
            if op == OP_LOAD and len(x) == 4 and len(stores.get(x[3], ())) == 1: i = stores[x[3]][0]; continue
            if op == OP_COPY_OBJECT: i = x[3]; continue
            return i, x
        return i, None
    br = next((x for x in body[k:] if x[0] & 0xffff == OP_BRANCH_CONDITIONAL), None)
    if br is None: return False
    _, cmp_ = resolve(br[1])
    if cmp_ is None or cmp_[0] & 0xffff != OP_FORD_EQUAL: return False

    def is_one(i):
        i, _ = resolve(i); c = m.consts.get(i)
        return c is not None and m.op(c[0]) == OP_TYPE_FLOAT and c[1] == [F32_ONE]

    def is_scale(i):
        _, x = resolve(i)
        if x is not None and x[0] & 0xffff == OP_EXT_INST and x[4] == GLSL_FABS and len(x) == 6: _, x = resolve(x[5])
        if x is None or x[0] & 0xffff != OP_LOAD: return False
        ch = defs.get(x[3])
        if ch is None or ch[0] & 0xffff not in (OP_ACCESS_CHAIN, OP_IN_BOUNDS_ACCESS_CHAIN) or ch[3] != sb or len(ch) < 5: return False
        c = m.consts.get(ch[4])
        return c is not None and c[1] == [SUPPORT_RENDER_SCALE]
    if not ((is_one(cmp_[4]) and is_scale(cmp_[3])) or (is_one(cmp_[3]) and is_scale(cmp_[4]))): return False
    t = blocks.get(br[2], [])
    return (len(t) == 2 and t[0][0] & 0xffff == OP_LOAD and len(t[0]) == 4 and t[0][3] == params[0][2] and t[0][1] == rt
            and t[1][0] & 0xffff == OP_RETURN_VALUE and t[1][1] == t[0][2])


def unit_render_scale(m):
    """Each call of a render scale helper (render_scale_helper) replaced by the load of its first argument, the value the helper returns at render scale 1.0, and the
    helpers removed. → the number of calls replaced (0: the module is left as it is)"""
    ent = m.entry_function() if m.entry else None
    hs = {x[2] for x in m.ins if x[0] & 0xffff == OP_FUNCTION and x[2] != ent}
    hs = {f for f in hs if render_scale_helper(m, f)}
    if not hs: return 0
    calls = 0
    for x in m.ins:
        if x[0] & 0xffff == OP_FUNCTION_CALL and x[3] in hs:
            x[:] = [4 << 16 | OP_LOAD, x[1], x[2], x[4]]; calls += 1
    for f in hs:
        a, e = m.function_range(f)
        gone = {y[2] for y in m.ins[a:e + 1] if len(y) > 2 and (y[0] & 0xffff) not in NO_RESULT_OPS} | {y[1] for y in m.ins[a:e + 1] if y[0] & 0xffff == OP_LABEL} | {f}
        del m.ins[a:e + 1]
        m.ins = [y for y in m.ins if not (y[0] & 0xffff in (OP_NAME, OP_DECORATE) and y[1] in gone)]
    m.index()
    return calls


def txq_extra_components(m):
    """A size query's component past the image's dimensions taken as 1, the depth the hardware reports for an image without one. → the number of components replaced"""
    sizes = {x[2]: x[1] for x in m.ins if x[0] & 0xffff in (103, 104) and len(x) >= 4}   # OpImageQuerySizeLod, OpImageQuerySize: result → its type
    if not sizes: return 0
    i32 = m.find_type(OP_TYPE_INT, 32, 1)
    def past(x):
        if x[0] & 0xffff != OP_COMPOSITE_EXTRACT or len(x) != 5 or x[3] not in sizes or x[1] != i32: return False
        t = sizes[x[3]]
        return x[4] >= (m.types[t][3] if m.op(t) == OP_TYPE_VECTOR else 1)
    bad = [x for x in m.ins if past(x)]
    if not bad: return 0
    one = m.add_const(i32, 1)
    for x in bad: x[:] = [4 << 16 | OP_COPY_OBJECT, x[1], x[2], one]
    m.index()
    return len(bad)


ATOMIC_IMAGE_FORMATS = {3, 24, 33, 34, 40}   # R32f, R32i, R32ui, R64i, R64ui (VUID-StandaloneSpirv-OpImageTexelPointer-04658)


def fix_texel_pointer_formats(m):
    """Ensure every OpTypeImage used by OpImageTexelPointer declares a Vulkan-valid atomic image format
    (VUID-StandaloneSpirv-OpImageTexelPointer-04658: R32f, R32i, R32ui, R64i, or R64ui). In particular,
    SURED.MAX.U64 under MetalImageAtomics emits Rg32ui (35) with two 32-bit atomics, which spirv-val refuses.
    → number of image variables/types updated."""
    parent = {}
    for x in m.ins:
        op = x[0] & 0xffff
        if op in (OP_ACCESS_CHAIN, OP_IN_BOUNDS_ACCESS_CHAIN, OP_COPY_OBJECT) and len(x) >= 4:
            parent[x[2]] = x[3]
    def root_var(vid):
        seen = set()
        while vid in parent and vid not in m.vars and vid not in seen:
            seen.add(vid); vid = parent[vid]
        return vid if vid in m.vars else None
    tp_vars = {v for x in m.ins if x[0] & 0xffff == OP_IMAGE_TEXEL_POINTER and len(x) >= 4 and (v := root_var(x[3])) is not None}
    if not tp_vars: return 0
    other_imgs = set()
    for vid, (ptr, _) in m.vars.items():
        if vid in tp_vars: continue
        el, _ = m.strip_arrays(m.pointee(ptr)[1])
        if m.op(el) == OP_TYPE_IMAGE: other_imgs.add(el)
    fixed, hoist = 0, set()
    for vid in sorted(tp_vars):
        ptr, sc = m.vars[vid]
        t = m.pointee(ptr)[1]
        chain = []
        cur = t
        while m.op(cur) in (OP_TYPE_ARRAY, OP_TYPE_RUNTIME_ARRAY):
            chain.append(m.types[cur]); cur = m.types[cur][2]
        if m.op(cur) != OP_TYPE_IMAGE: continue
        img_ins = m.types[cur]
        if len(img_ins) < 9 or img_ins[8] in ATOMIC_IMAGE_FORMATS: continue
        st = img_ins[2]
        if m.op(st) == OP_TYPE_FLOAT: fmt = 3
        elif (it := m.int_type(st)): fmt = (34 if it[1] else 40) if it[0] == 64 else (24 if it[1] else 33)
        else: continue
        target_ops = [*img_ins[2:8], fmt, *img_ins[9:]]
        existing_img = next((tid for tid, ins in m.types.items() if ins[0] & 0xffff == OP_TYPE_IMAGE and tid != cur and ins[2:] == target_ops), None)
        if cur not in other_imgs and existing_img is None:
            img_ins[8] = fmt; fixed += 1
        else:
            new_img = existing_img if existing_img is not None else m.add_type(OP_TYPE_IMAGE, *target_ops)
            hoist.add(new_img)
            cur_t = new_img
            for arr in reversed(chain):
                cur_t = m.add_type(OP_TYPE_ARRAY, cur_t, arr[3]) if arr[0] & 0xffff == OP_TYPE_ARRAY else m.add_type(OP_TYPE_RUNTIME_ARRAY, cur_t)
                hoist.add(cur_t)
            new_ptr = m.add_type(OP_TYPE_POINTER, sc, cur_t)
            hoist.add(new_ptr)
            p_elem = m.add_type(OP_TYPE_POINTER, sc, new_img)
            hoist.add(p_elem)
            for x in m.ins:
                op = x[0] & 0xffff
                if op == OP_VARIABLE and x[2] == vid: x[1] = new_ptr
                elif op in (OP_ACCESS_CHAIN, OP_IN_BOUNDS_ACCESS_CHAIN) and x[3] == vid and x[1] != p_elem: x[1] = p_elem
                elif op == OP_LOAD and x[1] == cur and root_var(x[3]) == vid: x[1] = new_img
            m.vars[vid] = (new_ptr, sc)
            fixed += 1
    if hoist: types_before_globals(m, hoist)
    if fixed: m.index()
    return fixed


IMAGE_OPERAND_WORDS = [(0x01, 1), (0x02, 1), (0x04, 2), (0x08, 1), (0x10, 1), (0x20, 1), (0x40, 1), (0x80, 1)]   # Bias, Lod, Grad, ConstOffset, Offset, ConstOffsets, Sample, MinLod


def lower_image_offsets(m):
    """Lower dynamic Offset operands on OpImageFetch instructions to explicit coordinate addition (OpIAdd),
    satisfying Vulkan 1.3 SPIR-V VUID-RuntimeSpirv-Offset-10213, then lower OpImageSample* offsets."""
    type_of = {x[2]: x[1] for x in m.ins if len(x) >= 3 and x[1] in m.types}
    out = []
    changed = False
    for x in m.ins:
        op = x[0] & 0xffff
        if op == 95 and len(x) >= 6 and (x[5] & 0x10):   # 95: OpImageFetch with Offset
            mask = x[5]
            pos, cur = {}, 6
            for bit, cnt in IMAGE_OPERAND_WORDS:
                if mask & bit: pos[bit] = cur; cur += cnt
            offset_id = x[pos[0x10]]
            coord_id = x[4]
            ct = type_of.get(coord_id) or type_of.get(offset_id)
            ot = type_of.get(offset_id) or ct
            if ct == ot:
                new_coord = m.new_id()
                out.append([5 << 16 | OP_IADD, ct, new_coord, coord_id, offset_id])
            else:
                nc = m.types[ct][3] if m.op(ct) == OP_TYPE_VECTOR else 1
                no = m.types[ot][3] if m.op(ot) == OP_TYPE_VECTOR else 1
                cs = m.types[ct][2] if nc > 1 else ct
                os_ = m.types[ot][2] if no > 1 else ot
                comps = []
                for c in range(nc):
                    if nc > 1:
                        cc = m.new_id(); out.append([5 << 16 | OP_COMPOSITE_EXTRACT, cs, cc, coord_id, c])
                    else:
                        cc = coord_id
                    if c < no:
                        if no > 1:
                            oc = m.new_id(); out.append([5 << 16 | OP_COMPOSITE_EXTRACT, os_, oc, offset_id, c])
                        else:
                            oc = offset_id
                        if os_ != cs:
                            bc = m.new_id(); out.append([4 << 16 | OP_BITCAST, cs, bc, oc]); oc = bc
                        ac = m.new_id(); out.append([5 << 16 | OP_IADD, cs, ac, cc, oc]); cc = ac
                    comps.append(cc)
                if nc == 1:
                    new_coord = comps[0]
                else:
                    new_coord = m.new_id()
                    out.append([(3 + nc) << 16 | OP_COMPOSITE_CONSTRUCT, ct, new_coord, *comps])
            new_mask = mask & ~0x10
            new_x = x[:4] + [new_coord]
            if new_mask:
                new_x.append(new_mask)
                for bit, cnt in IMAGE_OPERAND_WORDS:
                    if mask & bit and bit != 0x10: new_x.extend(x[pos[bit]:pos[bit] + cnt])
            new_x[0] = (len(new_x) << 16) | op
            out.append(new_x)
            changed = True
            continue
        out.append(x)
    if changed:
        m.ins = out
        m.index()
    return lower_sample_offsets(m) or changed


def lower_sample_offsets(m):
    """A non-constant Offset image operand on OpImageSample{,Dref}{Implicit,Explicit}Lod (Maxwell's TEX .AOFFI with the offsets in a register) moved into the coordinates:
    coord.xy += vec(offset) / the size of the level sampled (Vulkan allows Offset only on gathers without maintenance8, VUID-RuntimeSpirv-Offset-10213). The level: Lod's value;
    with Grad, level 0; else OpImageQueryLod's level plus Bias; rounded and clamped to the image's levels. → whether a sample was changed"""
    OPS = {87: 5, 88: 5, 89: 6, 90: 6}   # opcode → the index of its image operands mask
    def todo_list(): return [k for k, x in enumerate(m.ins) if (x[0] & 0xffff) in OPS and len(x) > OPS[x[0] & 0xffff] and x[OPS[x[0] & 0xffff]] & 0x10]
    if not todo_list(): return False
    glsl = ensure_glsl(m)   # every declaration first: they move the instructions below them
    if 50 not in m.caps:   # ImageQuery
        at = max(k for k, x in enumerate(m.ins) if x[0] & 0xffff == OP_CAPABILITY)
        m.ins.insert(at + 1, [2 << 16 | OP_CAPABILITY, 50]); m.caps.append(50)
    f32 = m.add_type(OP_TYPE_FLOAT, 32); i32 = m.add_type(OP_TYPE_INT, 32, 1); v2f = m.add_type(OP_TYPE_VECTOR, f32, 2)
    ivec = {1: i32, **{q: m.add_type(OP_TYPE_VECTOR, i32, q) for q in (2, 3, 4)}}
    c0, c1 = m.add_const(i32, 0), m.add_const(i32, 1)
    type_of = {x[2]: x[1] for x in m.ins if len(x) >= 3 and x[1] in m.types}
    todo = todo_list()
    lowered = {}
    for k in todo:
        x = m.ins[k]; op = x[0] & 0xffff; mi = OPS[op]; mask = x[mi]
        si, coord = x[3], x[4]
        st_id = type_of.get(si)
        if not st_id or m.op(st_id) != OP_TYPE_SAMPLED_IMAGE: continue
        img_t = m.types[st_id][2]; it = m.types[img_t]
        dim, arrayed = it[3], it[5]
        n = {0: 1, 1: 2, 2: 3}.get(dim)
        if n is None: continue   # Offset is not allowed on cube images, nor on other dimensions
        pos, cur = {}, mi + 1
        for bit, cnt in IMAGE_OPERAND_WORDS:
            if mask & bit: pos[bit] = cur; cur += cnt
        pre = []
        def em(o, ty, *ops, pre=pre):
            r = m.new_id(); pre.append([(3 + len(ops)) << 16 | o, ty, r, *ops]); return r
        img = em(100, img_t, si)   # OpImage
        if 0x02 in pos: lv = x[pos[0x02]]
        elif 0x04 in pos: lv = None
        else:
            lv = em(OP_COMPOSITE_EXTRACT, f32, em(105, v2f, si, coord), 0)   # OpImageQueryLod: the level accessed
            if 0x01 in pos: lv = em(OP_FADD, f32, lv, x[pos[0x01]])
        if lv is None: level = c0
        else:
            top = em(130, i32, em(106, i32, img), c1)   # OpISub(OpImageQueryLevels, 1)
            level = em(OP_EXT_INST, i32, glsl, 45, em(110, i32, em(OP_EXT_INST, f32, glsl, 1, lv)), c0, top)   # SClamp(ConvertFToS(Round(lv)), 0, levels - 1)
        nq = n + arrayed
        size = em(103, ivec[nq], img, level)   # OpImageQuerySizeLod
        off = x[pos[0x10]]
        ct = type_of[coord]; nc = m.types[ct][3] if m.op(ct) == OP_TYPE_VECTOR else 1
        comps = [em(OP_COMPOSITE_EXTRACT, f32, coord, c) for c in range(nc)] if nc > 1 else [coord]
        for c in range(n):
            sc = size if nq == 1 else em(OP_COMPOSITE_EXTRACT, i32, size, c)
            oc = off if n == 1 else em(OP_COMPOSITE_EXTRACT, i32, off, c)
            comps[c] = em(OP_FADD, f32, comps[c], em(136, f32, em(111, f32, oc), em(111, f32, sc)))   # + float(offset) / float(size)
        nco = comps[0] if nc == 1 else em(OP_COMPOSITE_CONSTRUCT, ct, *comps)
        nm = mask & ~0x10
        y = x[:4] + [nco] + x[5:mi]
        if nm:
            y.append(nm)
            for bit, cnt in IMAGE_OPERAND_WORDS:
                if mask & bit and bit != 0x10: y.extend(x[pos[bit]:pos[bit] + cnt])
        y[0] = len(y) << 16 | op
        lowered[k] = pre + [y]
    if not lowered: return False
    out = []
    for k, x in enumerate(m.ins): out.extend(lowered.get(k, [x]))
    m.ins = out; m.index()
    return True


# ---------- Mesh plane stores deferred to one scatter (defer_mesh_plane_stores) ----------
# A Switch 2 mesh program writes its outputs through the translator's plane stores (SpirvMeshEntry.cs mesh_plane_store: the plane word and its value → a chain of
# guarded stores, one per plane, into the mesh outputs). Drivers inline every function call, so each call site carries the whole chain: Ocarina of Time's foliage
# mesh shader 73dc0b90c4082e43 calls a 190-instruction store (292 once vk_android_mesh.py lowers it to compute) 130 times, and with its 118 raw load calls the
# function Turnip's compiler built held ~80,000 instructions; Turnip V39 and V39-patched died compiling it on the Adreno 830 (2026-11-12, every run, the process's
# memory maps exhausted). Here each call stores the word into a Workgroup copy of the planes and sets its bit in a written mask; after the body's barrier one loop
# hands every written word to the original store, which is inlined once, and a barrier follows (the GL depth rewrite after it reads what the store keeps). A word is
# written at most by the same invocations, in the same order, as before; a word no call wrote is not stored, as before. Done only with MESH_DEFER_MIN_CALLS calls or
# more and when the copy keeps the module's workgroup memory within MESH_DEFER_MAX_BYTES: the native mesh limit is at least 28 KiB (maxMeshSharedMemorySize), the
# compute fallback's is the device's maxComputeSharedMemorySize (32 KiB on the Adreno 7xx/8xx, at least 16 KiB anywhere), and the copy's bytes are added to the
# program's shared memory in its facts, so a device with less refuses the fallback (vka_pso.c cs_obtain) instead of running it with less. The largest Ocarina of
# Time mesh programs, 626fbf48041cb82b and 4c7d6be5a7717c8d (160 vertices, 234 and 216 calls), take 20.5 and 19.2 KiB with the copy
MESH_DEFER_MIN_CALLS = 16
MESH_DEFER_MAX_BYTES = 24576
OP_UMOD, OP_ATOMIC_OR, OP_TYPE_VOID_ = 137, 241, 19
EXEC_OUTPUT_VERTICES, EXEC_OUTPUT_PRIMITIVES, EXEC_LOCAL_SIZE = 26, 5270, 17
BUILTIN_LOCAL_INVOCATION_INDEX, SCOPE_WORKGROUP = 29, 2


def defer_mesh_plane_stores(m):
    """The pass above on a MeshEXT module. → {'calls': deferred calls, 'words': plane words kept, 'bytes': workgroup bytes added}, or None when it does not apply
    (the module is then unchanged)"""
    if m.model != 'ms': return None
    store = next((i for i, n in m.names.items() if n == 'mesh_plane_store'), None)
    if store is None: return None
    a, e = m.function_range(store)
    body = m.ins[a:e + 1]
    params = [x for x in body if x[0] & 0xffff == OP_FUNCTION_PARAMETER]
    if len(params) != 2: return None
    word = params[0][2]
    if sum(1 for x in m.ins if x[0] & 0xffff == OP_FUNCTION_CALL and x[3] == store) < MESH_DEFER_MIN_CALLS: return None
    def c32(i):
        c = m.consts.get(i)
        return c[1][0] if c and len(c[1]) == 1 and (m.int_type(c[0]) or (0,))[0] == 32 else None
    # the plane words: the vertex chunks below the per-primitive base, then the primitive chunks (MeshShaderInfo.PlaneWords)
    pb = next((c32(x[4]) for x in body if x[0] & 0xffff == OP_ULESS_THAN and x[3] == word and c32(x[4]) is not None), None)
    vc = next((c32(x[4]) for x in body if x[0] & 0xffff == OP_UMOD and x[3] == word and c32(x[4]) is not None), None)
    sub = next((x[2] for x in body if x[0] & 0xffff == OP_ISUB and x[3] == word and c32(x[4]) == pb), None)
    pc = next((c32(x[4]) for x in body if sub is not None and x[0] & 0xffff == OP_UMOD and x[3] == sub and c32(x[4]) is not None), None)
    mode = lambda k: next((x[1] for x in m.modes if x[0] == k), None)
    maxv, maxp, local = mode(EXEC_OUTPUT_VERTICES), mode(EXEC_OUTPUT_PRIMITIVES), next((x[1:4] for x in m.modes if x[0] == EXEC_LOCAL_SIZE), None)
    if not pb or not vc or not maxv or not maxp or not local or pb != (maxv + 31) // 32 * vc: return None
    words = pb + ((maxp + 31) // 32 * pc if sub is not None and pc else 0)
    nmask = (words + 31) // 32
    have = 0
    for v, (p, sc) in m.vars.items():
        if sc != SC_WORKGROUP: continue
        t, n = m.strip_arrays(m.pointee(p)[1])
        if m.op(t) not in (OP_TYPE_INT, OP_TYPE_FLOAT) or m.types[t][2] != 32 or not n: return None
        have += 4 * n
    if have + 4 * (words + nmask) > MESH_DEFER_MAX_BYTES: return None
    lid_var = next((v for v in m.interface() if m.vars.get(v, (0, 0))[1] == SC_INPUT and m.decos.get(v, {}).get(DEC_BUILTIN) == [BUILTIN_LOCAL_INVOCATION_INDEX]), None)
    if lid_var is None: return None
    main = m.entry_function()
    def body_call(target):   # main's call of the function that calls target, between two barriers
        ma, me = m.function_range(main)
        for k in range(ma, me):
            x = m.ins[k]
            if x[0] & 0xffff != OP_FUNCTION_CALL: continue
            fa, fe = m.function_range(x[3])
            if any(m.ins[j][0] & 0xffff == OP_FUNCTION_CALL and m.ins[j][3] == target for j in range(fa, fe)): return k
        return None
    run = body_call(store)
    if run is None or m.ins[run - 1][0] & 0xffff != OP_CONTROL_BARRIER or m.ins[run + 1][0] & 0xffff != OP_CONTROL_BARRIER: return None
    barrier = list(m.ins[run + 1])
    threads = local[0] * local[1] * local[2]
    # declarations
    void = m.find_type(OP_TYPE_VOID_)
    u32 = m.add_type(OP_TYPE_INT, 32, 0); bty = m.add_type(OP_TYPE_BOOL)
    fvoid = m.add_type(OP_TYPE_FUNCTION_, void)
    pw = m.add_type(OP_TYPE_POINTER, SC_WORKGROUP, u32)
    C = lambda v: m.add_const(u32, v)
    k0, k1, kth, kw, kn, k31, k5, kscope = C(0), C(1), C(threads), C(words), C(nmask), C(31), C(5), C(SCOPE_WORKGROUP)
    planes, mask = m.new_id(), m.new_id()
    for v, n in ((planes, words), (mask, nmask)):
        m._insert_decl([4 << 16 | OP_VARIABLE, m.add_type(OP_TYPE_POINTER, SC_WORKGROUP, m.add_type(OP_TYPE_ARRAY, u32, C(n))), v, SC_WORKGROUP])
    m.index()
    ent = m.entry
    ent += [planes, mask]; ent[0] = len(ent) << 16 | OP_ENTRY_POINT
    fns = []
    def val(ins, o, ty, *w):
        r = m.new_id(); ins.append([(len(w) + 3) << 16 | o, ty, r, *w]); return r
    def op(ins, o, *w): ins.append([(len(w) + 1) << 16 | o, *w])
    def loop(count, each):   # a function: for (i = the invocation's index; i < count; i += threads) each(ins, i)
        f = m.new_id(); ins = [[5 << 16 | OP_FUNCTION, void, f, 0, fvoid]]
        E, LH, LB, LC, LM = (m.new_id() for _ in range(5))
        op(ins, OP_LABEL, E); lid = val(ins, OP_LOAD, u32, lid_var); op(ins, OP_BRANCH, LH)
        op(ins, OP_LABEL, LH); i, nxt = m.new_id(), m.new_id()
        ins.append([7 << 16 | OP_PHI, u32, i, lid, E, nxt, LC])
        more = val(ins, OP_ULESS_THAN, bty, i, count)
        op(ins, OP_LOOP_MERGE, LM, LC, LOOP_DONT_UNROLL); op(ins, OP_BRANCH_CONDITIONAL, more, LB, LM)
        op(ins, OP_LABEL, LB); each(ins, i); op(ins, OP_BRANCH, LC)
        op(ins, OP_LABEL, LC); ins.append([5 << 16 | OP_IADD, u32, nxt, i, kth]); op(ins, OP_BRANCH, LH)
        op(ins, OP_LABEL, LM); op(ins, OP_RETURN); op(ins, OP_FUNCTION_END)
        fns.append(ins); return f
    def clear(ins, i): op(ins, OP_STORE, val(ins, OP_ACCESS_CHAIN, pw, mask, i), k0)
    init = loop(kn, clear)
    wt, vt = params[0][1], params[1][1]
    def flush_one(ins, i):
        T, S = m.new_id(), m.new_id()
        bits = val(ins, OP_LOAD, u32, val(ins, OP_ACCESS_CHAIN, pw, mask, val(ins, OP_SHR_LOGICAL, u32, i, k5)))
        bit = val(ins, OP_SHL_LOGICAL, u32, k1, val(ins, OP_BITWISE_AND, u32, i, k31))
        written = val(ins, OP_INOT_EQUAL, bty, val(ins, OP_BITWISE_AND, u32, bits, bit), k0)
        op(ins, OP_SELECTION_MERGE, S, 0); op(ins, OP_BRANCH_CONDITIONAL, written, T, S)
        op(ins, OP_LABEL, T)
        v = val(ins, OP_LOAD, u32, val(ins, OP_ACCESS_CHAIN, pw, planes, i))
        val(ins, OP_FUNCTION_CALL, void, store, i if wt == u32 else val(ins, OP_BITCAST, wt, i), v if vt == u32 else val(ins, OP_BITCAST, vt, v))
        op(ins, OP_BRANCH, S)
        op(ins, OP_LABEL, S)
    flush = loop(kw, flush_one)
    # the deferred store: (word, value) → the copy and the mask; a word outside the planes is dropped, as the original store drops it
    defer, pword, pval = m.new_id(), m.new_id(), m.new_id()
    ins = [[5 << 16 | OP_FUNCTION, void, defer, 0, body[0][4]], [3 << 16 | OP_FUNCTION_PARAMETER, wt, pword], [3 << 16 | OP_FUNCTION_PARAMETER, vt, pval]]
    E, T, M = m.new_id(), m.new_id(), m.new_id()
    op(ins, OP_LABEL, E)
    w_ = pword if wt == u32 else val(ins, OP_BITCAST, u32, pword)
    v_ = pval if vt == u32 else val(ins, OP_BITCAST, u32, pval)
    inside = val(ins, OP_ULESS_THAN, bty, w_, kw)
    op(ins, OP_SELECTION_MERGE, M, 0); op(ins, OP_BRANCH_CONDITIONAL, inside, T, M)
    op(ins, OP_LABEL, T)
    op(ins, OP_STORE, val(ins, OP_ACCESS_CHAIN, pw, planes, w_), v_)
    val(ins, OP_ATOMIC_OR, u32, val(ins, OP_ACCESS_CHAIN, pw, mask, val(ins, OP_SHR_LOGICAL, u32, w_, k5)), kscope, k0,
        val(ins, OP_SHL_LOGICAL, u32, k1, val(ins, OP_BITWISE_AND, u32, w_, k31)))
    op(ins, OP_BRANCH, M)
    op(ins, OP_LABEL, M); op(ins, OP_RETURN); op(ins, OP_FUNCTION_END)
    fns.append(ins)
    # the calls go to the deferred store; main clears the mask before the body's first barrier and hands the words over after its second
    n = 0
    for x in m.ins:
        if x[0] & 0xffff == OP_FUNCTION_CALL and x[3] == store: x[3] = defer; n += 1
    for f in fns: m.ins += f
    run = body_call(defer)
    if run is None: raise ValueError('defer_mesh_plane_stores: main no longer calls the deferred store')   # (it called the store just above)
    m.ins[run + 2:run + 2] = [[4 << 16 | OP_FUNCTION_CALL, void, m.new_id(), flush], barrier]
    m.ins[run - 1:run - 1] = [[4 << 16 | OP_FUNCTION_CALL, void, m.new_id(), init]]
    at = next(k for k, x in enumerate(m.ins) if x[0] & 0xffff == OP_NAME and x[1] == store)
    m.ins[at + 1:at + 1] = [[(2 + len(s)) << 16 | OP_NAME, f, *s] for f, s in ((defer, lit_string('mesh_plane_defer')), (flush, lit_string('mesh_plane_flush')),
                                                                                (init, lit_string('mesh_plane_clear')))]
    m.index()
    return {'calls': n, 'words': words, 'bytes': 4 * (words + nmask)}


def id_operands(x):
    """The words of instruction x that are ids it reads (not its result type and result, not its literals), as far as query_dim3 needs: m.uses() also counts literals,
    which in a module whose ids are small numbers matched loads and variables (a BuiltIn 26 decoration, a Lod mask of 2). From Banana Native #467 (MIT)"""
    op = x[0] & 0xffff
    if op <= 17 or 19 <= op <= 52 or 71 <= op <= 77 or op in (330, 331, 332): return ()   # debug, mode setting, types, constants, annotations
    if op == OP_COMPOSITE_EXTRACT: return x[3:4]
    if op in (OP_COMPOSITE_INSERT, 79): return x[3:5]   # OpVectorShuffle: then its component literals
    if op == OP_EXT_INST: return (x[3], *x[5:])
    if op == OP_LOAD: return x[3:4]
    if op == OP_STORE: return x[1:3]
    if op == OP_VARIABLE: return x[4:5]
    if op == OP_FUNCTION: return x[4:5]
    if op == 247: return x[1:2]   # OpSelectionMerge
    if op == 246: return x[1:3]   # OpLoopMerge
    if op == 250: return x[1:4]   # OpBranchConditional: then its weights
    if op == 251: return (x[1], x[2], *x[4::2])   # OpSwitch: (literal, label) pairs
    if op in (87, 88, 91, 92, 95, OP_IMAGE_READ): return (x[3], x[4], *x[6:])   # an image, a coordinate, then a mask and its ids (95: OpImageFetch)
    if op in (89, 90, 93, 94, 96, 97): return (x[3], x[4], x[5], *x[7:])   # with a Dref or a component
    if op == OP_IMAGE_WRITE: return (x[1], x[2], x[3], *x[5:])
    if 349 <= op <= 363 or 364 <= op <= 366: return (x[3], *x[5:])   # OpGroupNonUniform arithmetic: a scope, a group operation literal
    if op in (OP_LABEL, 249, 253, 254, 255, 252, 224, 225): return x[1:]   # no result type: OpBranch, returns, kills, barriers
    return x[3:]


def _decl_deps(x):
    """Operand IDs referenced by a SPIR-V type or constant declaration (excluding literals)."""
    op = x[0] & 0xffff
    if 19 <= op <= 38:
        if op in (OP_TYPE_VECTOR, 24, OP_TYPE_IMAGE, OP_TYPE_SAMPLED_IMAGE, OP_TYPE_RUNTIME_ARRAY):
            return (x[2],) if len(x) > 2 else ()
        if op == OP_TYPE_ARRAY:
            return tuple(x[2:4])
        if op in (OP_TYPE_STRUCT, 33):
            return tuple(x[2:])
        if op == OP_TYPE_POINTER:
            return (x[3],) if len(x) > 3 else ()
        return ()
    if 41 <= op <= 52:
        if op in (44, 51):
            return (x[1], *x[3:])
        if op == 52:
            return (x[1], *x[4:])
        return (x[1],)
    return ()


def types_before_globals(m, made):
    """Type and constant declarations in m.ins[gv:fn] needed by `made` (and their transitive dependencies) move before the first global variable in topological order."""
    fn = next(k for k, x in enumerate(m.ins) if x[0] & 0xffff == OP_FUNCTION)
    gv = next((k for k in range(fn) if m.ins[k][0] & 0xffff == OP_VARIABLE), fn)
    if gv == fn:
        return
    decls = {}
    for idx, x in enumerate(m.ins[gv:fn]):
        op = x[0] & 0xffff
        if 19 <= op <= 38:
            decls[x[1]] = (idx, x)
        elif 41 <= op <= 52:
            decls[x[2]] = (idx, x)
    want = set(made) & set(decls)
    if not want:
        return
    queue = list(want)
    while queue:
        rid = queue.pop()
        for dep in _decl_deps(decls[rid][1]):
            if dep in decls and dep not in want:
                want.add(dep)
                queue.append(dep)
    deps_of = {}
    rdeps = {rid: [] for rid in want}
    for rid in want:
        ds = list(dict.fromkeys(d for d in _decl_deps(decls[rid][1]) if d in want and d != rid))
        deps_of[rid] = len(ds)
        for d in ds:
            rdeps[d].append(rid)
    heap = [(decls[rid][0], rid) for rid in want if deps_of[rid] == 0]
    heapq.heapify(heap)
    ordered, hoisted = [], set()
    while heap:
        _, rid = heapq.heappop(heap)
        ordered.append(decls[rid][1])
        hoisted.add(rid)
        for dep_by in rdeps[rid]:
            deps_of[dep_by] -= 1
            if deps_of[dep_by] == 0:
                heapq.heappush(heap, (decls[dep_by][0], dep_by))
    if len(hoisted) < len(want):
        for rid in sorted(want - hoisted, key=lambda r: decls[r][0]):
            ordered.append(decls[rid][1])
    hoist_idxs = {decls[rid][0] for rid in want}
    rest = [x for idx, x in enumerate(m.ins[gv:fn]) if idx not in hoist_idxs]
    m.ins[gv:fn] = ordered + rest


OP_IMAGE, OP_IMAGE_QUERY_SIZE_LOD, OP_IMAGE_QUERY_SIZE = 100, 103, 104


def query_dim3(m, vids):
    """A 2D texture slot (vids: the build's candidates, whose handle word the shader also binds as a 3D image or texture: vk_android_build.py query_3d_slots) read only by
    size queries whose x and y alone are used becomes 3D. A size query (TXQ) answers what the bound texture is, so the translator, with no type answer, declares the slot 2D;
    on Vulkan a 3D texture has no view for a 2D slot and the query reads 0. Banana Native #467 (MIT): Orbitals' compute cea444eb38c3c1db sized the 144x128x64 volume it
    writes through such a slot, and wrote nothing (the level's walls and ground read the empty volume and came out black). A 3D size has x and y where a 2D size has them.
    → the number of slots retyped"""
    uses = m.uses(); n = 0; made = set()
    for vid in vids:
        if vid not in m.vars: continue
        ptr, sc = m.vars[vid]; t = m.pointee(ptr)[1]; comb = m.op(t) == OP_TYPE_SAMPLED_IMAGE; img = m.types[t][2] if comb else t
        if m.op(img) != OP_TYPE_IMAGE: continue
        st, dim, depth, arr, ms, sampled, fmt = m.types[img][2:9]
        if dim != 1 or arr or ms: continue
        loads, images, queries, ok = [], [], [], True
        for k in uses.get(vid, ()):
            y = m.ins[k]
            if vid not in id_operands(y): continue   # (uses() also counts literals and the declaration)
            if y[0] & 0xffff != OP_LOAD or y[3] != vid: ok = False; break
            loads.append(y)
        for src, kids in ((loads, images), (images, None)):   # a load (its OpImage when combined), then the queries on it
            for s in src if ok else ():
                for k in uses.get(s[2], ()):
                    y = m.ins[k]; op = y[0] & 0xffff
                    if y is s or s[2] not in id_operands(y): continue
                    if kids is not None and comb and op == OP_IMAGE and y[3] == s[2]: kids.append(y)
                    elif (kids is None or not comb) and op in (OP_IMAGE_QUERY_SIZE_LOD, OP_IMAGE_QUERY_SIZE) and y[3] == s[2]: queries.append(y)
                    else: ok = False
        for q in queries if ok else ():
            for k in uses.get(q[2], ()):
                y = m.ins[k]
                if y is q or q[2] not in id_operands(y): continue
                if not (y[0] & 0xffff == OP_COMPOSITE_EXTRACT and y[3] == q[2] and len(y) == 5 and y[4] < 2): ok = False
        if not ok or not queries: continue
        img3 = m.add_type(OP_TYPE_IMAGE, st, 2, depth, 0, 0, sampled, fmt); t3 = m.add_type(OP_TYPE_SAMPLED_IMAGE, img3) if comb else img3
        p3 = m.add_type(OP_TYPE_POINTER, SC_UNIFORM_CONSTANT, t3); made |= {img3, t3, p3}
        for x in m.ins:
            if x[0] & 0xffff == OP_VARIABLE and x[2] == vid: x[1] = p3
        m.vars[vid] = (p3, sc)
        for ld in loads: ld[1] = t3
        for im in images: im[1] = img3
        for q in queries: v3 = m.add_type(OP_TYPE_VECTOR, m.types[q[1]][2], 3); made.add(v3); q[1] = v3
        n += 1; uses = m.uses()
    if n: types_before_globals(m, made)
    return n
