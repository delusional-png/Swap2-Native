#!/usr/bin/env python3
"""Game-agnostic Switch 2 -> Android (Snapdragon 8 Gen 3 / Adreno 750 / 12 GB RAM)
Core Architecture Analyzer & Router for Swap2-Native.

Stdlib Python 3 only; zero external dependencies; zero hardcoded game logic.

CLI modes:
  1) Single game pack:
     python3 scripts/sd8g3_core_analyzer.py --pack <pack_dir> [--driver turnip|qualcomm] [--write-env <out_env.txt>]
  2) Batch all packs:
     python3 scripts/sd8g3_core_analyzer.py --all-packs <packs_root_dir> [--driver turnip|qualcomm]
  3) Log forensics (combinable with --pack):
     python3 scripts/sd8g3_core_analyzer.py --log <run.log> [--pack <pack_dir>] [--driver turnip|qualcomm] [--write-env <out_env.txt>]
  4) Self-test:
     python3 scripts/sd8g3_core_analyzer.py --self-test
"""

from __future__ import annotations

import argparse
import collections
import glob
import mmap
import re
import shutil
import statistics
import struct
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

# ---------------------------------------------------------------------------
# Hardware & Swap2-Native Platform Constants (SD 8 Gen 3 / Adreno 750 / 12 GB)
# ---------------------------------------------------------------------------

SD8G3_MEM_TOTAL_MIB = 11520          # Typical 12 GB Android MemTotal (~11.25 GiB)
SD8G3_MEM_AVAIL_ASSUMED_MIB = 6400   # Conservative clean-boot MemAvailable
VKTL_FLOOR_MIB = 512                 # dm/gfx/vk_android/vka_texlimit.h VKTL_FLOOR
IMAGE_CACHE_FLOOR_MIB = 1280         # Target floor when MemAvailable permits
ADRENO750_SHARED_MAX = 32768         # DMSH_VK_SHARED_MAX / maxComputeSharedMemorySize
ADRENO750_WARP_LANES = (64, 128)     # Adreno 750 subgroup sizes vs 32-lane NVN/Ampere

SD8G3_TOPOLOGY = {
    'little': {'mask': 0x03, 'cpus': '0-1', 'arch': 'Cortex-A520', 'role': 'background PSO compile / fileback (DM_VK_ADPF_BG)'},
    'mid':    {'mask': 0x7C, 'cpus': '2-6', 'arch': 'Cortex-A720', 'role': 'encoder thread (DM_VK_AFF_ENC) / audio / guest workers'},
    'prime':  {'mask': 0x80, 'cpus': '7',   'arch': 'Cortex-X4',   'role': 'replay thread (DM_VK_AFF_REPLAY)'},
    'fast':   {'mask': 0xFC, 'cpus': '2-7', 'arch': 'A720+X4',     'role': 'frame-critical threads (DM_VK_AFF_ALL)'},
}

# dmsh_abi_vk.h structs & constants
DMSH_VK_MAGIC = 0x4B56534D  # "MSVK"
DMSH_VK_VERSION = 1
VK_HEAD = struct.Struct('<II16s16s16s16sIIIIIIQQHH12s')
VK_ENTRY = struct.Struct('<QQBBHIIHH3HBBIIII8x')
VK_BIND = struct.Struct('<BBHBBHhHBBhHHI')
VK_MOD = struct.Struct('<IIIBBH')

STAGE_NAMES = {0: 'vs', 1: 'tcs', 2: 'tes', 3: 'gs', 4: 'fs', 5: 'cs', 6: 'ts', 7: 'ms'}
SPV_EXEC_MODELS = {0: 'vs', 1: 'tcs', 2: 'tes', 3: 'gs', 4: 'fs', 5: 'cs', 5364: 'ts', 5365: 'ms'}
SPV_MAGIC = 0x07230203

# SPIR-V opcodes & constants used in word-stream inspection
OP_ENTRY_POINT = 15
OP_EXEC_MODE = 16
OP_CAPABILITY = 17
OP_TYPE_VOID = 19
OP_TYPE_BOOL = 20
OP_TYPE_INT = 21
OP_TYPE_FLOAT = 22
OP_TYPE_VECTOR = 23
OP_TYPE_MATRIX = 24
OP_TYPE_ARRAY = 28
OP_TYPE_RUNTIME_ARRAY = 29
OP_TYPE_STRUCT = 30
OP_TYPE_POINTER = 32
OP_CONSTANT = 43
OP_SPEC_CONSTANT = 50
OP_VARIABLE = 59
OP_DECORATE = 71
OP_MEMBER_DECORATE = 72
OP_EXT_INST_IMPORT = 11
OP_EXT_INST = 12
OP_IMAGE_WRITE = 99
OP_FDIV = 136
OP_KILL = 252
OP_TERMINATE_INVOCATION = 4416
OP_DEMOTE_TO_HELPER = 5380
OP_STORE = 62
OP_COPY_MEMORY = 63
OP_COPY_MEMORY_SIZED = 64

SC_INPUT = 1
SC_UNIFORM = 2
SC_OUTPUT = 3
SC_WORKGROUP = 4
SC_STORAGE_BUFFER = 12
SC_PHYS_STORAGE_BUFFER = 5349

DEC_ARRAY_STRIDE = 6
DEC_BUILTIN = 11
DEC_OFFSET = 35
DEC_BINDING = 33
DEC_SET = 34
DEC_NON_UNIFORM = 5300

BI_FRAG_DEPTH = 22
BI_SAMPLE_MASK = 20
BI_STENCIL_REF = 5014
BI_SUBGROUP_SIZE = 36
BI_SUBGROUP_LOCAL_ID = 41

EXEC_EARLY_FRAG_TESTS = 9
EXEC_DEPTH_REPLACING = 12
EXEC_DEPTH_MODES = (12, 14, 15, 16)

GLSL_STD_POW = 26
GLSL_STD_LOG = 28
GLSL_STD_LOG2 = 30
GLSL_STD_SQRT = 31
GLSL_STD_INVSQRT = 32

KIND_TEX_POOL = 18
KIND_SAMP_POOL = 19
KIND_SHARED_SPILL = 22

SEV_ORDER = {'GREEN': 0, 'YELLOW': 1, 'RED': 2}


def worst_sev(*sevs: str) -> str:
    return max(sevs, key=lambda s: SEV_ORDER.get(s, 0)) if sevs else 'GREEN'


def repo_root_from_script() -> Path:
    return Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Repo HLE & NVN Symbol Indexer (grounded in dm/host & dm/gfx/nvn)
# ---------------------------------------------------------------------------

@dataclass
class HookInfo:
    file: str
    line: int
    kind: str
    is_stub: bool = False
    note: str = ''


@dataclass
class RepoIndex:
    root: Path
    hle_hooks: dict[str, HookInfo] = field(default_factory=dict)
    nvn_impls: dict[str, HookInfo] = field(default_factory=dict)
    nvn_nops: set[str] = field(default_factory=set)
    nvn_all: set[str] = field(default_factory=set)


_RE_HLE = re.compile(r'\b(HLE(?:_FORCE(?:_BIG)?)?)\(\s*"([^"]+)"')
_RE_LIBC = re.compile(r'\bL\((\w+)\)')
_RE_NVN = re.compile(r'\b(NVN(?:_NOPROTO)?)\(\s*(\w+)\s*,')
_STUB_MARKERS = (
    '[RED]',
    'not served',
    'not implemented',
    'not supported',
    'unavailable',
    'returns an error',
    'no ray tracing',
    'ignored by the host',
    'does not play movies',
    'no sensor on the host',
    'no mouse on the host',
    'no microphone',
)


def _body_is_stub(text: str, start_idx: int) -> tuple[bool, str]:
    snippet = text[start_idx:start_idx + 900]
    next_hook = snippet.find('\nHLE', 10)
    if next_hook > 0:
        snippet = snippet[:next_hook]
    low = snippet.lower()
    for m in _STUB_MARKERS:
        if m.lower() in low:
            return True, m
    if 'RES_FAIL' in snippet or 'NV_ERR' in snippet:
        if 'return RES_FAIL' in snippet or 'return NV_ERR' in snippet:
            return True, 'returns error'
    return False, ''


def build_repo_index(root: Path) -> RepoIndex:
    idx = RepoIndex(root=root)
    c_globs = [
        str(root / 'dm/host/*.c'),
        str(root / 'dm/host/android/*.c'),
        str(root / 'dm/gfx/*.c'),
        str(root / 'dm/gfx/nvn/*.c'),
    ]
    files = sorted({Path(p) for pat in c_globs for p in glob.glob(pat)})
    for path in files:
        rel = str(path.relative_to(root))
        try:
            text = path.read_text(encoding='utf-8', errors='replace')
        except OSError:
            continue
        lines_nl = [m.start() for m in re.finditer(r'\n', text)]

        def line_of(pos: int, _nl=lines_nl) -> int:
            # Binary search line number (1-based)
            lo, hi = 0, len(_nl)
            while lo < hi:
                mid = (lo + hi) // 2
                if _nl[mid] < pos:
                    lo = mid + 1
                else:
                    hi = mid
            return lo + 1

        for m in _RE_HLE.finditer(text):
            kind, sym = m.group(1), m.group(2)
            is_stub, note = _body_is_stub(text, m.start())
            idx.hle_hooks[sym] = HookInfo(rel, line_of(m.start()), kind, is_stub, note)

        if path.name == 'hle_table.c':
            for m in _RE_LIBC.finditer(text):
                sym = m.group(1)
                idx.hle_hooks[sym] = HookInfo(rel, line_of(m.start()), 'LIBC', False, '')

        if path.name == 'hle_nvn.c':
            for m in _RE_NVN.finditer(text):
                kind, sym = m.group(1), m.group(2)
                is_stub, note = _body_is_stub(text, m.start())
                idx.nvn_impls[sym] = HookInfo(rel, line_of(m.start()), kind, is_stub, note)
            nm = re.search(r'g_nops\[\]\s*=\s*\{([^}]+)\}', text, re.S)
            if nm:
                for n in re.findall(r'"(nvn\w+)"', nm.group(1)):
                    idx.nvn_nops.add(n)
                    idx.nvn_impls.setdefault(n, HookInfo(rel, line_of(nm.start()), 'NOP', False, 'empty op'))

    names_txt = root / 'dm/gfx/nvn/names.txt'
    if names_txt.is_file():
        idx.nvn_all = {
            ln.strip() for ln in names_txt.read_text(encoding='utf-8', errors='replace').splitlines() if ln.strip()
        }
    return idx


# ---------------------------------------------------------------------------
# Binary Parser (patched.bin / MOD0 / NRO0 / uncompressed NSO0 / ELF64)
# ---------------------------------------------------------------------------

@dataclass
class ModuleAnalysis:
    name: str
    fmt: str
    size_bytes: int
    defined_syms: set[str] = field(default_factory=set)
    undefined_imports: set[str] = field(default_factory=set)
    nvn_strings: set[str] = field(default_factory=set)
    nnsdk_ver: str = ''
    nnsdk_major: int = 0
    is_ounce: bool = False
    engine_hints: dict[str, int] = field(default_factory=dict)
    middleware_hints: set[str] = field(default_factory=set)
    notes: list[str] = field(default_factory=list)


_RE_NNSDK = re.compile(rb'NintendoSDK[_ ]nnSdk-(?:Generic_)?(\d+)_(\d+)_(\d+)', re.I)
_RE_SPEC_OUNCE = re.compile(rb'spec:\s*Ounce', re.I)
_RE_NVN_STR = re.compile(rb'\bnvn[A-Z][A-Za-z0-9_]{3,80}\b')
_RE_UE_VER = re.compile(rb'\+\+UE([45])\+Release-(\d+\.\d+(?:\.\d+)?)')
_RE_UNITY_VER = re.compile(rb'\b((?:20\d\d|6000)\.\d+\.\d+[a-z]\d+)\b')


def _parse_mod0_dynsyms(buf: bytes | mmap.mmap) -> tuple[set[str], set[str]]:
    defined: set[str] = set()
    undef: set[str] = set()
    if len(buf) < 0x20:
        return defined, undef
    mod0 = struct.unpack_from('<I', buf, 4)[0]
    if mod0 + 0x1C > len(buf) or buf[mod0:mod0 + 4] != b'MOD0':
        return defined, undef
    dyn_rel = struct.unpack_from('<i', buf, mod0 + 4)[0]
    dyn = mod0 + dyn_rel
    if dyn < 0 or dyn + 16 > len(buf):
        return defined, undef
    tags: dict[int, int] = {}
    for i in range(4096):
        off = dyn + i * 16
        if off + 16 > len(buf):
            break
        t, v = struct.unpack_from('<qQ', buf, off)
        if t == 0:
            break
        tags.setdefault(t, v)
    if 5 not in tags or 6 not in tags:
        return defined, undef
    strtab, symtab = tags[5], tags[6]
    if symtab >= len(buf) or strtab >= len(buf):
        return defined, undef
    if 4 in tags and tags[4] + 8 <= len(buf):
        n = struct.unpack_from('<I', buf, tags[4] + 4)[0]
    elif strtab > symtab:
        n = (strtab - symtab) // 24
    else:
        return defined, undef
    n = min(n, (len(buf) - symtab) // 24)
    for i in range(1, n):
        name_off, info, _other, shndx, _val, _sz = struct.unpack_from('<IBBHQQ', buf, symtab + i * 24)
        s_off = strtab + name_off
        if s_off >= len(buf):
            continue
        end = buf.find(b'\0', s_off)
        if end < 0:
            continue
        sym = bytes(buf[s_off:end]).decode('latin1', errors='replace')
        if not sym:
            continue
        if shndx != 0:
            defined.add(sym)
        else:
            bind = info >> 4
            if bind in (1, 2):  # STB_GLOBAL or STB_WEAK
                undef.add(sym)
    return defined, undef


def _parse_elf64_dynsyms(buf: bytes | mmap.mmap) -> tuple[set[str], set[str]]:
    defined: set[str] = set()
    undef: set[str] = set()
    if len(buf) < 64 or buf[:4] != b'\x7fELF' or buf[4] != 2:
        return defined, undef
    e_shoff = struct.unpack_from('<Q', buf, 40)[0]
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from('<HHH', buf, 58)
    if not e_shoff or e_shentsize < 64 or e_shoff + e_shnum * e_shentsize > len(buf):
        return defined, undef
    sections = []
    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        sh_name, sh_type, _flags, _addr, sh_off, sh_size, sh_link, _info, _align, sh_entsize = struct.unpack_from(
            '<IIQQQQIIQQ', buf, off
        )
        sections.append((sh_type, sh_off, sh_size, sh_link, sh_entsize))
    for sh_type, sh_off, sh_size, sh_link, sh_entsize in sections:
        if sh_type not in (2, 11):  # SHT_SYMTAB or SHT_DYNSYM
            continue
        if sh_link >= len(sections) or sh_entsize < 24:
            continue
        _, str_off, str_sz, _, _ = sections[sh_link]
        if sh_off + sh_size > len(buf) or str_off + str_sz > len(buf):
            continue
        cnt = sh_size // sh_entsize
        for j in range(1, cnt):
            name_off, info, _other, shndx, _val, _sz = struct.unpack_from('<IBBHQQ', buf, sh_off + j * sh_entsize)
            if name_off >= str_sz:
                continue
            s_off = str_off + name_off
            end = buf.find(b'\0', s_off, str_off + str_sz)
            if end < 0:
                end = str_off + str_sz
            sym = bytes(buf[s_off:end]).decode('latin1', errors='replace')
            if not sym:
                continue
            if shndx != 0:
                defined.add(sym)
            elif (info >> 4) in (1, 2):
                undef.add(sym)
    return defined, undef


def _load_uncompressed_nso(raw: bytes | mmap.mmap) -> tuple[bytes | None, str]:
    if len(raw) < 0x100 or raw[:4] != b'NSO0':
        return None, 'bad NSO0 header'
    flags = struct.unpack_from('<I', raw, 0x0C)[0]
    if flags & 7:
        kind = 'ZBIC/zstd' if (flags & (1 << 7)) else 'LZ4'
        return None, f'compressed NSO0 ({kind}; stdlib-only mode skips compressed NSO segments)'
    segs = [struct.unpack_from('<III', raw, 0x10 + i * 0x10) for i in range(3)]
    end = segs[2][1] + segs[2][2]
    if end > 512 * 1024 * 1024:
        return None, 'NSO0 span > 512 MiB'
    img = bytearray(end)
    for fo, mo, sz in segs:
        if fo + sz > len(raw):
            return None, 'truncated NSO0'
        img[mo:mo + sz] = raw[fo:fo + sz]
    return bytes(img), ''


def _scan_strings_and_markers(buf: bytes | mmap.mmap, mod: ModuleAnalysis) -> None:
    chunk_sz = 4 * 1024 * 1024
    overlap = 256
    n = len(buf)
    pos = 0
    # Engine & middleware markers matched on raw bytes (case-sensitive / quick substring checks)
    engine_markers = {
        'Unreal': (b'FUObjectArray', b'FRHITexture', b'FEngineLoop', b'UnrealEngine', b'++UE4+', b'++UE5+'),
        'Unity': (b'il2cpp_init', b'UnityEngine', b'GfxDeviceNVN', b'UnityPlayer'),
        'NintendoWare Bezel': (b'BezelEngine', b'nn::bezel', b'Bezel::'),
        'ModuleSystem': (b'ModuleSystem', b'nn::mod', b'CModuleSystem'),
        'Nintendo EPD (sead/agl/gsys)': (b'sead::', b'agl::', b'gsys::', b'al::'),
        'Koei Tecmo KTGL': (b'KTGL', b'ktgl::', b'CDeviceKTGL'),
        'Capcom RE Engine': (b'via::render', b'RE Engine'),
        'Ubisoft Snowdrop': (b'Snowdrop', b'MC_Gfx'),
    }
    mw_markers = {
        'FMOD': b'FMOD::',
        'Wwise': b'AK::SoundEngine',
        'CRIWARE': b'criAtom',
        'Havok': b'hkpWorld',
        'Oodle': b'OodleLZ_',
        'Bink': b'BinkOpen',
        'DLSS/NGX': b'NVSDK_NGX',
        'FSR': b'FidelityFX',
        'Mono/ecli': b'mono_jit_init',
    }
    while pos < n:
        end = min(n, pos + chunk_sz + overlap)
        chunk = bytes(buf[pos:end])
        if not mod.nnsdk_ver:
            m = _RE_NNSDK.search(chunk)
            if m:
                maj, mino, pat = int(m.group(1)), int(m.group(2)), int(m.group(3))
                mod.nnsdk_major = maj
                mod.nnsdk_ver = f'{maj}.{mino}.{pat}'
        if not mod.is_ounce and _RE_SPEC_OUNCE.search(chunk):
            mod.is_ounce = True
        for m in _RE_NVN_STR.finditer(chunk):
            mod.nvn_strings.add(m.group(0).decode('latin1'))
        if not any(k.startswith('Unreal ') for k in mod.engine_hints):
            um = _RE_UE_VER.search(chunk)
            if um:
                maj_s, ver_s = um.group(1).decode(), um.group(2).decode()
                ue_ver = ver_s if ver_s.startswith(f'{maj_s}.') else f'{maj_s}.{ver_s}'
                mod.engine_hints[f'Unreal {ue_ver}'] = mod.engine_hints.get('Unreal', 0) + 5
        if not any(k.startswith('Unity ') for k in mod.engine_hints):
            ym = _RE_UNITY_VER.search(chunk)
            if ym and b'Unity' in chunk:
                mod.engine_hints[f'Unity {ym.group(1).decode()}'] = mod.engine_hints.get('Unity', 0) + 5
        for eng, pats in engine_markers.items():
            hits = sum(1 for p in pats if p in chunk)
            if hits:
                mod.engine_hints[eng] = mod.engine_hints.get(eng, 0) + hits
        for mw, pat in mw_markers.items():
            if pat in chunk:
                mod.middleware_hints.add(mw)
        if end == n:
            break
        pos += chunk_sz


def analyze_binary(path: Path) -> ModuleAnalysis:
    size = path.stat().st_size
    mod = ModuleAnalysis(name=path.name, fmt='unknown', size_bytes=size)
    if size < 0x20:
        mod.notes.append('file too small')
        return mod
    with open(path, 'rb') as f:
        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            head = mm[:0x20]
            scan_buf: bytes | mmap.mmap = mm
            if head[:4] == b'\x7fELF':
                mod.fmt = 'ELF64'
                mod.defined_syms, mod.undefined_imports = _parse_elf64_dynsyms(mm)
                if not mod.defined_syms and not mod.undefined_imports:
                    mod.defined_syms, mod.undefined_imports = _parse_mod0_dynsyms(mm)
            elif head[:4] == b'NSO0':
                mod.fmt = 'NSO0'
                img, err = _load_uncompressed_nso(mm)
                if img is not None:
                    scan_buf = img
                    mod.defined_syms, mod.undefined_imports = _parse_mod0_dynsyms(img)
                else:
                    mod.notes.append(err)
            elif head[0x10:0x14] == b'NRO0':
                mod.fmt = 'NRO0'
                mod.defined_syms, mod.undefined_imports = _parse_mod0_dynsyms(mm)
            else:
                mod0_off = struct.unpack_from('<I', head, 4)[0]
                if mod0_off + 4 <= size and mm[mod0_off:mod0_off + 4] == b'MOD0':
                    mod.fmt = 'MOD0-image'
                    mod.defined_syms, mod.undefined_imports = _parse_mod0_dynsyms(mm)
                else:
                    mod.notes.append('unrecognized binary header; scanned strings only')
            _scan_strings_and_markers(scan_buf, mod)

    # Also infer engine from mangled symbols
    all_syms = mod.defined_syms | mod.undefined_imports
    for s in all_syms:
        if 'bezel' in s or 'Bezel' in s:
            mod.engine_hints['NintendoWare Bezel'] = mod.engine_hints.get('NintendoWare Bezel', 0) + 2
        if 'ModuleSystem' in s or 'nn2ro' in s:
            if 'ModuleSystem' in s:
                mod.engine_hints['ModuleSystem'] = mod.engine_hints.get('ModuleSystem', 0) + 2
        if 'il2cpp_' in s:
            mod.engine_hints['Unity'] = mod.engine_hints.get('Unity', 0) + 3
        if 'sead' in s and '_ZN4sead' in s:
            mod.engine_hints['Nintendo EPD (sead/agl/gsys)'] = mod.engine_hints.get('Nintendo EPD (sead/agl/gsys)', 0) + 2
        if 'nvn' in s and s.startswith('nvn'):
            mod.nvn_strings.add(s)
    return mod


def infer_engine(mods: list[ModuleAnalysis]) -> str:
    agg: collections.Counter[str] = collections.Counter()
    for m in mods:
        for k, v in m.engine_hints.items():
            agg[k] += v
    if not agg:
        return 'Custom / stripped symbols'
    ranked = [k for k, _ in agg.most_common()]
    # Prefer specific versioned Unreal/Unity label when present
    top = []
    for k in ranked:
        if k == 'Unreal' and any(x.startswith('Unreal ') for x in ranked):
            continue
        if k == 'Unity' and any(x.startswith('Unity ') for x in ranked):
            continue
        top.append(k)
        if len(top) >= 2:
            break
    return ' + '.join(top)


# ---------------------------------------------------------------------------
# SPIR-V & dmsh_vk.lib Binary Analyzer
# ---------------------------------------------------------------------------

@dataclass
class ShaderAudit:
    total_modules: int = 0
    decoded_modules: int = 0
    zstd_unavailable: int = 0
    header_subgroup_size: int = 0
    header_ssbo_align: int = 0
    stage_counts: dict[str, int] = field(default_factory=collections.Counter)
    # Adreno 750 physical limits & math checks
    lds_over_32k: list[tuple[str, int]] = field(default_factory=list)
    max_lds_bytes: int = 0
    shared_spill_entries: int = 0
    subgroup_shaders: int = 0
    quad_shuffle_shaders: int = 0
    subgroup_gs_shaders: int = 0
    fs_total: int = 0
    fs_kill_demote: int = 0
    fs_frag_depth: int = 0
    fs_mem_write: int = 0
    fs_elide_eligible: int = 0
    nan_sensitive_shaders: int = 0
    fdiv_ops: int = 0
    rcp_patterns: int = 0
    log_sqrt_ops: int = 0
    pool_fb_shaders: int = 0
    bindless_runtime_arrays: int = 0
    mesh_task_shaders: int = 0
    mesh_fallback_entries: int = 0
    float64_shaders: int = 0


def _decode_zstd(raw: bytes) -> bytes | None:
    try:
        from compression import zstd  # Python 3.14+ stdlib
        return zstd.decompress(raw)
    except Exception:
        pass
    zstd_bin = shutil.which('zstd')
    if zstd_bin:
        try:
            p = subprocess.run([zstd_bin, '-dc'], input=raw, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=15)
            if p.returncode == 0:
                return p.stdout
        except Exception:
            pass
    return None


def _spv_type_size(tid: int, types: dict[int, tuple[int, tuple[int, ...]]], consts: dict[int, int],
                   arr_strides: dict[int, int], member_offsets: dict[tuple[int, int], int], depth: int = 0) -> int:
    if depth > 16 or tid not in types:
        return 0
    op, args = types[tid]
    if op == OP_TYPE_INT or op == OP_TYPE_FLOAT:
        return max(1, args[0] // 8) if args else 4
    if op == OP_TYPE_BOOL:
        return 4
    if op == OP_TYPE_VECTOR:
        elem = _spv_type_size(args[0], types, consts, arr_strides, member_offsets, depth + 1)
        return elem * (args[1] if len(args) > 1 else 1)
    if op == OP_TYPE_MATRIX:
        col = _spv_type_size(args[0], types, consts, arr_strides, member_offsets, depth + 1)
        return col * (args[1] if len(args) > 1 else 1)
    if op == OP_TYPE_ARRAY:
        elem_sz = _spv_type_size(args[0], types, consts, arr_strides, member_offsets, depth + 1)
        stride = arr_strides.get(tid, elem_sz)
        cnt = consts.get(args[1], 1)
        return max(0, stride * cnt)
    if op == OP_TYPE_STRUCT:
        total = 0
        for idx_m, m_tid in enumerate(args):
            msz = _spv_type_size(m_tid, types, consts, arr_strides, member_offsets, depth + 1)
            off = member_offsets.get((tid, idx_m))
            if off is not None:
                total = max(total, off + msz)
            else:
                total += msz
        return total
    return 0


def analyze_spirv_words(words: list[int] | tuple[int, ...], label: str, audit: ShaderAudit) -> None:
    if len(words) < 5 or words[0] != SPV_MAGIC:
        return
    audit.decoded_modules += 1
    nw = len(words)
    types: dict[int, tuple[int, tuple[int, ...]]] = {}
    ptr_sc: dict[int, tuple[int, int]] = {}
    consts: dict[int, int] = {}
    arr_strides: dict[int, int] = {}
    member_offsets: dict[tuple[int, int], int] = {}
    workgroup_vars: list[tuple[int, int]] = []
    builtins: dict[int, int] = {}
    var_sc: dict[int, int] = {}
    var_set: dict[int, int] = {}
    glsl_ext_ids: set[int] = set()
    caps: set[int] = set()

    stage = 'unknown'
    has_depth_mode = False
    has_kill = False
    has_frag_depth = False
    has_mem_write = False
    has_subgroup = False
    has_quad = False
    has_bindless_pool = False
    has_runtime_arr = False
    fdiv_cnt = 0
    log_sqrt_cnt = 0
    rcp_cnt = 0
    const_float_one: set[int] = set()

    i = 5
    while i < nw:
        ins = words[i]
        op = ins & 0xFFFF
        wc = ins >> 16
        if wc == 0 or i + wc > nw:
            break
        if op == OP_ENTRY_POINT and wc >= 3:
            stage = SPV_EXEC_MODELS.get(words[i + 1], stage)
        elif op == OP_EXEC_MODE and wc >= 3:
            if words[i + 2] in EXEC_DEPTH_MODES:
                has_depth_mode = True
        elif op == OP_CAPABILITY and wc >= 2:
            c = words[i + 1]
            caps.add(c)
            if 61 <= c <= 68 or c in (4423, 4431):
                has_subgroup = True
            if c == 68:
                has_quad = True
        elif op == OP_EXT_INST_IMPORT and wc >= 3:
            # Check for "GLSL.std.450" (0x4C534C47 ...)
            if words[i + 2] == 0x4C534C47:
                glsl_ext_ids.add(words[i + 1])
        elif op == OP_DECORATE and wc >= 3:
            tid, dec = words[i + 1], words[i + 2]
            if dec == DEC_BUILTIN and wc >= 4:
                builtins[tid] = words[i + 3]
                if words[i + 3] in (BI_SUBGROUP_LOCAL_ID, BI_SUBGROUP_SIZE, 4416, 4417, 4418, 4419, 4420):
                    has_subgroup = True
            elif dec == DEC_ARRAY_STRIDE and wc >= 4:
                arr_strides[tid] = words[i + 3]
            elif dec == DEC_SET and wc >= 4:
                var_set[tid] = words[i + 3]
            elif dec == DEC_NON_UNIFORM:
                has_bindless_pool = True
        elif op == OP_MEMBER_DECORATE and wc >= 5:
            if words[i + 3] == DEC_OFFSET:
                member_offsets[(words[i + 1], words[i + 2])] = words[i + 4]
        elif op in (OP_TYPE_INT, OP_TYPE_FLOAT, OP_TYPE_BOOL, OP_TYPE_VECTOR, OP_TYPE_MATRIX,
                    OP_TYPE_ARRAY, OP_TYPE_STRUCT) and wc >= 2:
            types[words[i + 1]] = (op, tuple(words[i + 2:i + wc]))
        elif op == OP_TYPE_RUNTIME_ARRAY and wc >= 3:
            has_runtime_arr = True
            types[words[i + 1]] = (op, tuple(words[i + 2:i + wc]))
        elif op == OP_TYPE_POINTER and wc >= 4:
            ptr_sc[words[i + 1]] = (words[i + 2], words[i + 3])
        elif op == OP_CONSTANT and wc >= 4:
            consts[words[i + 2]] = words[i + 3]
            # IEEE-754 1.0f = 0x3F800000
            if words[i + 3] == 0x3F800000:
                const_float_one.add(words[i + 2])
        elif op == OP_VARIABLE and wc >= 4:
            pty, vid, sc = words[i + 1], words[i + 2], words[i + 3]
            var_sc[vid] = sc
            if sc == SC_WORKGROUP:
                workgroup_vars.append((vid, pty))
        elif op in (OP_KILL, OP_TERMINATE_INVOCATION, OP_DEMOTE_TO_HELPER):
            has_kill = True
        elif op == OP_IMAGE_WRITE:
            has_mem_write = True
        elif op in (OP_STORE, OP_COPY_MEMORY, OP_COPY_MEMORY_SIZED) and wc >= 2:
            ptr = words[i + 1]
            sc = ptr_sc.get(ptr, (-1, 0))[0]
            if sc < 0:
                sc = var_sc.get(ptr, -1)
            if sc in (SC_STORAGE_BUFFER, SC_PHYS_STORAGE_BUFFER, SC_UNIFORM):
                has_mem_write = True
        elif 228 <= op <= 242 or op in (5614, 5615, 6035):
            # Atomic operations
            has_mem_write = True
        elif 333 <= op <= 366:
            has_subgroup = True
            if op >= 362:
                has_quad = True
        elif op == OP_FDIV and wc >= 5:
            fdiv_cnt += 1
            if words[i + 3] in const_float_one:
                rcp_cnt += 1
        elif op == OP_EXT_INST and wc >= 5 and words[i + 3] in glsl_ext_ids:
            eop = words[i + 4]
            if eop in (GLSL_STD_LOG, GLSL_STD_LOG2, GLSL_STD_SQRT, GLSL_STD_INVSQRT, GLSL_STD_POW):
                log_sqrt_cnt += 1
        i += wc

    audit.stage_counts[stage] += 1
    if stage in ('ts', 'ms') or 5283 in caps:
        audit.mesh_task_shaders += 1
    if 10 in caps:
        audit.float64_shaders += 1
    if has_subgroup:
        audit.subgroup_shaders += 1
        if stage == 'gs':
            audit.subgroup_gs_shaders += 1
    if has_quad:
        audit.quad_shuffle_shaders += 1
    if has_runtime_arr:
        audit.bindless_runtime_arrays += 1
    if has_bindless_pool or any(s == 1 for s in var_set.values()):
        audit.pool_fb_shaders += 1

    # Compute total Workgroup shared memory bytes
    lds_bytes = 0
    for _vid, pty in workgroup_vars:
        if pty in ptr_sc:
            _, pointee = ptr_sc[pty]
            lds_bytes += _spv_type_size(pointee, types, consts, arr_strides, member_offsets)
    if lds_bytes > audit.max_lds_bytes:
        audit.max_lds_bytes = lds_bytes
    if lds_bytes > ADRENO750_SHARED_MAX:
        audit.lds_over_32k.append((label, lds_bytes))

    # Fragment shader FS_ELIDE classification
    if stage == 'fs':
        audit.fs_total += 1
        for vid, bi in builtins.items():
            if var_sc.get(vid) == SC_OUTPUT and bi in (BI_FRAG_DEPTH, BI_SAMPLE_MASK, BI_STENCIL_REF):
                has_frag_depth = True
        if has_depth_mode:
            has_frag_depth = True
        if has_kill:
            audit.fs_kill_demote += 1
        if has_frag_depth:
            audit.fs_frag_depth += 1
        if has_mem_write:
            audit.fs_mem_write += 1
        if not has_kill and not has_frag_depth and not has_mem_write:
            audit.fs_elide_eligible += 1

    if fdiv_cnt or log_sqrt_cnt or rcp_cnt:
        audit.nan_sensitive_shaders += 1
        audit.fdiv_ops += fdiv_cnt
        audit.rcp_patterns += rcp_cnt
        audit.log_sqrt_ops += log_sqrt_cnt


def analyze_dmsh_vk_lib(lib_path: Path, audit: ShaderAudit) -> list[str]:
    notes: list[str] = []
    size = lib_path.stat().st_size
    if size < VK_HEAD.size:
        notes.append(f'{lib_path.name}: shorter than header')
        return notes
    with open(lib_path, 'rb') as f:
        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            (magic, ver, _chain, _vkc, _game, _inputs, ne, eo, nb, bo, nm, mo,
             blob_off, _blob_size, sg, sa, _abi) = VK_HEAD.unpack_from(mm, 0)
            if magic != DMSH_VK_MAGIC or ver != DMSH_VK_VERSION:
                notes.append(f'{lib_path.name}: unexpected magic/version ({magic:#x}/{ver})')
                return notes
            audit.header_subgroup_size = sg
            audit.header_ssbo_align = sa
            if eo + ne * VK_ENTRY.size > size or bo + nb * VK_BIND.size > size or mo + nm * VK_MOD.size > size:
                notes.append(f'{lib_path.name}: table bounds exceed file size')
                return notes

            for ei in range(ne):
                (key, _vin_t, st, nmods, flags, mod_idx, bind_idx, bind_cnt,
                 _fout_t, _lx, _ly, _lz, _fm, _um, shared, _c1o, _c1l, _vmask) = VK_ENTRY.unpack_from(
                    mm, eo + ei * VK_ENTRY.size
                )
                key_hex = f'{key:016x}'
                if shared > audit.max_lds_bytes:
                    audit.max_lds_bytes = shared
                if shared > ADRENO750_SHARED_MAX:
                    audit.lds_over_32k.append((f'{key_hex}(entry)', shared))
                if flags & 16384:  # DMSH_VK_F_MESH_FALLBACK
                    audit.mesh_fallback_entries += 1

                entry_has_pool = False
                for bi in range(bind_cnt):
                    b_off = bo + (bind_idx + bi) * VK_BIND.size
                    kind = mm[b_off]
                    if kind == KIND_SHARED_SPILL:
                        audit.shared_spill_entries += 1
                    elif kind in (KIND_TEX_POOL, KIND_SAMP_POOL):
                        entry_has_pool = True
                if entry_has_pool and nmods == 0:
                    audit.pool_fb_shaders += 1

                for mi in range(nmods):
                    m_off = mo + (mod_idx + mi) * VK_MOD.size
                    off_lo, spv_sz, stored_sz, variant, codec, off_hi = VK_MOD.unpack_from(mm, m_off)
                    audit.total_modules += 1
                    if variant in (5, 6):  # DMSH_VK_MOD_MESH_COMPUTE / VERTEX
                        audit.mesh_fallback_entries += 1
                    abs_off = blob_off + ((off_hi << 32) | off_lo)
                    if abs_off + stored_sz > size:
                        continue
                    raw = bytes(mm[abs_off:abs_off + stored_sz])
                    if codec == 1:
                        dec = _decode_zstd(raw)
                        if dec is None:
                            audit.zstd_unavailable += 1
                            continue
                        raw = dec
                    if len(raw) >= 20 and len(raw) % 4 == 0:
                        words = struct.unpack(f'<{len(raw) // 4}I', raw)
                        analyze_spirv_words(words, f'{key_hex}:v{variant}', audit)
                    if mi > 0:
                        # Count entry-level stats once on base variant when possible
                        pass
                if ne > 0 and st in STAGE_NAMES and nmods == 0:
                    audit.stage_counts[STAGE_NAMES[st]] += 1
    return notes


def analyze_shader_dir(paths: list[Path]) -> tuple[ShaderAudit, list[str]]:
    audit = ShaderAudit()
    notes: list[str] = []
    for p in paths:
        if p.name == 'dmsh_vk.lib':
            notes.extend(analyze_dmsh_vk_lib(p, audit))
        elif p.suffix == '.spv':
            raw = p.read_bytes()
            audit.total_modules += 1
            if len(raw) >= 20 and len(raw) % 4 == 0:
                words = struct.unpack(f'<{len(raw) // 4}I', raw)
                analyze_spirv_words(words, p.name, audit)
    return audit, notes


# ---------------------------------------------------------------------------
# Pack Metadata & Profile Loader
# ---------------------------------------------------------------------------

@dataclass
class PackInfo:
    pack_dir: Path
    title_id: str = ''
    name: str = ''
    version: str = ''
    modules: list[str] = field(default_factory=list)
    profile: dict[str, str] = field(default_factory=dict)
    module_files: list[Path] = field(default_factory=list)
    shader_files: list[Path] = field(default_factory=list)


def _read_kv_tsv(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in path.read_text(encoding='utf-8', errors='replace').splitlines():
        s = line.strip()
        if not s or s.startswith('#'):
            continue
        parts = s.split('\t')
        if len(parts) >= 2:
            k = parts[0].strip().lower()
            v = '\t'.join(parts[1:]).strip()
            out[k] = v
    return out


def load_pack(pack_dir: Path) -> PackInfo:
    info = PackInfo(pack_dir=pack_dir)
    pack_tsv = pack_dir / 'pack.tsv'
    if pack_tsv.is_file():
        kv = _read_kv_tsv(pack_tsv)
        info.title_id = kv.get('title_id', '')
        info.name = kv.get('name', '')
        info.version = kv.get('version', '')
        if kv.get('modules'):
            info.modules = kv['modules'].split()
        if kv.get('shaders'):
            sp = pack_dir / kv['shaders']
            if sp.is_file():
                info.shader_files.append(sp)

    for cand in ('game_profile.tsv', 'game.tsv'):
        gp = pack_dir / cand
        if gp.is_file():
            for k, v in _read_kv_tsv(gp).items():
                info.profile.setdefault(k, v)

    info.title_id = info.title_id or info.profile.get('title_id', '') or info.profile.get('id', '') or pack_dir.name
    info.name = info.name or info.profile.get('name', '') or info.title_id

    # Discover binaries
    seen_mods: set[Path] = set()
    for pat in ('*.patched.bin', '*.nso', '*.nro', '*.elf', 'main', 'sdk', 'subsdk*'):
        for p in sorted(pack_dir.glob(pat)):
            if p.is_file() and p not in seen_mods:
                seen_mods.add(p)
                info.module_files.append(p)
    exefs = pack_dir / 'exefs'
    if exefs.is_dir():
        for p in sorted(exefs.iterdir()):
            if p.is_file() and p.suffix not in ('.npdm', '.tsv', '.txt') and p not in seen_mods:
                seen_mods.add(p)
                info.module_files.append(p)

    # Discover shaders (dmsh_vk.lib and .spv)
    seen_sh = set(info.shader_files)
    for p in sorted(pack_dir.rglob('dmsh_vk.lib')):
        if p not in seen_sh:
            seen_sh.add(p)
            info.shader_files.append(p)
    for p in sorted(pack_dir.rglob('*.spv')):
        if p not in seen_sh:
            seen_sh.add(p)
            info.shader_files.append(p)
    return info


def parse_int_auto(val: str | None, default: int = 0) -> int:
    if not val:
        return default
    try:
        return int(val.strip().split()[0], 0)
    except ValueError:
        return default


# ---------------------------------------------------------------------------
# Log Forensics Analyzer
# ---------------------------------------------------------------------------

@dataclass
class LogForensics:
    log_path: Path
    title_id: str = ''
    driver_info: str = ''
    driver_kind: str = ''
    ram_gib: float = 0.0
    android_sdk: int = 0
    # Timing samples
    fps_samples: list[float] = field(default_factory=list)
    gpu_p50_ms: list[float] = field(default_factory=list)
    gpu_p90_ms: list[float] = field(default_factory=list)
    replay_ms: list[float] = field(default_factory=list)
    replay_cpu_ms: list[float] = field(default_factory=list)
    enc_drain_ms: list[float] = field(default_factory=list)
    present_ms: list[float] = field(default_factory=list)
    passes_per_frame: list[int] = field(default_factory=list)
    barriers_per_frame: list[int] = field(default_factory=list)
    draws_per_frame: list[int] = field(default_factory=list)
    full_game_barriers_per_frame: list[float] = field(default_factory=list)
    # Anomalies
    overlapping_storage_images: list[str] = field(default_factory=list)
    zero_shared_unowned_writes: list[str] = field(default_factory=list)
    fs_elided_pipelines: int = 0
    depth_not_stored_passes: list[float] = field(default_factory=list)
    gpu_hangs: int = 0
    sync_timeouts: int = 0
    # Memory
    placed_pools_gib: float = 0.0
    vma_maps_used: int = 0
    vma_maps_max: int = 0
    major_faults_max: int = 0
    map_phys_refused: int = 0
    fileback_lines: list[str] = field(default_factory=list)
    low_ram_status: str = ''
    # Upscaling & pacing
    window_fps: int = 0
    present_intervals: list[int] = field(default_factory=list)
    dlss_lines: list[str] = field(default_factory=list)
    lsfg_lines: list[str] = field(default_factory=list)
    gpu_floor_lines: list[str] = field(default_factory=list)
    # Audio
    audio_underruns: int = 0
    audio_zero_pad_ms: float = 0.0
    audio_silent_sink: int = 0
    audio_red_lines: list[str] = field(default_factory=list)
    audren_lines: list[str] = field(default_factory=list)
    # Video
    video_red_lines: list[str] = field(default_factory=list)
    video_lines: list[str] = field(default_factory=list)
    native_img_missing: int = 0
    # Input / Services / Thermal
    thermal_max: int = 0
    headroom_min: float = 1.0
    unimpl_nvn: set[str] = field(default_factory=set)
    missing_services: set[str] = field(default_factory=set)
    red_lines: list[str] = field(default_factory=list)


_RE_PACE = re.compile(
    r'pace up to frame \d+.*?interval (\d+).*?([\d.]+) fps; GPU busy p50/p90 ([\d.]+)/([\d.]+) ms.*?'
    r'replay recording ([\d.]+) ms a frame \(its CPU ([\d.]+)\), (\d+) draws'
)
_RE_PACE_COST = re.compile(
    r'pace cost up to frame \d+.*?encoder drain ([\d.]+).*?vkQueuePresentKHR ([\d.]+).*?'
    r'passes [\d.]+ \((\d+)\), barriers [\d.]+ \((\d+)\)'
)
_RE_GBAR_STATS = re.compile(r'game barriers outside a draw pass per frame:\s*([\d.]+) full')
_RE_READINESS = re.compile(r'\[readiness\]\s*([0-9A-Fa-f]{16}):.*?RAM ([\d.]+) GiB, Android SDK (\d+)')
_RE_DRIVER = re.compile(r'\[vk\] driver:\s*(.+)')
_RE_THERMAL = re.compile(r'thermal (?:status )?(\d+), headroom ([\d.]+)')
_RE_AUDIO_CB = re.compile(r'audio #\d+ device callbacks .*?(\d+) underruns, ([\d.]+) ms zero-padded')
_RE_MAPS = re.compile(r'memory maps:\s*(\d+) of (\d+)')
_RE_PLACED = re.compile(r'([\d.]+) GiB of memory pools is placed Vulkan memory')
_RE_MAJFLT = re.compile(r'page faults (\d+) major')
_RE_UNIMPL_NVN = re.compile(r'NVN unimplemented function called:\s*(\S+)')
_RE_SVC_CONNECT = re.compile(r'sf: the game connects to service (\S+)')
_RE_FS_ELIDE = re.compile(r'pixel shaders left out:\s*(\d+) pipelines')
_RE_DEPTH_NONE = re.compile(r'passes with their depth not stored per frame:\s*([\d.]+)')


def analyze_log(log_path: Path) -> LogForensics:
    lf = LogForensics(log_path=log_path)
    with open(log_path, encoding='utf-8', errors='replace') as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            if '[RED]' in line and len(lf.red_lines) < 200:
                lf.red_lines.append(line)

            if m := _RE_READINESS.search(line):
                lf.title_id = m.group(1).upper()
                lf.ram_gib = float(m.group(2))
                lf.android_sdk = int(m.group(3))
            if m := _RE_DRIVER.search(line):
                lf.driver_info = m.group(1)
                low = lf.driver_info.lower()
                if 'turnip' in low or 'purple' in low or 'driver id 18' in low:
                    lf.driver_kind = 'turnip'
                elif 'qualcomm' in low or 'driver id 8' in low:
                    lf.driver_kind = 'qualcomm'

            if m := _RE_PACE.search(line):
                lf.present_intervals.append(int(m.group(1)))
                lf.fps_samples.append(float(m.group(2)))
                lf.gpu_p50_ms.append(float(m.group(3)))
                lf.gpu_p90_ms.append(float(m.group(4)))
                lf.replay_ms.append(float(m.group(5)))
                lf.replay_cpu_ms.append(float(m.group(6)))
                lf.draws_per_frame.append(int(m.group(7)))
            if m := _RE_PACE_COST.search(line):
                lf.enc_drain_ms.append(float(m.group(1)))
                lf.present_ms.append(float(m.group(2)))
                lf.passes_per_frame.append(int(m.group(3)))
                lf.barriers_per_frame.append(int(m.group(4)))
            if m := _RE_GBAR_STATS.search(line):
                lf.full_game_barriers_per_frame.append(float(m.group(1)))

            if 'over its storage' in line and 'an image of its own' in line:
                if len(lf.overlapping_storage_images) < 12:
                    lf.overlapping_storage_images.append(line)
            if 'zero-shared image' in line and 'without memory of its own' in line:
                if len(lf.zero_shared_unowned_writes) < 12:
                    lf.zero_shared_unowned_writes.append(line)
            if m := _RE_FS_ELIDE.search(line):
                lf.fs_elided_pipelines = max(lf.fs_elided_pipelines, int(m.group(1)))
            if m := _RE_DEPTH_NONE.search(line):
                lf.depth_not_stored_passes.append(float(m.group(1)))
            if 'GPU hang:' in line:
                lf.gpu_hangs += 1
            if 'SyncWait timed out' in line:
                lf.sync_timeouts += 1

            if m := _RE_PLACED.search(line):
                lf.placed_pools_gib = max(lf.placed_pools_gib, float(m.group(1)))
            if m := _RE_MAPS.search(line):
                lf.vma_maps_used = max(lf.vma_maps_used, int(m.group(1)))
                lf.vma_maps_max = int(m.group(2))
            if m := _RE_MAJFLT.search(line):
                lf.major_faults_max = max(lf.major_faults_max, int(m.group(1)))
            if 'MapPhysicalMemory' in line and 'refused' in line:
                lf.map_phys_refused += 1
            if 'file-backed pools' in line:
                lf.fileback_lines.append(line)
            if 'low-RAM profile keys' in line:
                lf.low_ram_status = line

            if 'window frame rate' in line:
                wm = re.search(r'(\d+)\s+fps', line)
                if wm:
                    lf.window_fps = int(wm.group(1))
            if not line.startswith('[nxlaunch] env ') and ('DLSS stand-in:' in line or 'NDSR:' in line or 'FSR 1 upscale' in line):
                if len(lf.dlss_lines) < 8:
                    lf.dlss_lines.append(line)
            if not line.startswith('[nxlaunch] env ') and ('LSFG:' in line or 'framegen:' in line.lower()):
                if len(lf.lsfg_lines) < 8:
                    lf.lsfg_lines.append(line)
            if 'GPU clock floor' in line:
                if len(lf.gpu_floor_lines) < 8:
                    lf.gpu_floor_lines.append(line)

            if m := _RE_AUDIO_CB.search(line):
                lf.audio_underruns += int(m.group(1))
                lf.audio_zero_pad_ms += float(m.group(2))
            if 'silent sink' in line:
                lf.audio_silent_sink += 1
            if '[RED]' in line and ('audio' in line.lower() or 'audren' in line.lower()):
                lf.audio_red_lines.append(line)
            if 'audren:' in line and len(lf.audren_lines) < 8:
                lf.audren_lines.append(line)

            if 'GetDecoderImagePoolNativeImageHandle' in line:
                lf.native_img_missing += 1
            if '[RED]' in line and ('movie' in line.lower() or 'codec' in line.lower()):
                lf.video_red_lines.append(line)
            elif '[movie]' in line and len(lf.video_lines) < 8:
                lf.video_lines.append(line)

            if m := _RE_THERMAL.search(line):
                lf.thermal_max = max(lf.thermal_max, int(m.group(1)))
                lf.headroom_min = min(lf.headroom_min, float(m.group(2)))
            if m := _RE_UNIMPL_NVN.search(line):
                lf.unimpl_nvn.add(m.group(1))
            if m := _RE_SVC_CONNECT.search(line):
                lf.missing_services.add(m.group(1))
    return lf


# ---------------------------------------------------------------------------
# 7-Subsystem Scorer, C Fix Prioritizer, and SD 8 Gen 3 env.txt Router
# ---------------------------------------------------------------------------

@dataclass
class SubsystemResult:
    name: str
    status: str  # GREEN | YELLOW | RED
    findings: list[str] = field(default_factory=list)
    src_files: list[str] = field(default_factory=list)


@dataclass
class CFixItem:
    priority: str  # P0 | P1 | P2
    subsystem: str
    file: str
    issue: str
    fix_hint: str


@dataclass
class GameReport:
    title: str
    title_id: str
    driver: str
    engine: str
    nnsdk_ver: str
    is_ounce: bool
    ram_budget: dict[str, int]
    subsystems: list[SubsystemResult]
    c_fixes: list[CFixItem]
    env_lines: list[tuple[str, str, str]]  # (key, value, comment)
    overall: str


def _detect_local_meminfo_mib() -> tuple[int, int]:
    """Reads /proc/meminfo on Linux/Android if available, else returns SD 8 Gen 3 defaults."""
    total_mib = SD8G3_MEM_TOTAL_MIB
    avail_mib = SD8G3_MEM_AVAIL_ASSUMED_MIB
    try:
        txt = Path('/proc/meminfo').read_text(encoding='utf-8', errors='replace')
        mt = re.search(r'MemTotal:\s+(\d+)\s+kB', txt)
        ma = re.search(r'MemAvailable:\s+(\d+)\s+kB', txt)
        if mt:
            total_mib = max(2048, int(mt.group(1)) // 1024)
        if ma:
            avail_mib = max(512, int(ma.group(1)) // 1024)
    except OSError:
        pass
    return total_mib, avail_mib


def compute_12gb_ram_budget(pack: PackInfo | None, log: LogForensics | None) -> dict[str, int]:
    """Deterministic 12 GB RAM budget matching vka_texlimit.h & vka_lowram.h."""
    mem_total_mib, mem_avail_mib = _detect_local_meminfo_mib()
    if log and log.ram_gib > 0:
        mem_total_mib = int(round(log.ram_gib * 1024))
    # vka_texlimit.h vktl_reserve: mem_total / 8 on <= 12 GiB
    reserve_mib = mem_total_mib // 8 if mem_total_mib <= 12 * 1024 else max(512, mem_total_mib // 32)

    prof = pack.profile if pack else {}
    raw_app_pool = parse_int_auto(prof.get('app_pool'), 0)
    app_pool_mib = raw_app_pool // (1024 * 1024) if raw_app_pool else (9216 if pack and pack.title_id.startswith('0400') else 4096)
    low_ram_pool = parse_int_auto(prof.get('low_ram_app_pool_mb'), 0)
    low_ram_img_max = parse_int_auto(prof.get('low_ram_img_cache_max_mb'), 0)
    low_ram_part = parse_int_auto(prof.get('low_ram_place_part_mb'), 0)

    # Image cache ceiling: keep floor >= 1280 MiB when MemAvailable permits
    headroom_mib = max(0, mem_avail_mib - reserve_mib)
    if headroom_mib >= IMAGE_CACHE_FLOOR_MIB:
        img_cache_mb = min(2048, max(IMAGE_CACHE_FLOOR_MIB, int(headroom_mib * 0.45)))
    else:
        img_cache_mb = max(VKTL_FLOOR_MIB, min(IMAGE_CACHE_FLOOR_MIB, headroom_mib))
    if low_ram_img_max and low_ram_img_max < img_cache_mb and headroom_mib < 2560:
        img_cache_mb = max(VKTL_FLOOR_MIB, low_ram_img_max)

    # Placed pool partition granularity: 64 MiB when large pools (>= 4 GiB) on 12 GB RAM
    place_part_mb = low_ram_part if low_ram_part >= 16 else (64 if app_pool_mib >= 4096 else 256)
    fileback_mb = 64 if app_pool_mib >= 4096 else 128
    gpl_shard_mb = 16 if mem_total_mib <= 12 * 1024 else 32
    prune_ms = 3 if mem_total_mib <= 12 * 1024 else 0

    return {
        'mem_total_mib': mem_total_mib,
        'mem_avail_mib': mem_avail_mib,
        'reserve_mib': reserve_mib,
        'headroom_mib': headroom_mib,
        'app_pool_mib': app_pool_mib,
        'low_ram_app_pool_mb': low_ram_pool,
        'img_cache_limit_mb': img_cache_mb,
        'place_part_mb': place_part_mb,
        'fileback_mb': fileback_mb,
        'gpl_shard_mb': gpl_shard_mb,
        'prune_ms': prune_ms,
    }


def analyze_all(
    repo: RepoIndex,
    pack: PackInfo | None,
    log: LogForensics | None,
    driver: str,
) -> GameReport:
    mods: list[ModuleAnalysis] = []
    if pack:
        for p in pack.module_files:
            mods.append(analyze_binary(p))

    shader_audit = ShaderAudit()
    shader_notes: list[str] = []
    if pack and pack.shader_files:
        shader_audit, shader_notes = analyze_shader_dir(pack.shader_files)

    # Combine module exports & imports across all loaded modules
    all_defined: set[str] = set()
    all_imports: set[str] = set()
    all_nvn_strs: set[str] = set()
    all_mw: set[str] = set()
    nnsdk_ver = ''
    nnsdk_major = 0
    is_ounce = bool(pack and pack.title_id.startswith('0400'))
    for m in mods:
        all_defined |= m.defined_syms
        all_imports |= m.undefined_imports
        all_nvn_strs |= m.nvn_strings
        all_mw |= m.middleware_hints
        if m.nnsdk_major > nnsdk_major:
            nnsdk_major = m.nnsdk_major
            nnsdk_ver = m.nnsdk_ver
        if m.is_ounce:
            is_ounce = True

    engine = infer_engine(mods) if mods else ('Unknown (log-only mode)')
    ram = compute_12gb_ram_budget(pack, log)
    c_fixes: list[CFixItem] = []

    # Cross-reference unresolved imports against guest exports + repo HLE hooks
    missing_syms: list[str] = []
    stubbed_hooks: list[tuple[str, HookInfo]] = []
    for sym in sorted(all_imports):
        hook = repo.hle_hooks.get(sym)
        if hook is not None:
            if hook.is_stub:
                stubbed_hooks.append((sym, hook))
            continue
        if sym in all_defined:
            continue
        if sym.startswith('nvn') and sym in repo.nvn_impls:
            continue
        missing_syms.append(sym)

    # Filter C++ standard library / compiler runtime noise only if clearly internal? No, report exact counts & top items
    subsystems: list[SubsystemResult] = []

    # -----------------------------------------------------------------------
    # 1. CPU, Memory, Engine & OS Core
    # -----------------------------------------------------------------------
    s1_sev = 'GREEN'
    s1_findings = [
        f'Engine: {engine}; nnSdk: {nnsdk_ver or "unknown"} ({"Switch 2 / Ounce" if is_ounce else "Switch 1 / NX"})',
        f'12 GB RAM budget: MemTotal={ram["mem_total_mib"]} MiB, reserve={ram["reserve_mib"]} MiB, '
        f'app_pool={ram["app_pool_mib"]} MiB, img_cache={ram["img_cache_limit_mb"]} MiB '
        f'(floor>={IMAGE_CACHE_FLOOR_MIB} when MemAvailable permits), place_part={ram["place_part_mb"]} MiB',
        f'SD 8 Gen 3 1+5+2 core routing: replay->prime(0x{SD8G3_TOPOLOGY["prime"]["mask"]:02x} cpu{SD8G3_TOPOLOGY["prime"]["cpus"]}), '
        f'enc/workers->mid(0x{SD8G3_TOPOLOGY["mid"]["mask"]:02x} cpu{SD8G3_TOPOLOGY["mid"]["cpus"]}), '
        f'bg/compile->little(0x{SD8G3_TOPOLOGY["little"]["mask"]:02x} cpu{SD8G3_TOPOLOGY["little"]["cpus"]})',
    ]
    s1_files = ['dm/host/loader.c', 'dm/host/hle_svc.c', 'dm/gfx/vk_android/vka_aff.h', 'dm/gfx/vk_android/vka_lowram.h', 'dm/gfx/vk_android/vka_texlimit.h']

    if pack:
        cm = parse_int_auto(pack.profile.get('core_mask'), 0)
        if cm:
            s1_findings.append(f'Guest NPDM core_mask={cm:#x}, ideal_core={pack.profile.get("ideal_core", "0")}')
        if ram['app_pool_mib'] >= 8192:
            s1_sev = worst_sev(s1_sev, 'YELLOW')
            s1_findings.append(
                f'Large guest app_pool ({ram["app_pool_mib"]} MiB) on 12 GB device: requires DM_MEM_FILEBACK=1 '
                f'(shader,texture) + DM_VK_COLD_PAGEOUT=1 + DM_VK_PLACE_PART_MB={ram["place_part_mb"]}'
            )
    if missing_syms:
        core_miss = [s for s in missing_syms if not any(k in s for k in ('3hid', '2oe', '2sf', '5codec', '5movie', '5audio', '3nvn', '3gfx', '2vi'))]
        if core_miss:
            s1_sev = worst_sev(s1_sev, 'YELLOW' if len(core_miss) <= 10 else 'RED')
            s1_findings.append(f'Unresolved non-subsystem imports ({len(core_miss)}): {", ".join(core_miss[:8])}')
            c_fixes.append(CFixItem(
                'P1', 'CPU/OS Core', 'dm/host/hle_os.c',
                f'{len(core_miss)} unresolved guest imports (e.g. {core_miss[0]})',
                'Add HLE/HLE_FORCE entries or verify guest sdk/subsdk module exports are included in pack.tsv',
            ))
    if log:
        if log.map_phys_refused > 0:
            s1_sev = worst_sev(s1_sev, 'YELLOW')
            s1_findings.append(f'MapPhysicalMemory refused {log.map_phys_refused}x (pool full / alias fragmentation)')
        if log.major_faults_max >= 1000:
            s1_sev = 'RED'
            s1_findings.append(f'Swap/zram thrashing detected: up to {log.major_faults_max} major faults/frame')
            c_fixes.append(CFixItem(
                'P0', 'Memory', 'dm/gfx/vk_android/vka_texlimit.h',
                f'Major fault spike ({log.major_faults_max}/frame) on 12 GB RAM',
                'Ensure DM_MEM_FILEBACK_KINDS=shader,texture and lower img_cache ceiling via DM_VK_IMG_LIMIT_MB',
            ))
        if log.vma_maps_max and log.vma_maps_used > int(log.vma_maps_max * 0.75):
            s1_sev = worst_sev(s1_sev, 'YELLOW')
            s1_findings.append(f'High VMA count: {log.vma_maps_used}/{log.vma_maps_max} vm.max_map_count')
    subsystems.append(SubsystemResult('1. CPU, Memory, Engine & OS Core', s1_sev, s1_findings, s1_files))

    # -----------------------------------------------------------------------
    # 2. Graphics API & Render-Pass Engine (NVN -> Vulkan / Adreno 750)
    # -----------------------------------------------------------------------
    s2_sev = 'GREEN'
    s2_findings: list[str] = []
    s2_files = ['dm/gfx/nvn/hle_nvn.c', 'dm/gfx/vk_android/vka_exec.c', 'dm/gfx/vk_android/vka_draw.c', 'dm/gfx/vk_android/vka_tex.c', 'dm/gfx/vk_android/vka_gbar.c']

    nvn_unimpl_in_bin = sorted(
        s for s in all_nvn_strs
        if s not in repo.nvn_impls and (not repo.nvn_all or s in repo.nvn_all)
    )
    nvn_stub_in_bin = sorted(s for s in all_nvn_strs if s in repo.nvn_impls and repo.nvn_impls[s].is_stub)
    feat_flags = {
        'ray_tracing': [s for s in all_nvn_strs if 'AccelerationStructure' in s or 'TraceRay' in s],
        'mesh_task': [s for s in all_nvn_strs if 'MeshTasks' in s],
        'conservative_raster': [s for s in all_nvn_strs if 'ConservativeRaster' in s],
        'conditional_render': [s for s in all_nvn_strs if 'Conditional' in s or 'RenderEnable' in s],
        'fast_clear': [s for s in all_nvn_strs if 'FastClear' in s],
        'virtual_sparse_pool': [s for s in all_nvn_strs if 'MapVirtual' in s or 'Sparse' in s],
    }
    s2_findings.append(
        f'NVN strings detected: {len(all_nvn_strs)}; unimplemented={len(nvn_unimpl_in_bin)}, stubbed={len(nvn_stub_in_bin)}'
    )
    if feat_flags['ray_tracing']:
        s2_sev = worst_sev(s2_sev, 'RED')
        s2_findings.append(f'Ray-tracing NVN calls ({len(feat_flags["ray_tracing"])}): unsupported on host ({feat_flags["ray_tracing"][:3]})')
        c_fixes.append(CFixItem(
            'P0', 'Graphics API', 'dm/gfx/nvn/hle_nvn.c',
            f'Unimplemented NVN ray-tracing APIs referenced ({", ".join(feat_flags["ray_tracing"][:3])})',
            'Implement VK_KHR_ray_tracing_pipeline/acceleration_structure or stub NVN RT build/trace cleanly',
        ))
    if feat_flags['conservative_raster']:
        s2_sev = worst_sev(s2_sev, 'YELLOW')
        s2_findings.append('Conservative rasterization referenced (hle_nvn.c:3434 logs and ignores)')
    if feat_flags['mesh_task'] or shader_audit.mesh_task_shaders:
        unimpl_mesh = [s for s in feat_flags['mesh_task'] if s not in repo.nvn_impls]
        if unimpl_mesh:
            s2_sev = worst_sev(s2_sev, 'YELLOW')
            s2_findings.append(f'Unimplemented NVN mesh draw variants: {", ".join(unimpl_mesh)}')
            c_fixes.append(CFixItem(
                'P1', 'Graphics API', 'dm/gfx/nvn/hle_nvn.c',
                f'Missing mesh task variants ({", ".join(unimpl_mesh)})',
                'Add NVN_NOPROTO handlers around line 1384 matching nvnCommandBufferDrawMeshTasks*',
            ))
        else:
            s2_findings.append('Mesh/task shaders active (vka_draw.c + vka_mesh.inc fallback)')
    if feat_flags['conditional_render']:
        s2_findings.append('Conditional rendering referenced (vka_exec.c render_cond / profile render_cond)')
    if feat_flags['virtual_sparse_pool']:
        s2_findings.append('Virtual/sparse pools referenced (hle_nvn.c MapVirtual / vka_sparse.c)')
    if nvn_unimpl_in_bin:
        s2_sev = worst_sev(s2_sev, 'YELLOW')
        s2_findings.append(f'Other unimplemented NVN names in binary: {", ".join(nvn_unimpl_in_bin[:6])}')

    if log:
        if log.gpu_hangs or log.sync_timeouts:
            s2_sev = 'RED'
            s2_findings.append(f'GPU hangs={log.gpu_hangs}, SyncWait timeouts={log.sync_timeouts}')
        if log.overlapping_storage_images or log.zero_shared_unowned_writes:
            s2_sev = 'RED'
            s2_findings.append(
                f'Overlapping storage images ("over its storage ... an image of its own"): '
                f'{len(log.overlapping_storage_images)} hits; zero-shared unowned writes: {len(log.zero_shared_unowned_writes)}'
            )
            c_fixes.append(CFixItem(
                'P0', 'Graphics Sync/Aliasing', 'dm/gfx/vk_android/vka_tex.c',
                'Overlapping GPU-written depth/color images over same guest storage get separate VkImages ("an image of its own")',
                'Port sub-resource / mip-level aliasing (same_shape / level children) and ensure vka_tex_own covers all write paths in vka_exec.c',
            ))
        if log.unimpl_nvn:
            s2_sev = 'RED'
            s2_findings.append(f'Runtime unimplemented NVN calls: {", ".join(sorted(log.unimpl_nvn)[:6])}')
            c_fixes.append(CFixItem(
                'P0', 'Graphics API', 'dm/gfx/nvn/hle_nvn.c',
                f'Runtime called unimplemented NVN functions: {", ".join(sorted(log.unimpl_nvn)[:4])}',
                'Implement or safely handle missing NVN entry points in hle_nvn.c',
            ))
        if log.passes_per_frame:
            p_med = statistics.median(log.passes_per_frame)
            b_med = statistics.median(log.barriers_per_frame) if log.barriers_per_frame else 0.0
            fb_med = statistics.median(log.full_game_barriers_per_frame) if log.full_game_barriers_per_frame else 0.0
            if p_med > 45 or b_med > 120 or fb_med > 20:
                s2_sev = worst_sev(s2_sev, 'YELLOW')
                s2_findings.append(
                    f'Render-pass / barrier pressure: {p_med:.0f} passes/frame, {b_med:.0f} barriers/frame '
                    f'({fb_med:.1f} full game barriers/frame)'
                )
            else:
                s2_findings.append(f'Passes/frame={p_med:.0f}, barriers/frame={b_med:.0f}, full game barriers={fb_med:.1f}')
        if log.fps_samples:
            fps_med = statistics.median(log.fps_samples)
            gpu_med = statistics.median(log.gpu_p50_ms)
            rep_med = statistics.median(log.replay_ms)
            cpu_med = statistics.median(log.replay_cpu_ms)
            enc_med = statistics.median(log.enc_drain_ms) if log.enc_drain_ms else 0.0
            frame_ms = 1000.0 / fps_med if fps_med > 0 else 0.0
            s2_findings.append(
                f'Frame timing breakdown (p50): total={frame_ms:.1f}ms ({fps_med:.1f} fps) | '
                f'CPU-replay-self={cpu_med:.1f}ms | Replay-wall={rep_med:.1f}ms | '
                f'Encoder-drain={enc_med:.1f}ms | GPU-busy={gpu_med:.1f}ms'
            )
    subsystems.append(SubsystemResult('2. Graphics API & Render-Pass Engine', s2_sev, s2_findings, s2_files))

    # -----------------------------------------------------------------------
    # 3. Shader Translation & Adreno 750 GPU Math
    # -----------------------------------------------------------------------
    s3_sev = 'GREEN'
    s3_findings: list[str] = []
    s3_files = ['dm/gfx/vk_android/vka_spvpatch.c', 'dm/gfx/vk_android/vka_shader.c', 'dm/gfx/vk_android/vka_pso.c', 'dm/gfx/vk_android/vka_driver.c']

    if shader_audit.total_modules > 0:
        s3_findings.append(
            f'SPIR-V modules={shader_audit.total_modules} (decoded={shader_audit.decoded_modules}, '
            f'stages={dict(shader_audit.stage_counts)}, max_LDS={shader_audit.max_lds_bytes}B)'
        )
        if shader_audit.zstd_unavailable:
            s3_sev = worst_sev(s3_sev, 'YELLOW')
            s3_findings.append(f'{shader_audit.zstd_unavailable} zstd-compressed modules could not be decoded')
        if shader_audit.lds_over_32k:
            s3_sev = worst_sev(s3_sev, 'YELLOW' if shader_audit.shared_spill_entries else 'RED')
            s3_findings.append(
                f'{len(shader_audit.lds_over_32k)} shaders exceed Adreno 750 32,768B workgroup LDS cap '
                f'(max={shader_audit.max_lds_bytes}B, shared_spill={shader_audit.shared_spill_entries})'
            )
            if not shader_audit.shared_spill_entries:
                c_fixes.append(CFixItem(
                    'P0', 'Shader LDS', 'dm/gfx/tools/vk_android_build.py',
                    f'{len(shader_audit.lds_over_32k)} compute shaders exceed 32768B workgroup memory without SHARED_SPILL',
                    'Rebuild dmsh_vk.lib with shared_max=32768 so excess LDS spills to storage buffer (DMSH_VK_KIND_SHARED_SPILL)',
                ))
        if shader_audit.subgroup_shaders:
            s3_findings.append(
                f'Subgroup shaders={shader_audit.subgroup_shaders} (quad={shader_audit.quad_shuffle_shaders}, '
                f'GS={shader_audit.subgroup_gs_shaders}); library subgroup_size={shader_audit.header_subgroup_size or 32} vs Adreno 64/128'
            )
            if shader_audit.subgroup_gs_shaders and driver == 'turnip':
                s3_findings.append('Turnip GS subgroup ops detected: keep DM_VK_SUBGROUP_GS=0 (1-lane GS rewrite in vka_shader.c)')
        if shader_audit.fs_total:
            s3_findings.append(
                f'Fragment shaders={shader_audit.fs_total}: kill/demote={shader_audit.fs_kill_demote}, '
                f'FragDepth={shader_audit.fs_frag_depth}, mem_write={shader_audit.fs_mem_write}, '
                f'FS_ELIDE-eligible={shader_audit.fs_elide_eligible}'
            )
        if shader_audit.nan_sensitive_shaders:
            s3_findings.append(
                f'NaN/Inf-sensitive float math in {shader_audit.nan_sensitive_shaders} shaders '
                f'(FDiv={shader_audit.fdiv_ops}, Rcp~={shader_audit.rcp_patterns}, Log/Sqrt/Pow={shader_audit.log_sqrt_ops})'
            )
        if shader_audit.pool_fb_shaders or shader_audit.bindless_runtime_arrays:
            s3_findings.append(
                f'Bindless Set 1 / POOL_FB shaders={shader_audit.pool_fb_shaders}, runtime arrays={shader_audit.bindless_runtime_arrays}; '
                f'mesh/task={shader_audit.mesh_task_shaders} (fallback_variants={shader_audit.mesh_fallback_entries})'
            )
    else:
        s3_sev = worst_sev(s3_sev, 'YELLOW')
        s3_findings.append('No dmsh_vk.lib or .spv files found to audit SPIR-V word streams')
    if shader_notes:
        s3_findings.extend(shader_notes[:3])
    if log and log.fs_elided_pipelines:
        s3_findings.append(f'Runtime FS_ELIDE left out {log.fs_elided_pipelines} inert fragment shaders')
    if driver == 'turnip':
        s3_findings.append('Turnip note: vka_driver.c sets FD_DEV_FEATURES=enable_tp_ubwc_flag_hint=1 on Adreno 750 V@07xx+ (DM_VK_TU_UBWC_HINT=0 disables)')
    subsystems.append(SubsystemResult('3. Shader Translation & Adreno 750 GPU Math', s3_sev, s3_findings, s3_files))

    # -----------------------------------------------------------------------
    # 4. Upscaling, Resolution & Frame Pacing
    # -----------------------------------------------------------------------
    s4_sev = 'GREEN'
    s4_findings: list[str] = []
    s4_files = ['dm/gfx/vk_android/vka_dev.c', 'dm/gfx/vk_android/vka_present.c', 'dm/gfx/vk_android/vka_dlss.c', 'dm/gfx/vk_android/vka_fsr3.c', 'dm/gfx/vk_android/vka_ndsr.c']

    has_dlss = bool(feat_flags.get('dlss')) or 'DLSS/NGX' in all_mw or any('Dlss' in s for s in all_nvn_strs)
    if pack:
        wfn = pack.profile.get('window_fn', '')
        gsc = pack.profile.get('graphics_scale', '')
        fps_t = pack.profile.get('fps_target', '')
        s4_findings.append(
            f'Profile pacing/res: fps_target={fps_t or "game-native"}, window_fn={"yes" if wfn else "no"}, '
            f'graphics_scale={"yes" if gsc else "no"}, DLSS_hooks={"yes" if has_dlss else "no"}'
        )
    else:
        s4_findings.append(f'DLSS/NGX hooks={"yes" if has_dlss else "no"}')
    if driver == 'turnip':
        s4_findings.append('KGSL floor routing (Turnip): DM_VK_GPU_FLOOR_KGSL=1 + DM_VK_GPU_FLOOR=100 (or AUTO=1 with DM_VK_ADPF_SPAN_ANY=1)')
    else:
        s4_findings.append('QCOM floor routing (Qualcomm): VK_QCOM_queue_perf_hint + DM_VK_GPU_FLOOR=100')

    if log:
        if log.window_fps:
            s4_findings.append(f'Window target={log.window_fps} fps, intervals seen={sorted(set(log.present_intervals))}')
        if log.dlss_lines:
            s4_findings.append(f'Upscaler activity: {log.dlss_lines[0]}')
        if log.lsfg_lines:
            s4_findings.append(f'LSFG activity: {log.lsfg_lines[0]}')
        if log.fps_samples and log.window_fps and statistics.median(log.fps_samples) < log.window_fps * 0.75:
            s4_sev = worst_sev(s4_sev, 'YELLOW')
            s4_findings.append(
                f'Frame rate below target: median {statistics.median(log.fps_samples):.1f} fps vs {log.window_fps} fps target'
            )
    subsystems.append(SubsystemResult('4. Upscaling, Resolution & Frame Pacing', s4_sev, s4_findings, s4_files))

    # -----------------------------------------------------------------------
    # 5. Audio Engine (nn::audio / audren -> AAudio)
    # -----------------------------------------------------------------------
    s5_sev = 'GREEN'
    s5_findings: list[str] = []
    s5_files = ['dm/host/hle_audio.c', 'dm/host/hle_audren.c', 'dm/host/hle_codec.c', 'dm/host/android/aac_android.c']

    audio_imports = [s for s in all_imports if '5audio' in s or ('5codec' in s and ('Opus' in s or 'Aac' in s or 'Vorbis' in s))]
    audio_miss = [s for s in missing_syms if s in audio_imports]
    audio_stubs = [(s, h) for s, h in stubbed_hooks if s in audio_imports]
    if nnsdk_major and nnsdk_major <= 8:
        s5_findings.append(f'nnSdk {nnsdk_ver}: legacy AudioRendererParameter revision offset +0x38 (hle_audren.c:42)')
    else:
        s5_findings.append(f'nnSdk {nnsdk_ver or "9+"}: AudioRendererParameter revision offset +0x34')
    audio_mw = sorted(m for m in all_mw if m in ('FMOD', 'Wwise', 'CRIWARE'))
    s5_findings.append(
        f'Audio imports={len(audio_imports)} (missing={len(audio_miss)}, stubs={len(audio_stubs)}), middleware={audio_mw or ["nn::audio/audren"]}'
    )
    if audio_miss or audio_stubs:
        s5_sev = 'RED' if audio_miss else 'YELLOW'
        if audio_miss:
            c_fixes.append(CFixItem(
                'P1', 'Audio', 'dm/host/hle_audren.c',
                f'Missing audio/codec imports: {", ".join(audio_miss[:4])}',
                'Implement missing nn::audio / nn::codec Opus/AAC HLE hooks',
            ))
    if log:
        if log.audio_red_lines or log.audio_silent_sink:
            s5_sev = 'RED'
            s5_findings.append(f'Audio RED lines={len(log.audio_red_lines)}, silent_sink={log.audio_silent_sink}')
        if log.audio_underruns or log.audio_zero_pad_ms > 0:
            s5_sev = worst_sev(s5_sev, 'YELLOW' if log.audio_underruns < 20 else 'RED')
            s5_findings.append(f'AAudio underruns={log.audio_underruns}, zero-padded={log.audio_zero_pad_ms:.1f} ms')
            c_fixes.append(CFixItem(
                'P1', 'Audio', 'dm/host/hle_audio.c',
                f'AAudio underruns ({log.audio_underruns}) / zero-padding ({log.audio_zero_pad_ms:.1f} ms)',
                'Check AAudio burst/buffer sizing and audren thread affinity/priority',
            ))
    subsystems.append(SubsystemResult('5. Audio Engine (nn::audio -> AAudio)', s5_sev, s5_findings, s5_files))

    # -----------------------------------------------------------------------
    # 6. Video & Media Codecs (nn::codec / movie -> MediaCodec)
    # -----------------------------------------------------------------------
    s6_sev = 'GREEN'
    s6_findings: list[str] = []
    s6_files = ['dm/host/hle_codec_video.c', 'dm/host/hle_movie.c', 'dm/host/hle_movie_avc.c', 'dm/host/hle_movie_av1.c', 'dm/gfx/nvn/hle_nvn.c']

    video_syms = [s for s in all_imports if '5movie' in s or ('5codec' in s and ('Video' in s or 'H264' in s or 'Avc' in s or 'Vp8' in s or 'Vp9' in s or 'Hevc' in s or 'Av1' in s or 'Decoder' in s))]
    has_native_img_get = any('GetDecoderImagePoolNativeImageHandle' in s for s in all_imports)
    has_nvn_native_img = any('nvnTextureInitializeFromNativeImage' in s for s in (all_imports | all_nvn_strs))
    has_movie_demux = any('9Extractor' in s and 'SetDataSource' in s for s in all_imports)
    s6_findings.append(
        f'Video/codec imports={len(video_syms)}, native_image_bridge_imported={has_native_img_get or has_nvn_native_img}'
    )
    if has_native_img_get:
        s6_sev = 'RED'
        s6_findings.append('Missing GPU native-image bridge: nn::codec::GetDecoderImagePoolNativeImageHandle returns 0 with [RED] (hle_codec_video.c:188-192)')
        c_fixes.append(CFixItem(
            'P0', 'Video/Media', 'dm/host/hle_codec_video.c',
            'nn::codec::GetDecoderImagePoolNativeImageHandle is stubbed to 0',
            'Bridge decoded frames via dm_native_image -> nvnTextureInitializeFromNativeImage (hle_nvn.c:3098)',
        ))
    if has_movie_demux:
        s6_sev = worst_sev(s6_sev, 'YELLOW')
        s6_findings.append('movie::Extractor::SetDataSource imported (hle_movie.c:31 unimplemented demuxer)')
    if log:
        if log.native_img_missing or log.video_red_lines:
            s6_sev = 'RED'
            s6_findings.append(f'Log video [RED] lines={len(log.video_red_lines)}, native_image_missing={log.native_img_missing}')
        if log.video_lines:
            s6_findings.append(f'Runtime movie activity: {log.video_lines[0]}')
    subsystems.append(SubsystemResult('6. Video & Media Codecs (MediaCodec)', s6_sev, s6_findings, s6_files))

    # -----------------------------------------------------------------------
    # 7. Input, Services & Lifecycle (nn::hid, nn::oe, nn::sf, saves)
    # -----------------------------------------------------------------------
    s7_sev = 'GREEN'
    s7_findings: list[str] = []
    s7_files = ['dm/host/hle_hid.c', 'dm/host/hle_oe.c', 'dm/host/hle_sf.c', 'dm/host/hle_lifecycle.c', 'dm/host/save_sync.c']

    svc_imports = [s for s in all_imports if any(p in s for p in ('3hid', '2oe', '2sf', '6camera', '6applet', '8irsensor', '3nfc', '3ldn'))]
    svc_miss = [s for s in missing_syms if s in svc_imports]
    svc_stubs = [(s, h) for s, h in stubbed_hooks if s in svc_imports]
    s7_findings.append(f'Input/service imports={len(svc_imports)} (missing={len(svc_miss)}, stubbed={len(svc_stubs)})')
    if svc_miss:
        s7_sev = worst_sev(s7_sev, 'YELLOW' if len(svc_miss) <= 6 else 'RED')
        s7_findings.append(f'Unimplemented HID/OE/SF imports: {", ".join(svc_miss[:6])}')
        c_fixes.append(CFixItem(
            'P2', 'Input/Services', 'dm/host/hle_sf.c',
            f'{len(svc_miss)} unimplemented HID/service imports ({svc_miss[0]})',
            'Add HLE handlers in hle_hid.c / hle_oe.c / hle_sf.c as needed',
        ))
    if svc_stubs:
        s7_sev = worst_sev(s7_sev, 'YELLOW')
        s7_findings.append(f'Stubbed input/service hooks used: {", ".join(s for s, _ in svc_stubs[:4])}')
    if log:
        if log.missing_services:
            s7_sev = worst_sev(s7_sev, 'YELLOW')
            s7_findings.append(f'Unserved Horizon IPC services connected: {", ".join(sorted(log.missing_services))}')
        if log.thermal_max >= 1:
            sev_th = 'RED' if log.thermal_max >= 3 else 'YELLOW'
            s7_sev = worst_sev(s7_sev, sev_th)
            s7_findings.append(f'Thermal throttling seen: max thermal status={log.thermal_max}, min headroom={log.headroom_min:.2f}')
        elif log.headroom_min < 1.0:
            s7_findings.append(f'Thermal status=0 (no throttling), min headroom={log.headroom_min:.2f}')
        else:
            s7_findings.append('Thermal/lifecycle status: normal (no throttling reported)')
    subsystems.append(SubsystemResult('7. Input, Services & Lifecycle', s7_sev, s7_findings, s7_files))

    # Deduplicate & sort C fixes
    prio_rank = {'P0': 0, 'P1': 1, 'P2': 2}
    seen_fix: set[tuple[str, str]] = set()
    uniq_fixes: list[CFixItem] = []
    for fx in sorted(c_fixes, key=lambda x: (prio_rank.get(x.priority, 9), x.subsystem)):
        k = (fx.file, fx.issue)
        if k not in seen_fix:
            seen_fix.add(k)
            uniq_fixes.append(fx)

    # Build mathematically computed, driver-aware env.txt for SD 8 Gen 3
    env_lines = build_sd8g3_env(driver, ram, shader_audit, log, is_ounce, pack)
    overall = worst_sev(*(s.status for s in subsystems))

    return GameReport(
        title=(pack.name if pack else (log.title_id if log else 'Log Analysis')) or 'Unknown',
        title_id=(pack.title_id if pack else (log.title_id if log else '0000000000000000')) or '0000000000000000',
        driver=driver,
        engine=engine,
        nnsdk_ver=nnsdk_ver or 'unknown',
        is_ounce=is_ounce,
        ram_budget=ram,
        subsystems=subsystems,
        c_fixes=uniq_fixes,
        env_lines=env_lines,
        overall=overall,
    )


def build_sd8g3_env(
    driver: str,
    ram: dict[str, int],
    sh: ShaderAudit,
    log: LogForensics | None,
    is_ounce: bool,
    pack: PackInfo | None,
) -> list[tuple[str, str, str]]:
    """Mathematically computed, driver-aware env.txt for SD 8 Gen 3 / Adreno 750 / 12 GB RAM."""
    lines: list[tuple[str, str, str]] = [
        ('DM_VK_AFF_AUTO', '1', 'Auto-pin SD 8 Gen 3 1+5+2: replay->cpu7(0x80), enc->cpu2-6(0x7c), bg->cpu0-1(0x03)'),
        ('DM_VK_AFF_REPLAY', '0x80', 'Pin replay thread to Prime X4 core (cpu7)'),
        ('DM_VK_AFF_ENC', '0x7c', 'Pin Vulkan encoder thread to 5x Mid A720 cores (cpu2-6)'),
        ('DM_VK_ADPF', '1', 'ADPF frame performance hint session'),
        ('DM_VK_ADPF_PIPELINE', '1', 'API 35/36 graphics pipeline ADPF hint'),
        ('DM_VK_ADPF_BG', '1', 'Power-efficiency ADPF session for background PSO/fileback workers'),
        ('DM_VK_IMG_LIMIT_MB', str(ram['img_cache_limit_mb']),
         f'MemTotal={ram["mem_total_mib"]}MiB - reserve={ram["reserve_mib"]}MiB -> floor>={IMAGE_CACHE_FLOOR_MIB}MiB'),
        ('DM_VK_PLACE_PART_MB', str(ram['place_part_mb']), 'Partition placed pools on 12 GB RAM'),
        ('DM_VK_PRUNE_MS', str(ram['prune_ms']), 'Frame-budgeted image cache pruning (ms)'),
        ('DM_VK_GPL_SHARD_BUDGET_MB', str(ram['gpl_shard_mb']), '12 GB GPL shard cache budget'),
        ('DM_VK_COLD_PAGEOUT', '1', 'MADV_PAGEOUT cold guest texture storage'),
        ('DM_MEM_FILEBACK', '1', 'Unlinked file-backed pools to reduce anonymous RSS pressure'),
        ('DM_MEM_FILEBACK_KINDS', 'shader,texture' if ram['app_pool_mib'] >= 6144 else 'shader',
         'File-back shader + large texture pools when guest pool >= 6 GiB'),
        ('DM_MEM_FILEBACK_MB', str(ram['fileback_mb']), 'Minimum pool size (MiB) for texture file-backing'),
        ('DM_VK_FS_ELIDE', '1', 'Elide inert pixel shaders on depth-only passes'),
        ('DM_VK_DEPTH_NONE', '1', 'Use storeOp=NONE on read-only depth passes'),
        ('DM_VK_BAR_NARROW', '1', 'Narrow compute-to-compute barriers outside passes'),
        ('DM_VK_RP_SCOPE_NARROW', '1', 'Attachment-scoped pass-end barriers when no memory writes'),
        ('DM_VK_UBWC', '1', 'Preserve Adreno UBWC compression with format lists'),
    ]
    if is_ounce:
        lines.append(('DM_VK_DLSS', '3', 'Snapdragon GSR2 stand-in for NVN2 DLSS evaluations'))
    if sh.subgroup_shaders > 0 or driver == 'turnip':
        lines.append(('DM_VK_POOL_FB', '1', 'GPU texture-pool read feedback bitmap'))
    if driver == 'turnip':
        lines.extend([
            ('DM_VK_GPU_FLOOR_KGSL', '1', 'Turnip: KGSL kernel context power constraint'),
            ('DM_VK_GPU_FLOOR', '100', 'Keep GPU clock floor active under load'),
            ('DM_VK_ADPF_SPAN_ANY', '1', 'Report frame span + GPU time to ADPF alongside KGSL floor'),
            ('DM_VK_SUBGROUP_PIN', '1', 'Pin Turnip fragment/compute subgroups to 64 lanes'),
            ('DM_VK_SUBGROUP_GS', '0', 'Turnip: rewrite geometry subgroup ops as 1-lane to avoid 64-lane miscompile'),
            ('DM_VK_SHUFFLE_LDS', '1', 'Use LDS shuffle variant where Turnip arbitrary-index shuffle stalls'),
            ('DM_VK_TU_UBWC_HINT', '1', 'Sync TP_UBWC_FLAG_HINT with system V@07xx+ (set 0 to opt out)'),
        ])
    else:  # qualcomm
        lines.extend([
            ('DM_VK_HOSTMEM_ARENA', '1', 'Qualcomm: suballocate driver host memory from arena (reduce VMA count)'),
            ('DM_VK_GPU_FLOOR', '100', 'Qualcomm: VK_QCOM_queue_perf_hint highest clock floor'),
        ])
    if log and log.overlapping_storage_images:
        lines.append(('DM_VK_BIGIMG_MB', '32', 'Diagnostic: trace overlapping storage images >= 32 MiB'))
    if pack and pack.profile.get('render_cond') in ('1', 'on', 'true'):
        lines.append(('DM_VK_RENDER_COND', '1', 'Enable conditional rendering per game profile'))
    return lines


# ---------------------------------------------------------------------------
# Output Formatters & Writers
# ---------------------------------------------------------------------------

def format_report(rep: GameReport) -> str:
    out: list[str] = []
    out.append('=' * 78)
    out.append(f'SD8G3 CORE ANALYZER | {rep.title} ({rep.title_id}) | driver={rep.driver} | OVERALL={rep.overall}')
    out.append(f'Engine: {rep.engine} | nnSdk: {rep.nnsdk_ver} | Arch: {"Switch 2 (NVN2/Ounce)" if rep.is_ounce else "Switch 1 (NX)"}')
    out.append('-' * 78)
    out.append('7-SUBSYSTEM SCORECARD:')
    for sub in rep.subsystems:
        out.append(f'  [{sub.status:6s}] {sub.name}')
        for f in sub.findings:
            out.append(f'           - {f}')
        out.append(f'           owning files: {", ".join(sub.src_files)}')
    out.append('-' * 78)
    out.append('EXACT C CODE FIXES NEEDED (PRIORITIZED):')
    if not rep.c_fixes:
        out.append('  None flagged (all audited host/NVN/shader checks clean).')
    else:
        for fx in rep.c_fixes:
            out.append(f'  [{fx.priority}] {fx.file} ({fx.subsystem}): {fx.issue}')
            out.append(f'       Fix: {fx.fix_hint}')
    out.append('-' * 78)
    out.append(f'COMPUTED env.txt (Snapdragon 8 Gen 3 / Adreno 750 / 12 GB RAM / {rep.driver}):')
    for k, v, c in rep.env_lines:
        out.append(f'  {k}={v}   # {c}')
    out.append('=' * 78)
    return '\n'.join(out)


def write_env_file(path: Path, rep: GameReport) -> None:
    lines = [
        f'# Generated by scripts/sd8g3_core_analyzer.py for {rep.title} ({rep.title_id})',
        f'# Target: Snapdragon 8 Gen 3 / Adreno 750 / 12 GB RAM | Driver: {rep.driver}',
        '',
    ]
    for k, v, c in rep.env_lines:
        lines.append(f'# {c}')
        lines.append(f'{k}={v}')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


# ---------------------------------------------------------------------------
# Self-Test (synthetic pack + SPIR-V + log + repo source scan)
# ---------------------------------------------------------------------------

def _make_synthetic_spirv(stage_model: int, *, lds_array_len: int = 0, subgroup: bool = False,
                          quad: bool = False, kill: bool = False, frag_depth: bool = False,
                          fdiv_rcp: bool = False, mesh_cap: bool = False) -> bytes:
    """Builds a valid minimal SPIR-V binary word stream for self-testing."""
    words: list[int] = [SPV_MAGIC, 0x00010300, 0, 64, 0]
    def add(op: int, *args: int) -> None:
        words.append(((len(args) + 1) << 16) | op)
        words.extend(args)

    add(OP_CAPABILITY, 1)  # Shader
    if mesh_cap:
        add(OP_CAPABILITY, 5283)  # MeshShadingEXT
    if subgroup:
        add(OP_CAPABILITY, 61)  # GroupNonUniform
    if quad:
        add(OP_CAPABILITY, 68)  # GroupNonUniformQuad
    add(OP_EXT_INST_IMPORT, 1, 0x4C534C47, 0x6474732E, 0x3035342E, 0)  # "GLSL.std.450"
    add(OP_ENTRY_POINT, stage_model, 2, 0x6E69616D, 0)  # "main"
    if frag_depth:
        add(OP_EXEC_MODE, 2, EXEC_DEPTH_REPLACING)
        add(OP_DECORATE, 15, DEC_BUILTIN, BI_FRAG_DEPTH)
    add(OP_TYPE_VOID, 3)
    add(OP_TYPE_INT, 4, 32, 0)
    add(OP_TYPE_FLOAT, 5, 32)
    add(OP_CONSTANT, 4, 6, max(1, lds_array_len))
    add(OP_CONSTANT, 5, 7, 0x3F800000)  # 1.0f
    if lds_array_len > 0:
        add(OP_TYPE_ARRAY, 8, 5, 6)
        add(OP_TYPE_POINTER, 9, SC_WORKGROUP, 8)
        add(OP_VARIABLE, 9, 10, SC_WORKGROUP)
    if frag_depth:
        add(OP_TYPE_POINTER, 14, SC_OUTPUT, 5)
        add(OP_VARIABLE, 14, 15, SC_OUTPUT)
    # Function body
    add(54, 3, 2, 0, 3)  # OpFunction (stubbed type)
    add(248, 20)         # OpLabel
    if fdiv_rcp:
        add(OP_FDIV, 5, 21, 7, 7)
        add(OP_EXT_INST, 5, 22, 1, GLSL_STD_LOG, 7)
    if subgroup:
        add(339, 4, 23, 7)  # OpGroupNonUniformBallot
    if quad:
        add(363, 5, 24, 7, 7)  # OpGroupNonUniformQuadSwap
    if kill:
        add(OP_KILL)
    else:
        add(253)  # OpReturn
    add(56)  # OpFunctionEnd
    words[3] = 32
    return struct.pack(f'<{len(words)}I', *words)


def _make_synthetic_mod0_bin(imports: list[str], strings: list[bytes]) -> bytes:
    """Builds a minimal valid MOD0 guest image with dynamic symtab/strtab + embedded strings."""
    strtab = bytearray(b'\x00')
    sym_entries = [b'\x00' * 24]
    for s in imports:
        off = len(strtab)
        strtab += s.encode('latin1') + b'\x00'
        sym_entries.append(struct.pack('<IBBHQQ', off, (1 << 4), 0, 0, 0, 0))
    # Layout: 0x00 header (0x10), 0x10 MOD0 (0x20), 0x30 dynamic (0x40), 0x70 symtab, strtab, strings
    symtab_off = 0x70
    strtab_off = symtab_off + len(sym_entries) * 24
    dyn_off = 0x30
    mod0_off = 0x10
    dyn = (
        struct.pack('<qQ', 5, strtab_off) +
        struct.pack('<qQ', 6, symtab_off) +
        struct.pack('<qQ', 0, 0)
    )
    buf = bytearray(strtab_off + len(strtab) + 64)
    struct.pack_into('<II', buf, 0, 0, mod0_off)
    buf[mod0_off:mod0_off + 4] = b'MOD0'
    struct.pack_into('<i', buf, mod0_off + 4, dyn_off - mod0_off)
    buf[dyn_off:dyn_off + len(dyn)] = dyn
    buf[symtab_off:symtab_off + len(sym_entries) * 24] = b''.join(sym_entries)
    buf[strtab_off:strtab_off + len(strtab)] = strtab
    for st in strings:
        buf += st + b'\x00'
    return bytes(buf)


def run_self_test(repo: RepoIndex) -> int:
    checks: list[tuple[str, bool, str]] = []
    checks.append(('repo_hle_index', len(repo.hle_hooks) >= 100, f'hle_hooks={len(repo.hle_hooks)}'))
    checks.append(('repo_nvn_index', len(repo.nvn_impls) >= 100, f'nvn_impls={len(repo.nvn_impls)}'))

    with tempfile.TemporaryDirectory(prefix='sd8g3_selftest_') as td:
        root = Path(td)
        pack_dir = root / '0400000000000000'
        sh_dir = pack_dir / 'shaders' / 'v-test'
        sh_dir.mkdir(parents=True)
        (pack_dir / 'pack.tsv').write_text(
            'format\t2\ntitle_id\t0400000000000000\nname\tSyntheticTestTitle\nmodules\tmain\n',
            encoding='utf-8',
        )
        (pack_dir / 'game_profile.tsv').write_text(
            'ID\t0400000000000000\nAPP_POOL\t0x240000000\nCORE_MASK\t0x3f\nIDEAL_CORE\t0\n',
            encoding='utf-8',
        )
        mod_bytes = _make_synthetic_mod0_bin(
            imports=[
                '_ZN2nn5codec36GetDecoderImagePoolNativeImageHandleEPKNS0_25VideoDecoderImagePoolTypeEj',
                '_ZN2nn5audio30GetAudioRendererWorkBufferSizeERKNS0_22AudioRendererParameterE',
                'nvnCommandBufferTraceRaysNV',
            ],
            strings=[
                b'NintendoSdk_nnSdk-Generic_21_4_4',
                b'spec: Ounce',
                b'++UE5+Release-5.4',
                b'FUObjectArray',
                b'nvnCommandBufferSetConservativeRasterEnable',
                b'nvnCommandBufferDrawMeshTasks',
                b'NVSDK_NGX_D3D12',
            ],
        )
        (pack_dir / 'main.patched.bin').write_bytes(mod_bytes)

        # Synthetic dmsh_vk.lib with 3 SPIR-V modules:
        # 1) compute with 40960B shared memory (>32768), subgroup + quad + FDiv/Log
        # 2) fragment with OpKill + FragDepth
        # 3) inert fragment (FS_ELIDE eligible)
        spv_cs = _make_synthetic_spirv(5, lds_array_len=10240, subgroup=True, quad=True, fdiv_rcp=True)
        spv_fs1 = _make_synthetic_spirv(4, kill=True, frag_depth=True)
        spv_fs2 = _make_synthetic_spirv(4)
        spv_ms = _make_synthetic_spirv(5365, mesh_cap=True)
        spvs = [(0x1001, 5, spv_cs), (0x1002, 4, spv_fs1), (0x1003, 4, spv_fs2), (0x1004, 7, spv_ms)]

        blob = bytearray()
        mods_bin = bytearray()
        entries_bin = bytearray()
        for idx_s, (key, st, raw) in enumerate(spvs):
            off = len(blob)
            blob += raw + (b'\x00' * (-len(raw) % 16))
            mods_bin += VK_MOD.pack(off & 0xFFFFFFFF, len(raw), len(raw), 0, 0, off >> 32)
            entries_bin += VK_ENTRY.pack(key, 0, st, 1, 0, idx_s, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0)
        eo = VK_HEAD.size
        bo = eo + len(entries_bin)
        mo = bo
        blob_off = (mo + len(mods_bin) + 15) & ~15
        pad_mid = blob_off - (mo + len(mods_bin))
        hdr = VK_HEAD.pack(
            DMSH_VK_MAGIC, DMSH_VK_VERSION, b'testchain', b'testvk', b'0400000000000000', b'0',
            len(spvs), eo, 0, bo, len(spvs), mo, blob_off, len(blob), 64, 64, b'0123456789ab'
        )
        (sh_dir / 'dmsh_vk.lib').write_bytes(hdr + entries_bin + mods_bin + (b'\x00' * pad_mid) + blob)

        log_file = root / 'run.log'
        log_file.write_text(
            '\n'.join([
                '[nxlaunch] [readiness] 0400000000000000: PASS; Adreno (TM) 750, Vulkan 1.3; driver Turnip T30, driver ID 18, version 0x1; RAM 11.3 GiB, Android SDK 36',
                '[dm] [vk] driver: Turnip (Mesa 26.3.0), driver ID 18, conformance 1.3.0.0, driver version 0x1; custom (DM_VK_DRIVER)',
                '[dm] [vk] window frame rate 30 fps',
                '[dm] [vk] pace up to frame 120 (5.0 s): interval 2 100 %; 24.0 fps; GPU busy p50/p90 21.5/28.0 ms, recording start to GPU end p50/p90 30.0/36.0 ms; replay recording 11.2 ms a frame (its CPU 4.5), 1400 draws',
                '[dm] [vk] pace cost up to frame 120, a frame: recording 11.2 ms = draws 4.0 + texture prepare 0.5 + submission start 1.0 + commit 5.5 (encoder drain 4.2, uploads 0.3, queue submit 1.0) + other records 0.2; all queue submits 1.0 a frame: their lock 0.0 ms, the driver 0.5 ms; the lock held by the present 1.0 ms (its submit 0.2, vkQueuePresentKHR 0.8); passes 2.0 (52), barriers 1.5 (140)',
                '[dm] [vk] game barriers outside a draw pass per frame: 25.0 full, 10.0 compute-to-compute, 5.0 merged',
                '[dm] [vk] large image serial 42 (3584x3584 format 0x39, storage 0x1000+0x100): texture serial 43 3584x3584x1 layers 1 format 0x39 flags 0x1 target 1 over its storage (0x1000+0x100), an image of its own',
                '[dm] audio #1 device callbacks 200: 240-240 frames each, 2.0 blocks queued on average at callback; in these 200, 12 underruns, 48.0 ms zero-padded',
                '[dm] [RED] nn::codec::GetDecoderImagePoolNativeImageHandle: the GPU route of decoded pictures is not served (0)',
                '[nxlaunch] [overlay] throttle yellow: thermal status 2, headroom 0.12, CPU caps (MHz) 2400/3148',
            ]) + '\n',
            encoding='utf-8',
        )

        pk = load_pack(pack_dir)
        lf = analyze_log(log_file)
        rep_tu = analyze_all(repo, pk, lf, 'turnip')
        rep_qc = analyze_all(repo, pk, lf, 'qualcomm')

        env_tu = root / 'env_turnip.txt'
        write_env_file(env_tu, rep_tu)
        txt = format_report(rep_tu)

        # Verify --all-packs batch discovery
        batch_buf = []
        for pd in sorted(p for p in root.iterdir() if p.is_dir() and (p / 'pack.tsv').is_file()):
            batch_buf.append(analyze_all(repo, load_pack(pd), None, 'turnip').title_id)

        checks.extend([
            ('batch_all_packs', batch_buf == ['0400000000000000'], str(batch_buf)),
            ('engine_fingerprint', 'Unreal' in rep_tu.engine, rep_tu.engine),
            ('nnsdk_parse', rep_tu.nnsdk_ver == '21.4.4' and rep_tu.is_ounce, rep_tu.nnsdk_ver),
            ('ram_floor_1280', rep_tu.ram_budget['img_cache_limit_mb'] >= 1280, str(rep_tu.ram_budget['img_cache_limit_mb'])),
            ('spirv_lds_gt_32k', any('exceed Adreno 750 32,768B' in f for f in rep_tu.subsystems[2].findings), 'lds_over_32k'),
            ('spirv_subgroup_quad', any('Subgroup shaders=' in f and 'quad=1' in f for f in rep_tu.subsystems[2].findings), 'subgroup_quad'),
            ('spirv_fs_elide_count', any('FS_ELIDE-eligible=1' in f for f in rep_tu.subsystems[2].findings), 'fs_elide'),
            ('spirv_nan_math', any('FDiv=1' in f and 'Log/Sqrt/Pow=1' in f for f in rep_tu.subsystems[2].findings), 'nan_math'),
            ('log_overlap_images', any('over its storage' in f for f in rep_tu.subsystems[1].findings), 'overlap_images'),
            ('log_audio_underruns', any('underruns=12' in f for f in rep_tu.subsystems[4].findings), 'audio_underruns'),
            ('video_native_bridge', rep_tu.subsystems[5].status == 'RED', rep_tu.subsystems[5].status),
            ('thermal_detect', any('thermal status=2' in f for f in rep_tu.subsystems[6].findings), 'thermal'),
            ('env_driver_diff', env_tu.is_file() and rep_tu.env_lines != rep_qc.env_lines, 'driver-aware env'),
            ('report_nonempty', len(txt) > 500, f'len={len(txt)}'),
        ])

    failed = 0
    for name, ok, detail in checks:
        status = 'PASS' if ok else 'FAIL'
        if not ok:
            failed += 1
        print(f'[{status}] {name}: {detail}')
    print(f'SUMMARY: {len(checks) - failed}/{len(checks)} PASS, {failed} FAIL')
    return 1 if failed else 0


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description='SD 8 Gen 3 / Adreno 750 / 12 GB RAM Core Architecture Analyzer & Router')
    ap.add_argument('--pack', type=Path, help='Single packed game directory')
    ap.add_argument('--all-packs', type=Path, help='Root directory containing multiple game pack subdirectories')
    ap.add_argument('--log', type=Path, help='Run log file for forensics (combinable with --pack)')
    ap.add_argument('--driver', choices=('turnip', 'qualcomm'), default='turnip', help='Target Vulkan driver (default: turnip)')
    ap.add_argument('--write-env', type=Path, help='Write computed SD 8 Gen 3 env.txt to path')
    ap.add_argument('--self-test', action='store_true', help='Run built-in verification suite against repo sources')
    args = ap.parse_args(argv)

    repo = build_repo_index(repo_root_from_script())

    if args.self_test:
        return run_self_test(repo)

    if not args.pack and not args.all_packs and not args.log:
        ap.error('Specify --pack, --all-packs, --log, or --self-test')

    if args.all_packs:
        if not args.all_packs.is_dir():
            print(f'[RED] --all-packs directory not found: {args.all_packs}', file=sys.stderr)
            return 2
        pack_dirs = sorted(
            p for p in args.all_packs.iterdir()
            if p.is_dir() and ((p / 'pack.tsv').is_file() or (p / 'game_profile.tsv').is_file() or any(p.glob('*.patched.bin')))
        )
        if not pack_dirs:
            print(f'[YELLOW] No packs found under {args.all_packs}')
            return 0
        summary: list[tuple[str, str, str, list[str]]] = []
        for pd in pack_dirs:
            pk = load_pack(pd)
            rep = analyze_all(repo, pk, None, args.driver)
            print(format_report(rep))
            summary.append((rep.title_id, rep.title, rep.overall, [s.status for s in rep.subsystems]))
        print('\nBATCH SUMMARY:')
        for tid, title, ov, subs in summary:
            short = ' '.join(f'S{i+1}:{st[0]}' for i, st in enumerate(subs))
            print(f'  {tid}  {ov:6s}  [{short}]  {title}')
        return 0

    pack_info = load_pack(args.pack) if args.pack else None
    if args.pack and not args.pack.is_dir():
        print(f'[RED] --pack directory not found: {args.pack}', file=sys.stderr)
        return 2
    log_info = analyze_log(args.log) if args.log else None
    if args.log and not args.log.is_file():
        print(f'[RED] --log file not found: {args.log}', file=sys.stderr)
        return 2

    driver = args.driver
    if log_info and log_info.driver_kind and '--driver' not in sys.argv:
        driver = log_info.driver_kind

    rep = analyze_all(repo, pack_info, log_info, driver)
    print(format_report(rep))
    if args.write_env:
        write_env_file(args.write_env, rep)
        print(f'Wrote SD 8 Gen 3 env.txt to {args.write_env}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
