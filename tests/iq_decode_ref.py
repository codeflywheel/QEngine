"""[dsv4-dspark-iq] Reference decoder of the GGUF i-quant blocks a DSpark drafter may hold (IQ2_XXS, IQ2_S, IQ3_XXS,
IQ3_S), standard library only. Written from the ggml block definitions, independently of the engine's
src/dsv4/gguf_iq.h: the grids are built here from gguf-py's compact grid_hex / grid_map tables
(tests/data/iq_grids_ggml.json, copied verbatim from ggml), not from src/dsv4/gguf_grids.h.

Every product is rounded to float32 the way the engine's C++ computes it, so the output is bit-identical when both
decoders are right. tests/dspark_iq_golden.h holds the golden cases (raw GGUF block bytes, then an FNV-1a 64 digest of
the decoded float32 bits): tests/dspark_iq_unit.cpp decodes them with the engine's gg_repack + gg_deq_mat and
tests/test_dspark_iq.py with this file. The cases are synthetic (seeded random code bytes; no model weights): every
type in blocks of 2 x 512, and rows of the two shapes an expert has (5120 values: w1 / w3; 2304 values: w2).

  python3 tests/iq_decode_ref.py --emit-golden > tests/dspark_iq_golden.h   (regenerate; needs no file)
"""
import io
import json
import os
import random
import re
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
QK = 256
BLOCK_BYTES = {"IQ2_XXS": 66, "IQ3_XXS": 98, "IQ2_S": 82, "IQ3_S": 110}


def f32(x):
    """x rounded to float32 (as a Python float)."""
    return struct.unpack("<f", struct.pack("<f", x))[0]


def f16(b, off):
    return struct.unpack_from("<e", b, off)[0]


def load_grids(path=os.path.join(HERE, "data", "iq_grids_ggml.json")):
    """{type: [[int] * row length] * rows}: gguf-py's construction (hex chars -> bytes -> bit fields -> grid_map)."""
    with open(path) as f:
        js = json.load(f)
    out = {}
    for name in BLOCK_BYTES:
        g = js[name]
        rows, cols = g["grid_shape"]
        gmap = g["grid_map"]
        bits = max(1, (len(gmap) - 1).bit_length())
        per_byte = 8 // bits
        raw = bytes.fromhex(g["grid_hex"])
        vals = []
        for byte in raw:
            for k in range(per_byte):
                vals.append(gmap[(byte >> (k * (8 // per_byte))) & ((1 << bits) - 1)])
        assert len(vals) == rows * cols, (name, len(vals), rows * cols)
        out[name] = [vals[r * cols:(r + 1) * cols] for r in range(rows)]
    return out


def signs7(v7):
    """7 stored sign bits -> 8 (the 8th makes the count of negatives even)."""
    return v7 | ((bin(v7).count("1") & 1) << 7)


def _put(y, db, grid_row, sign_byte, base, sign_shift=0):
    for j, g in enumerate(grid_row):
        v = f32(db * float(g))
        y[base + j] = -v if (sign_byte >> (sign_shift + j)) & 1 else v


def deq_block(t, b, grids):
    """One 256-value super-block (the GGUF bytes, d first) -> 256 float32 values."""
    d = f32(f16(b, 0))
    q = b[2:]
    y = [0.0] * QK
    if t == "IQ2_XXS":   # 8 x (4 grid indices u8 | u32: 4 x 7 sign bits, scale nibble on top)
        G = grids[t]
        for k in range(8):
            aux = struct.unpack_from("<I", q, 8 * k + 4)[0]
            db = f32(f32(d * (0.5 + (aux >> 28))) * 0.25)
            for l in range(4):
                _put(y, db, G[q[8 * k + l]], signs7((aux >> (7 * l)) & 127), 32 * k + 8 * l)
    elif t == "IQ3_XXS":   # 64 grid indices u8, then 8 x u32 (4 x 7 sign bits, scale nibble on top)
        G = grids[t]
        for k in range(8):
            aux = struct.unpack_from("<I", q, 64 + 4 * k)[0]
            db = f32(f32(d * (0.5 + (aux >> 28))) * 0.5)
            for l in range(4):
                s = signs7((aux >> (7 * l)) & 127)
                _put(y, db, G[q[8 * k + 2 * l]], s, 32 * k + 8 * l, 0)
                _put(y, db, G[q[8 * k + 2 * l + 1]], s, 32 * k + 8 * l + 4, 4)
    elif t == "IQ2_S":   # qs[32] low index bits | signs[32] | qh[8] (2 high bits per entry) | scales[8] (2 nibbles)
        G = grids[t]
        qs, sg, qh, sc = q[0:32], q[32:64], q[64:72], q[72:80]
        for k in range(8):
            dbs = [f32(f32(d * (0.5 + (sc[k] & 15))) * 0.25), f32(f32(d * (0.5 + (sc[k] >> 4))) * 0.25)]
            for l in range(4):
                idx = qs[4 * k + l] | (((qh[k] >> (2 * l)) & 3) << 8)
                _put(y, dbs[l // 2], G[idx], sg[4 * k + l], 32 * k + 8 * l)
    elif t == "IQ3_S":   # qs[64] low index bits | qh[8] (1 high bit per entry) | signs[32] | scales[4] (2 nibbles)
        G = grids[t]
        qs, qh, sg, sc = q[0:64], q[64:72], q[72:104], q[104:108]
        for k in range(8):
            db = f32(d * float(1 + 2 * ((sc[k // 2] >> (4 * (k & 1))) & 15)))
            for i in range(8):
                idx = qs[8 * k + i] | (((qh[k] >> i) & 1) << 8)
                _put(y, db, G[idx], sg[4 * k + i // 2], 32 * k + 4 * i, 4 * (i & 1))
    else:
        raise ValueError("unknown i-quant type " + t)
    return y


def deq_rows(t, raw, n, k, grids):
    """GGUF rows [n][k] (blocks with d) -> n * k float32 values, row-major."""
    bb = BLOCK_BYTES[t]
    if k % QK or len(raw) != n * (k // QK) * bb:
        raise ValueError("%s: %d bytes for %d x %d values" % (t, len(raw), n, k))
    out = []
    for b in range(n * (k // QK)):
        out.extend(deq_block(t, raw[b * bb:(b + 1) * bb], grids))
    return out


def f32_bits(vals):
    return [struct.unpack("<I", struct.pack("<f", v))[0] for v in vals]


def fnv64(vals):
    """FNV-1a 64 over the little-endian float32 bytes (as tests/dspark_iq_unit.cpp computes it)."""
    h = 1469598103934665603
    for v in vals:
        for byte in struct.pack("<f", v):
            h = ((h ^ byte) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h


# ---------------------------------------------------------------- golden cases

# the first four blocks of a case: d = 1/256, a negative subnormal, 1.0 and -0.0; later blocks: a random finite fp16
SYN_D = [0x1C00, 0x8003, 0x3C00, 0x8000]
# (name, type, rows, row length, seed)
CASES = [("syn_iq2_s", "IQ2_S", 2, 512, 1000), ("syn_iq2_xxs", "IQ2_XXS", 2, 512, 1001),
         ("syn_iq3_s", "IQ3_S", 2, 512, 1002), ("syn_iq3_xxs", "IQ3_XXS", 2, 512, 1003),
         ("syn_iq2_xxs_row5120", "IQ2_XXS", 1, 5120, 1010),   # one row of a gate / up matrix [2304][5120]
         ("syn_iq2_xxs_rows2304", "IQ2_XXS", 2, 2304, 1011),  # two rows of a down matrix [5120][2304]
         ("syn_iq3_s_rows2304", "IQ3_S", 2, 2304, 1012), ("syn_iq2_s_row5120", "IQ2_S", 1, 5120, 1013),
         ("syn_iq3_xxs_rows2304", "IQ3_XXS", 2, 2304, 1014)]


def synthetic(t, seed, blocks=len(SYN_D)):
    """`blocks` GGUF blocks of type t: seeded random code bytes behind each block's fp16 d."""
    rnd = random.Random(seed)
    bb = BLOCK_BYTES[t]
    raw = bytearray()
    for i in range(blocks):
        d = SYN_D[i] if i < len(SYN_D) else rnd.getrandbits(16)
        while (d >> 10) & 31 == 31:   # (no Inf / NaN scale)
            d = rnd.getrandbits(16)
        raw += struct.pack("<H", d) + bytes(rnd.getrandbits(8) for _ in range(bb - 2))
    return bytes(raw)


def golden_cases():
    cases = []
    for name, t, n, k, seed in CASES:
        src = "synthetic, random.Random(%d): code bytes; d = 1/256, -subnormal, 1, -0, then random finite fp16" % seed
        cases.append((name, t, n, k, src, synthetic(t, seed, n * (k // QK))))
    return cases


def emit_golden(out):
    grids = load_grids()
    out.write("#pragma once\n// GENERATED by tests/iq_decode_ref.py --emit-golden - do not edit.\n"
              "// [dsv4-dspark-iq] i-quant decode goldens: raw GGUF block bytes (synthetic: seeded random code bytes of\n"
              "// every type, no model weights), and the FNV-1a 64 digest plus the first 8 float32 bit patterns that the\n"
              "// reference decoder tests/iq_decode_ref.py gives for them.\n"
              "// DSP_IQ_CASE(name, ggml type, rows, row length, source, digest, h0 .. h7, raw bytes as hex)\n")
    for name, t, n, k, src, raw in golden_cases():
        y = deq_rows(t, raw, n, k, grids)
        head = ", ".join("0x%08xu" % v for v in f32_bits(y[:8]))
        hx = raw.hex()
        lines = "\n".join('    "%s"' % hx[i:i + 112] for i in range(0, len(hx), 112))
        out.write('DSP_IQ_CASE("%s", "%s", %d, %d, "%s", 0x%016xull, %s,\n%s)\n' % (name, t, n, k, src, fnv64(y), head, lines))


def golden_text():
    out = io.StringIO()
    emit_golden(out)
    return out.getvalue()


CASE_RE = re.compile(r'DSP_IQ_CASE\("([^"]+)", "([^"]+)", (\d+), (\d+), "([^"]*)", 0x([0-9a-f]+)ull, ([^\n]*),\n(.*?)\)\n',
                     re.S)


def read_golden(path=os.path.join(HERE, "dspark_iq_golden.h")):
    """[(name, type, rows, row length, source, digest, head bits, raw)] of the committed golden header."""
    with open(path) as f:
        text = f.read()
    out = []
    for m in CASE_RE.finditer(text):
        head = [int(x.strip().rstrip("u"), 16) for x in m.group(7).split(",") if x.strip()]
        raw = bytes.fromhex("".join(re.findall(r'"([0-9a-f]*)"', m.group(8))))
        out.append((m.group(1), m.group(2), int(m.group(3)), int(m.group(4)), m.group(5), int(m.group(6), 16), head, raw))
    return out


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "--emit-golden":
        emit_golden(sys.stdout)
    else:
        sys.exit(__doc__)
