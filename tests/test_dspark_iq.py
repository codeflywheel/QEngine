"""[dsv4-dspark-iq] The stdlib reference i-quant decoder (tests/iq_decode_ref.py) and the decode goldens
(tests/dspark_iq_golden.h) that tests/dspark_iq_unit.cpp checks the engine's gg_repack + gg_deq_mat against.
CPU only, standard library only: python3 tests/test_dspark_iq.py"""
import math
import os
import re
import struct
import unittest

import iq_decode_ref as ref

HERE = os.path.dirname(os.path.abspath(__file__))
GRIDS_H = os.path.join(HERE, "..", "src", "dsv4", "gguf_grids.h")


def block(t, d, body):
    """A GGUF block: fp16 d then the code bytes (padded with zeros to the type's size)."""
    b = struct.pack("<e", d) + bytes(body)
    return b + bytes(ref.BLOCK_BYTES[t] - len(b))


class Grids(unittest.TestCase):
    def test_shapes_and_levels(self):
        g = ref.load_grids()
        self.assertEqual((len(g["IQ2_XXS"]), len(g["IQ2_XXS"][0])), (256, 8))
        self.assertEqual((len(g["IQ2_S"]), len(g["IQ2_S"][0])), (1024, 8))
        self.assertEqual((len(g["IQ3_XXS"]), len(g["IQ3_XXS"][0])), (256, 4))
        self.assertEqual((len(g["IQ3_S"]), len(g["IQ3_S"][0])), (512, 4))
        self.assertEqual(g["IQ2_XXS"][0], [8] * 8)
        self.assertEqual(g["IQ2_XXS"][1], [0x2b] + [8] * 7)   # ggml iq2xxs_grid[1] = 0x080808080808082b
        for t in g:
            self.assertEqual(len({tuple(r) for r in g[t]}), len(g[t]), t)   # distinct grid points

    def test_engine_grids_equal_ggml(self):
        """The engine's tables (src/dsv4/gguf_grids.h) equal the grids built from ggml's own compact form."""
        with open(GRIDS_H) as f:
            text = f.read()
        g = ref.load_grids()
        for t, var, width in (("IQ2_XXS", "gg_iq2xxs_grid", 8), ("IQ2_S", "gg_iq2s_grid", 8),
                              ("IQ3_XXS", "gg_iq3xxs_grid", 4), ("IQ3_S", "gg_iq3s_grid", 4)):
            m = re.search(var + r"\[\d+\] = \{(.*?)\};", text, re.S)
            self.assertIsNotNone(m, var)
            vals = [int(x, 16) for x in re.findall(r"0x([0-9a-fA-F]+)", m.group(1))]
            rows = [[(v >> (8 * j)) & 255 for j in range(width)] for v in vals]
            self.assertEqual(rows, g[t], t)


class Blocks(unittest.TestCase):
    """Hand-computed values from the ggml block definitions."""

    def setUp(self):
        self.g = ref.load_grids()

    def test_iq2_xxs(self):
        y = ref.deq_block("IQ2_XXS", block("IQ2_XXS", 1.0, []), self.g)
        self.assertEqual(y, [1.0] * 256)   # grid 0 = 8s, scale 0: 1 * 0.5 / 4 * 8
        # sub-block 0: grid index 1 for entry 0, sign field of entry 0 = 1 (-> 0x81: values 0 and 7 negative), scale 15
        aux = 1 | (15 << 28)
        y = ref.deq_block("IQ2_XXS", block("IQ2_XXS", 2.0, [1, 0, 0, 0] + list(struct.pack("<I", aux))), self.g)
        db = 2.0 * 15.5 / 4
        self.assertEqual(y[:8], [-db * 0x2b, db * 8, db * 8, db * 8, db * 8, db * 8, db * 8, -db * 8])
        self.assertEqual(y[8:32], [db * 8] * 24)
        self.assertEqual(y[32:], [2.0 * 0.5 / 4 * 8] * 224)

    def test_iq3_s(self):
        y = ref.deq_block("IQ3_S", block("IQ3_S", 1.0, []), self.g)
        self.assertEqual(y, [float(self.g["IQ3_S"][0][j % 4]) for j in range(256)])   # d * (1 + 0) * grid 0
        body = bytearray(108)
        body[64] = 1          # qh of sub-block 0: entry 0 takes grid index 256
        body[72] = 0x10       # signs: entry 1 (bits 4..7 of byte 0), its first value negative
        body[104] = 0x3       # scale nibble of sub-block 0: 3 -> d * 7
        y = ref.deq_block("IQ3_S", block("IQ3_S", 0.5, body), self.g)
        self.assertEqual(y[:4], [3.5 * v for v in self.g["IQ3_S"][256]])
        self.assertEqual(y[4], -3.5 * self.g["IQ3_S"][0][0])
        self.assertEqual(y[32], 0.5 * self.g["IQ3_S"][0][0])

    def test_iq3_xxs_and_iq2_s(self):
        y = ref.deq_block("IQ3_XXS", block("IQ3_XXS", 1.0, []), self.g)
        self.assertEqual(y, [0.25 * self.g["IQ3_XXS"][0][j % 4] for j in range(256)])   # 0.5 / 2
        body = bytearray(80)
        body[72] = 0x50       # sub-block 0: scales 0 (entries 0, 1) and 5 (entries 2, 3)
        y = ref.deq_block("IQ2_S", block("IQ2_S", 1.0, body), self.g)
        self.assertEqual(y[:16], [0.125 * 8] * 16)
        self.assertEqual(y[16:32], [5.5 / 4 * 8] * 16)

    def test_float32_rounding_and_signed_zero(self):
        # d = -0.0: every value is a zero of the value's sign (the engine multiplies, it never adds)
        y = ref.deq_block("IQ2_XXS", block("IQ2_XXS", -0.0, []), self.g)
        self.assertEqual(set(ref.f32_bits(y)), {0x80000000})
        self.assertEqual(ref.f32(0.1), struct.unpack("<f", struct.pack("<f", 0.1))[0])

    def test_bad_sizes(self):
        with self.assertRaises(ValueError):
            ref.deq_rows("IQ2_XXS", bytes(65), 1, 256, self.g)
        with self.assertRaises(ValueError):
            ref.deq_rows("IQ2_XXS", bytes(66), 1, 255, self.g)
        with self.assertRaises(ValueError):
            ref.deq_block("IQ2_XS", bytes(74), self.g)


class Goldens(unittest.TestCase):
    def test_goldens_decode_to_their_digests(self):
        g = ref.load_grids()
        cases = ref.read_golden()
        self.assertGreaterEqual(len(cases), 8)
        self.assertEqual({c[1] for c in cases}, {"IQ2_XXS", "IQ2_S", "IQ3_XXS", "IQ3_S"})
        self.assertLessEqual({5120, 2304}, {c[3] for c in cases})   # rows of both shapes an expert has
        self.assertTrue(all(c[4].startswith("synthetic") for c in cases))   # no model weights in the repo
        for name, t, n, k, src, digest, head, raw in cases:
            y = ref.deq_rows(t, raw, n, k, g)
            self.assertEqual(ref.fnv64(y), digest, name)
            self.assertEqual(ref.f32_bits(y[:8]), head, name)
            self.assertTrue(all(math.isfinite(v) for v in y), name)   # (d is a finite fp16: no Inf / NaN)

    def test_golden_header_is_the_generated_one(self):
        """The committed header is exactly what --emit-golden writes (synthetic bytes only, nothing edited by hand)."""
        with open(os.path.join(HERE, "dspark_iq_golden.h")) as f:
            self.assertEqual(f.read(), ref.golden_text())

    def test_digest_sees_one_flipped_bit(self):
        g = ref.load_grids()
        for name, t, n, k, src, digest, head, raw in ref.read_golden():
            bad = bytearray(raw)
            bad[2] ^= 1   # a code bit of the first block
            self.assertNotEqual(ref.fnv64(ref.deq_rows(t, bytes(bad), n, k, g)), digest, name)


if __name__ == "__main__":
    unittest.main()
