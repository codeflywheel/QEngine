"""[dsv4-vision] CPU tests of the DSV4 image input's server half: server/ds_vision_pre.py (the resize plan, the span
layout, image sources, the engine link) and server/dsv4_chat.py (image blocks). Standard library only, except the
Prepare class, which needs Pillow (in the Docker test stage; skipped where it is not installed).

  python3 tests/test_dsv4_vision.py
"""
import base64
import io
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "server"))

import ds_vision_pre as V  # noqa: E402
import dsv4_chat as C  # noqa: E402

# DeepSeek-V4.1-Flash-1214's vision config (the engine reports it: dsv4_vision_info)
G = V.geometry_from_info([14, 3, 1024, 544 * 544, 129264, 5120, 0, 0])
TOK = G.image_token


class Plan(unittest.TestCase):
    def test_geometry(self):
        self.assertEqual((G.patch, G.merge, G.max_tokens, G.min_pixels, G.image_token, G.max_wh_ratio),
                         (14, 3, 1024, 295936, 129264, None))
        for bad in ([0, 3, 1024, 1, 5, 8, 0, 0], [14, 0, 1024, 1, 5, 8, 0, 0], [14, 3, 4, 1, 5, 8, 0, 0],
                    [14, 3, 1024, 1, -1, 8, 0, 0]):
            with self.assertRaises(ValueError):
                V.geometry_from_info(bad)

    def test_reference_plans(self):
        # (width, height) -> DeepSeek's plan_image_grid (n_h, n_w, best_height, best_width): the cases of Project
        # Maya's serve/test_ds4_vision.py, from the reference code
        cases = {(800, 600): (15, 20, 602, 812), (100, 100): (13, 13, 546, 546), (4000, 3000): (27, 36, 1134, 1512),
                 (5000, 100): (3, 120, 112, 5012), (100, 5000): (120, 3, 5012, 112),
                 (1920, 1080): (23, 41, 966, 1708), (1036, 714): (17, 25, 714, 1036), (20000, 30): (1, 477, 42, 20006)}
        for (w, h), want in cases.items():
            with self.subTest(size=(w, h)):
                got = V.plan(w, h, G)
                self.assertEqual(got, want)
                self.assertLessEqual(V.span_tokens(got[0], got[1]), G.max_tokens)
                self.assertEqual(V.check_grid(got[3], got[2], G), got[:2])   # the engine's rule accepts every plan

    def test_plan_rules(self):
        # below min_pixels (544^2): scaled up; sides rounded UP to a multiple of the patch size
        n_h, n_w, bh, bw = V.plan(100, 100, G)
        self.assertGreaterEqual(bh * bw, G.min_pixels)
        for w, h in ((1, 1), (7, 3000), (3000, 7), (545, 545), (1300, 1300), (12000, 9000), (1, 100000)):
            n_h, n_w, bh, bw = V.plan(w, h, G)
            self.assertEqual((bh % G.patch, bw % G.patch), (0, 0))
            self.assertLessEqual(V.span_tokens(n_h, n_w), G.max_tokens)
            self.assertGreaterEqual(n_h * n_w, 1)
        # a picture that fits is not shrunk: 1036 x 714 keeps its size
        self.assertEqual(V.plan(1036, 714, G)[2:], (714, 1036))
        self.assertEqual(V.span_tokens(15, 20), 15 * 21 + 2)
        with self.assertRaises(V.ImageError):
            V.plan(0, 100, G)

    def test_check_grid(self):
        self.assertEqual(V.check_grid(812, 602, G), (15, 20))
        for w, h in ((813, 602), (812, 600), (0, 14), (14, -14)):   # not multiples of the patch / no pixels
            with self.assertRaises(V.ImageError):
                V.check_grid(w, h, G)
        with self.assertRaises(V.ImageError) as cm:   # 40 x 41 + 2 = 1642 tokens: over the limit
            V.check_grid(1680, 1680, G)
        self.assertEqual(cm.exception.status, 400)
        self.assertEqual(V.check_grid(1302, 1302, G), (31, 31))   # 31 x 32 + 2 = 994


def b64(data):
    return base64.b64encode(data).decode()


class Sources(unittest.TestCase):
    def test_accepted(self):
        raw = bytes(range(256)) * 3
        self.assertEqual(V.image_bytes("data:image/png;base64," + b64(raw)), raw)
        self.assertEqual(V.image_bytes("DATA:image/jpeg;BASE64," + b64(raw)), raw)
        self.assertEqual(V.image_bytes(b64(raw)), raw)                        # Anthropic source.data
        wrapped = "\n".join(b64(raw)[i:i + 76] for i in range(0, len(b64(raw)), 76))
        self.assertEqual(V.image_bytes(wrapped), raw)                         # line-wrapped base64

    def test_refused_are_400(self):
        raw = b"x" * 100
        bad = ["http://example.com/a.png", "https://example.com/a.png", "HTTPS://EXAMPLE.COM/a.png",   # never fetched
               "file:///etc/passwd", "ftp://host/a.png", "/etc/passwd", "",
               "data:image/png," + b64(raw),                 # a data: URL without base64 data
               "data:image/png;base64",                      # ... without any data
               "data:image/png;base64,@@@not base64@@@", "data:image/png;base64,"]
        for src in bad:
            with self.subTest(src=src[:40]):
                with self.assertRaises(V.ImageError) as cm:
                    V.image_bytes(src)
                self.assertEqual((cm.exception.status, cm.exception.etype), (400, "invalid_request_error"))
        for src in bad[:3]:   # the URL refusal says what to send instead
            with self.assertRaises(V.ImageError) as cm:
                V.image_bytes(src)
            self.assertIn("not fetched", str(cm.exception))
        for src in (None, 5, b"bytes", {"url": "x"}):
            with self.assertRaises(V.ImageError):
                V.image_bytes(src)

    def test_byte_cap(self):
        raw = b"\x00" * 3000
        self.assertEqual(V.image_bytes(b64(raw), max_bytes=3000), raw)
        with self.assertRaises(V.ImageError) as cm:
            V.image_bytes(b64(raw), max_bytes=2999)
        self.assertEqual(cm.exception.status, 400)
        with self.assertRaises(V.ImageError):
            V.image_bytes("data:image/png;base64," + b64(raw), max_bytes=1000)
        self.assertEqual(V.MAX_IMAGE_BYTES, 64 << 20)
        # the decoded size is bounded too: a small file can hold a huge picture. At most 40 megapixels are decoded
        # (120 MB as RGB): an 8K screenshot (33 MP) fits, a decompression bomb does not
        self.assertEqual(V.MAX_SOURCE_PIXELS, 40_000_000)


def pic(w, h, v=1):
    rgb = bytes([v]) * (w * h * 3)
    return V.Picture(w, h, rgb, V.fingerprint(w, h, rgb))


class Expand(unittest.TestCase):
    def test_fingerprint(self):
        # the first 16 bytes of SHA-256(width LE32 | height LE32 | pixels): the engine computes the same value for
        # pixels it hashes itself (dsv4_vision_plan.h img_fp; tests/dsv4_vision_plan_unit.cpp holds the same constant)
        px = bytes((i * 7 + 3) & 255 for i in range(28 * 14 * 3))
        self.assertEqual(V.fingerprint(28, 14, px).hex(), "67c10717cb215345f951a7ac4583c1a5")
        self.assertNotEqual(V.fingerprint(14, 28, px), V.fingerprint(28, 14, px))    # the same bytes, another geometry
        self.assertNotEqual(V.fingerprint(28, 14, px[:-1] + b"\0"), V.fingerprint(28, 14, px))
        self.assertEqual(len(V.fingerprint(1, 1, b"abc")), 16)

    def test_spans(self):
        a, b = pic(42, 28, 1), pic(84, 42, 2)                      # grids 1 x 1 (4 tokens) and 1 x 2 (5 tokens)
        ids, mm = V.expand([5, TOK, 6, TOK, 7], [a, b], G)
        self.assertEqual(ids, [5] + [TOK] * 4 + [6] + [TOK] * 5 + [7])
        self.assertEqual([(s, w, h) for s, w, h, _, _ in mm], [(1, 42, 28), (6, 84, 42)])
        self.assertIs(mm[0][3], a.rgb)
        self.assertEqual([m[4] for m in mm], [a.fp, b.fp])
        self.assertEqual(V.expand([5, 6, 7], [], G), ([5, 6, 7], []))
        big = pic(812, 602)
        ids, mm = V.expand([TOK], [big], G)
        self.assertEqual((len(ids), mm[0][0]), (15 * 21 + 2, 0))
        self.assertTrue(all(t == TOK for t in ids))

    def test_mismatch_is_400(self):
        a = pic(42, 28)
        for ids, pics in (([5, TOK, 6], [a, a]), ([5, TOK, TOK, 6], [a]), ([5, 6], [a]), ([TOK], [])):
            with self.assertRaises(V.ImageError) as cm:
                V.expand(ids, pics, G)
            self.assertEqual(cm.exception.status, 400)
        with self.assertRaises(V.ImageError):   # pixels the engine would refuse never reach it
            V.expand([TOK], [V.Picture(43, 28, b"\0" * (43 * 28 * 3), b"\0" * 16)], G)

    def fake_pictures(self, calls, **kw):
        def fake_prepare(data, g):
            calls.append(data)
            if data.startswith(b"BAD"):
                raise V.ImageError("image input: the image could not be read (test)")
            return 42, 28, bytes([data[0]]) * (42 * 28 * 3)
        return V.Pictures(G, prepare_fn=fake_prepare, **kw)

    def test_pictures(self):
        calls = []
        p = self.fake_pictures(calls, max_bytes=1000)
        src = "data:image/png;base64," + b64(b"\x07img")
        ids, mm = p.build([src, b64(b"\x09other")], [1, TOK, 2, TOK])
        self.assertEqual(ids, [1] + [TOK] * 4 + [2] + [TOK] * 4)
        self.assertEqual([(s, w, h, rgb[0]) for s, w, h, rgb, _ in mm], [(1, 42, 28, 7), (6, 42, 28, 9)])
        self.assertEqual(mm[0][4], V.fingerprint(42, 28, mm[0][3]))   # the fingerprint: computed once, with the picture
        ids2, mm2 = p.build([src], [TOK])                             # the same bytes again: not prepared again
        self.assertEqual(len(calls), 2)
        self.assertIs(mm2[0][3], mm[0][3])
        for bad in ("https://example.com/x.png", b64(b"BAD image"), b64(b"x" * 1001)):
            with self.assertRaises(V.ImageError):
                p.build([bad], [TOK])
        with self.assertRaises(V.ImageError):               # an image without its placeholder
            p.build([src], [1, 2, 3])

    def test_picture_cache_is_bounded_by_bytes(self):
        # the prepared pictures are kept by their pixel bytes (a picture is at most ~5.4 MB at 1,024 tokens): the limit
        # is bytes, not a count, so many small pictures stay and a few large ones cannot grow it
        n = 42 * 28 * 3                                      # the fake picture's pixel bytes
        calls = []
        q = self.fake_pictures(calls, keep_bytes=2 * n + 10)
        srcs = [b64(bytes([i]) + b"pic") for i in range(4)]
        for s in srcs:
            q.picture(s)
        self.assertEqual((len(q._cache), q.cached_bytes()), (2, 2 * n))   # the two most recent stay
        q.picture(srcs[3])
        q.picture(srcs[2])
        self.assertEqual(len(calls), 4)                      # ... and are not prepared again
        q.picture(srcs[0])
        self.assertEqual(len(calls), 5)                      # the oldest was dropped
        self.assertEqual(q.cached_bytes(), 2 * n)
        one = self.fake_pictures([], keep_bytes=n - 1)       # a picture larger than the limit is used, not kept
        self.assertEqual(one.picture(srcs[0]).width, 42)
        self.assertEqual((len(one._cache), one.cached_bytes()), (0, 0))
        self.assertEqual(V.Pictures(G).keep_bytes, 64 << 20)  # the default: 64 MiB

    def test_order(self):
        # the renderer may write the image blocks in another order than the request lists them (tool results are put
        # in the order of their calls): it reports the order, and each placeholder gets its own picture
        p = self.fake_pictures([])
        srcs = [b64(b"\x01a"), b64(b"\x02b"), b64(b"\x03c")]
        ids, mm = p.build(srcs, [TOK, 9, TOK, 9, TOK], order=[2, 0, 1])
        self.assertEqual([m[3][0] for m in mm], [3, 1, 2])
        ids, mm = p.build(srcs, [TOK, 9, TOK, 9, TOK])     # no order given: the request's
        self.assertEqual([m[3][0] for m in mm], [1, 2, 3])
        for bad in ([0, 1], [0, 1, 1], [0, 1, 3], [0, 1, None], [0, 1, 2, 2]):   # an image dropped, written twice, unknown
            with self.assertRaises(V.ImageError) as cm:
                p.build(srcs, [TOK, 9, TOK, 9, TOK], order=bad)
            self.assertEqual(cm.exception.status, 400)


class FakeLib:
    """dsv4_clear_images / dsv4_add_image_fp of the C API (src/dsv4/dsv4_capi.cpp): the calls, a scripted return code"""

    def __init__(self, rc=0, fail_at=None):
        self.calls, self.rc, self.fail_at, self.want = [], rc, fail_at, []

    def dsv4_clear_images(self, h):
        self.calls.append(("clear",))
        self.want = []

    def dsv4_add_image_fp(self, h, start, w, hh, fp, rgb):
        self.calls.append(("add", start, w, hh, fp, None if rgb is None else len(rgb)))
        n = sum(1 for c in self.calls if c[0] == "add")
        rc = self.rc if (self.fail_at is None or n == self.fail_at) else 0
        if rc == 0:
            self.want.append((start, w, hh, fp, rgb is not None))
        return rc

    def adds(self):
        return [c for c in self.calls if c[0] == "add"]


def mm_of(*specs):
    """[(start, width, height, fill byte)] -> an mm list"""
    out = []
    for start, w, h, v in specs:
        p = pic(w, h, v)
        out.append((start, p.width, p.height, p.rgb, p.fp))
    return out


class EngineLink(unittest.TestCase):
    def test_register(self):
        mm = mm_of((1, 42, 28, 1), (9, 84, 42, 2))
        lib = FakeLib()
        V.register(lib, 1, mm)
        self.assertEqual(lib.calls, [("clear",), ("add", 1, 42, 28, mm[0][4], 3528), ("add", 9, 84, 42, mm[1][4], 10584)])
        lib = FakeLib()
        V.register(lib, 1, mm, rows=False)                  # for a reuse probe: fingerprints and spans, no pixels
        self.assertEqual(lib.calls, [("clear",), ("add", 1, 42, 28, mm[0][4], None), ("add", 9, 84, 42, mm[1][4], None)])
        lib = FakeLib()
        V.register(lib, 1, None)                            # a text request: the list is emptied
        self.assertEqual(lib.calls, [("clear",)])

    def test_refusals(self):
        mm = mm_of((1, 42, 28, 1), (9, 84, 42, 2))
        for rc in (-1, -2):   # image input off / a picture the engine refuses: the request's fault
            lib = FakeLib(rc, fail_at=2)
            with self.assertRaises(V.ImageRefused) as cm:
                V.register(lib, 1, mm)
            self.assertEqual(cm.exception.status, 400)
            self.assertEqual(lib.calls[-1], ("clear",))     # no half-registered list stays behind
        lib = FakeLib(-3, fail_at=1)                        # the tower failed: an engine error, not a 400
        with self.assertRaises(RuntimeError) as cm:
            V.register(lib, 1, mm)
        self.assertNotIsInstance(cm.exception, V.ImageError)
        self.assertEqual(lib.calls[-1], ("clear",))
        lib = FakeLib()
        with self.assertRaises(V.ImageRefused):             # bytes that are not width x height x 3
            V.register(lib, 1, [(0, 42, 28, b"short", b"\0" * 16)])
        self.assertEqual([c[0] for c in lib.calls], ["clear", "clear"])

    def test_link(self):
        lib = FakeLib()
        link = V.EngineLink(lib, 1)
        mm = mm_of((1, 42, 28, 1))
        self.assertTrue(link.use(mm))
        self.assertFalse(link.use(mm))                       # unchanged: not sent again
        self.assertFalse(link.use(mm_of((1, 42, 28, 1))))    # the same picture in other buffers: the same list
        self.assertEqual(len(lib.calls), 2)
        self.assertTrue(link.use(None))                      # a text request: the list is emptied
        self.assertFalse(link.use(None))
        self.assertFalse(link.use([]))
        self.assertEqual(lib.calls[-1], ("clear",))
        lib.rc, lib.fail_at = -2, None                       # a refusal: nothing counts as registered
        with self.assertRaises(V.ImageRefused):
            link.use(mm)
        lib.rc = 0
        self.assertTrue(link.use(mm))

    def test_link_probe_then_start(self):
        # a reuse probe sends fingerprints only (no pixels: the engine encodes nothing and hashes nothing); the start
        # of the same pictures then sends the pixels; a probe after that start sends nothing
        lib = FakeLib()
        link = V.EngineLink(lib, 1)
        mm = mm_of((1, 42, 28, 1))
        self.assertTrue(link.use(mm, rows=False))
        self.assertEqual(lib.adds()[-1][5], None)
        self.assertFalse(link.use(mm, rows=False))           # probed again (every 0.5 s while queued): nothing sent
        self.assertTrue(link.use(mm))                        # the start: with the pixels
        self.assertEqual(lib.adds()[-1][5], 42 * 28 * 3)
        self.assertFalse(link.use(mm, rows=False))           # the engine has more than a probe needs
        self.assertFalse(link.use(mm))
        self.assertEqual(len(lib.adds()), 2)

    def test_link_tells_pictures_by_content(self):
        # two pictures of one size at one position differ by their fingerprints, whatever buffers hold them (a freed
        # buffer's identity passes to the next one of its size: found in review, the engine kept the first picture)
        lib = FakeLib()
        link = V.EngineLink(lib, 1)
        for i in range(50):
            mm = mm_of((1, 42, 28, i))
            self.assertTrue(link.use(mm), f"picture {i} was taken for the one before it")
            del mm
        self.assertEqual(len(lib.adds()), 50)

    def test_key(self):
        a = mm_of((1, 42, 28, 1))
        self.assertEqual(V.mm_key(a), V.mm_key(mm_of((1, 42, 28, 1))))            # by content, not by buffer
        self.assertNotEqual(V.mm_key(a), V.mm_key(mm_of((2, 42, 28, 1))))         # another position
        self.assertNotEqual(V.mm_key(a), V.mm_key(mm_of((1, 42, 28, 2))))         # another picture
        self.assertIsNone(V.mm_key(None))
        self.assertIsNone(V.mm_key([]))


class FakeEncLib(FakeLib):
    """... plus dsv4_encode_image (the encode ahead): its calls, a return code per fingerprint, an optional gate that
    holds an encode until the test lets it go (the tower takes a third of a second per picture)"""

    def __init__(self, rc=0, fail_at=None):
        super().__init__(rc, fail_at)
        import threading
        self.enc, self.enc_rc, self.cached, self.boom = [], {}, set(), None
        self.gate, self.entered = None, threading.Event()
        self.enc_threads, self.inline = set(), 0   # inline: pictures the start had to encode itself (the engine's fallback)
        self.held, self.rel = [], []               # fingerprints held for their requests now; every dsv4_release_image

    def dsv4_add_image_fp(self, h, start, w, hh, fp, rgb):
        rc = super().dsv4_add_image_fp(h, start, w, hh, fp, rgb)
        if rc == 0 and rgb is not None and bytes(fp) not in self.cached:
            self.inline += 1
            self.cached.add(bytes(fp))
        return rc

    def dsv4_encode_image(self, h, w, hh, fp, rgb):
        import threading
        self.enc_threads.add(threading.get_ident())
        self.enc.append((w, hh, bytes(fp), len(rgb)))
        self.entered.set()
        if self.gate is not None:
            self.gate.wait(10)
        if self.boom is not None:
            raise self.boom
        rc = self.enc_rc.get(bytes(fp), 0)
        if rc >= 0:
            self.cached.add(bytes(fp))
        if rc == 0:
            self.held.append(bytes(fp))
        return rc

    def dsv4_release_image(self, h, fp):
        self.rel.append(bytes(fp))
        if bytes(fp) in self.held:
            self.held.remove(bytes(fp))
            return 1
        return 0


def until(cond, seconds=5.0):
    import time
    t0 = time.time()
    while not cond():
        if time.time() - t0 > seconds:
            return False
        time.sleep(0.002)
    return True


class Ahead(unittest.TestCase):
    """ds_vision_pre.Ahead: the pictures of queued requests are encoded by a worker thread before their request
    starts, so the scheduler thread never runs the tower (GPU check: four new pictures froze every other stream for
    2.2 s). start=False: no thread, the test runs one encode per step()."""

    def setUp(self):
        self.lib = FakeEncLib()
        self.p = [pic(42, 28, i) for i in range(1, 6)]
        self.mm = lambda *idx: [(1 + 10 * k, self.p[i].width, self.p[i].height, self.p[i].rgb, self.p[i].fp) for k, i in enumerate(idx)]

    def test_text_requests_are_always_ready(self):
        a = V.Ahead(self.lib, 1, start=False)
        a.prepare(None)
        a.prepare([])
        self.assertTrue(a.ready(None) and a.ready([]))
        self.assertIsNone(a.failure(None))
        a.release(None)
        self.assertEqual(self.lib.enc, [])

    def test_ready_after_every_picture_is_encoded(self):
        a = V.Ahead(self.lib, 1, start=False)
        mm = self.mm(0, 1)
        a.prepare(mm)
        self.assertFalse(a.ready(mm))                       # queued: the request must not start
        self.assertEqual(self.lib.enc, [])                  # (prepare and ready run nothing themselves)
        self.assertTrue(a.step())
        self.assertFalse(a.ready(mm))                       # one of two
        self.assertTrue(a.step())
        self.assertTrue(a.ready(mm))
        self.assertFalse(a.step())                          # nothing left
        self.assertEqual(self.lib.enc, [(42, 28, self.p[0].fp, 3528), (42, 28, self.p[1].fp, 3528)])   # in order, with pixels
        self.assertIsNone(a.failure(mm))
        self.assertEqual(a.stats()["encoded"], 2)
        a.release(mm)
        self.assertEqual(a.stats()["tracked"], 0)            # nothing is remembered past the request: the engine's cache is the memory

    def test_one_encode_for_a_picture_two_requests_bring(self):
        a = V.Ahead(self.lib, 1, start=False)
        m1, m2 = self.mm(0), self.mm(1, 0)
        a.prepare(m1)
        a.prepare(m2)
        while a.step():
            pass
        self.assertEqual(len(self.lib.enc), 2)
        self.assertTrue(a.ready(m1) and a.ready(m2))
        a.release(m1)
        self.assertTrue(a.ready(m2))                        # still wanted by the second request
        self.assertEqual(len(self.lib.enc), 2)
        a.release(m2)
        self.assertEqual(a.stats()["tracked"], 0)

    def test_a_cancelled_request_takes_its_queued_encodes_with_it(self):
        a = V.Ahead(self.lib, 1, start=False)
        m1, m2 = self.mm(0, 1), self.mm(1, 2)
        a.prepare(m1)
        a.prepare(m2)
        a.release(m1)                                       # its client left while it was queued
        while a.step():
            pass
        self.assertEqual([e[2] for e in self.lib.enc], [self.p[1].fp, self.p[2].fp])   # picture 0 was never encoded
        self.assertEqual(a.stats()["cancelled"], 1)
        self.assertTrue(a.ready(m2))
        a.release(m1)                                       # a second release of the same request changes nothing
        self.assertTrue(a.ready(m2))

    def test_failure_makes_the_request_ready_and_is_reported(self):
        a = V.Ahead(self.lib, 1, start=False)
        mm = self.mm(0, 1)
        self.lib.enc_rc[self.p[1].fp] = -2
        a.prepare(mm)
        while a.step():
            pass
        self.assertTrue(a.ready(mm))                        # it may start: the start answers with the error
        self.assertEqual(a.failure(mm), (-2, 11, 42, 28))
        self.assertIsNone(a.failure(self.mm(0)))
        self.assertEqual(a.stats()["failed"], 1)
        a.release(mm)
        del self.lib.enc_rc[self.p[1].fp]                   # nothing of the failure stays: the same picture again is tried again
        a.prepare(mm)
        while a.step():
            pass
        self.assertIsNone(a.failure(mm))
        self.assertTrue(a.ready(mm))
        self.assertEqual(len(self.lib.enc), 4)

    def test_the_same_checks_as_the_start(self):
        # what dsv4_add_image_fp is never given, dsv4_encode_image is not given either: bytes that are not width x
        # height x 3 (the C side reads the buffer by the size it is told) or a fingerprint that is not 16 bytes. The
        # request is refused (400) at its start, and the library was not called
        a = V.Ahead(self.lib, 1, start=False)
        short = [(1, 42, 28, b"short", self.p[0].fp)]
        badfp = [(1, 42, 28, self.p[1].rgb, b"12345")]
        import contextlib
        import io
        out = io.StringIO()
        for mm in (short, badfp):
            with contextlib.redirect_stdout(out):
                a.prepare(mm)
                a.ready(mm)
            self.assertFalse(a.step())                      # nothing was queued for the tower
            self.assertTrue(a.ready(mm))
            self.assertEqual(a.failure(mm), (-2, 1, 42, 28))
            with self.assertRaises(V.ImageRefused) as cm:
                V.raise_encode(*a.failure(mm))
            self.assertEqual(cm.exception.status, 400)
            a.release(mm)
        self.assertEqual(self.lib.enc, [])
        self.assertEqual(a.stats()["tracked"], 0)
        log = out.getvalue()                                 # the 400 says "see the server log": the log has the reason, once each
        self.assertEqual(log.count("\n"), 2)
        self.assertIn("5 bytes for a picture of 42 x 28 pixels", log)
        self.assertIn("fingerprint of 5 bytes", log)
        # a geometry the engine refuses comes back from the C call itself (the same grid check as dsv4_add_image): 400;
        # a tower failure is an engine error, not the client's fault
        good, bad = self.mm(0), self.mm(1)
        self.lib.enc_rc[self.p[0].fp] = -2
        self.lib.enc_rc[self.p[1].fp] = -3
        a.prepare(good)
        a.prepare(bad)
        while a.step():
            pass
        with self.assertRaises(V.ImageRefused):
            V.raise_encode(*a.failure(good))
        with self.assertRaises(RuntimeError) as cm:
            V.raise_encode(*a.failure(bad))
        self.assertNotIsInstance(cm.exception, V.ImageError)

    def test_nothing_of_a_cancelled_request_stays(self):
        # the pixels and the bookkeeping of a request that left: queued, running or done, nothing keeps them
        import sys
        import threading

        def one(i):
            rgb = bytes(bytearray(self.p[i].rgb))           # a buffer of its own: its references can be counted
            return rgb, [(1, 42, 28, rgb, self.p[i].fp)]

        a = V.Ahead(self.lib, 1, start=False)
        rgb, mm = one(0)                                    # cancelled while queued
        n0 = sys.getrefcount(rgb)
        a.prepare(mm)
        self.assertEqual(sys.getrefcount(rgb), n0 + 1)      # (queued: the worker's entry holds the pixels)
        a.release(mm)
        self.assertEqual(sys.getrefcount(rgb), n0)
        rgb, mm = one(1)                                    # encoded, then its request ends
        n0 = sys.getrefcount(rgb)
        a.prepare(mm)
        a.step()
        self.assertEqual(sys.getrefcount(rgb), n0)          # (encoded: the pixels are not needed any more)
        a.release(mm)
        self.assertEqual(sys.getrefcount(rgb), n0)
        self.assertEqual((a.stats()["tracked"], a._reqs, len(a._q), a._qbytes), (0, {}, 0, 0))
        self.lib.gate = threading.Event()                   # cancelled while the tower runs
        b = V.Ahead(self.lib, 1)
        try:
            rgb, mm = one(2)
            n0 = sys.getrefcount(rgb)
            self.lib.entered.clear()
            b.prepare(mm)
            self.assertTrue(self.lib.entered.wait(5))
            b.release(mm)
            self.lib.gate.set()
            self.assertTrue(until(lambda: b.stats()["tracked"] == 0 and b.stats()["running"] == 0))
            self.assertTrue(until(lambda: sys.getrefcount(rgb) == n0))
            self.assertEqual((b._reqs, len(b._q), b._qbytes), ({}, 0, 0))
        finally:
            self.lib.gate.set()
            b.close()

    def test_rows_are_held_for_their_request_and_released_once(self):
        # every encode the engine holds (dsv4_encode_image 0) is released exactly once, when the last request that
        # wanted the picture is over; what was never encoded, or failed, or was not held, is not released
        lib = self.lib
        a = V.Ahead(lib, 1, start=False)
        m1, m2 = self.mm(0, 1), self.mm(1, 2)
        a.prepare(m1)
        a.prepare(m2)
        while a.step():
            pass
        self.assertEqual(sorted(lib.held), sorted(p.fp for p in self.p[:3]))
        self.assertEqual(a.stats()["held"], 3)
        a.release(m1)
        self.assertEqual(lib.rel, [self.p[0].fp])            # picture 1 is still wanted by the second request
        a.release(m2)
        self.assertEqual(sorted(lib.rel), sorted(p.fp for p in self.p[:3]))
        self.assertEqual((lib.held, a.stats()["held"]), ([], 0))
        a.release(m2)                                        # (released again: nothing more)
        self.assertEqual(len(lib.rel), 3)
        # cancelled while queued: never encoded, nothing to release
        m3 = self.mm(3)
        a.prepare(m3)
        a.release(m3)
        self.assertFalse(a.step())
        self.assertEqual(len(lib.rel), 3)
        # failed: nothing is held. Encoded but not held (the engine's bound, code 1): ready, counted, nothing to release
        lib.enc_rc[self.p[3].fp] = -3
        lib.enc_rc[self.p[4].fp] = 1
        m4 = self.mm(3, 4)
        a.prepare(m4)
        while a.step():
            pass
        self.assertTrue(a.ready(m4))
        self.assertEqual(a.failure(m4)[0], -3)
        self.assertIsNone(a.failure(self.mm(4)))
        self.assertEqual((a.stats()["not_held"], a.stats()["held"]), (1, 0))
        a.release(m4)
        self.assertEqual(len(lib.rel), 3)

    def test_a_request_cancelled_while_the_tower_runs_releases_its_rows(self):
        import threading
        lib = self.lib
        lib.gate = threading.Event()
        a = V.Ahead(lib, 1)
        try:
            mm = self.mm(0)
            a.prepare(mm)
            self.assertTrue(lib.entered.wait(5))
            a.release(mm)                                   # the encode cannot be stopped; its rows must not stay held
            self.assertEqual(lib.rel, [])
            lib.gate.set()
            self.assertTrue(until(lambda: lib.rel == [self.p[0].fp]))
            self.assertEqual((lib.held, a.stats()["tracked"]), ([], 0))
            m2 = self.mm(1)                                 # close gives back what is still held
            a.prepare(m2)
            self.assertTrue(until(lambda: a.ready(m2)))
            self.assertEqual(lib.held, [self.p[1].fp])
        finally:
            lib.gate.set()
            a.close()
        self.assertEqual(lib.held, [])

    def test_cancel_with_pictures_in_every_state(self):
        # the GPU check's third cancel (client gone after 1 s, four new pictures): two encoded and held, one in the
        # tower, one still queued. After the cancel and the end of the running encode nothing is left: no queue, no
        # tracked picture, no hold in the engine
        import threading

        class Lib(FakeEncLib):
            def dsv4_encode_image(self, h, w, hh, fp, rgb):
                if len(self.enc) == 2:                      # the third encode is the one the cancel finds running
                    self.third.set()
                    self.go.wait(10)
                return super().dsv4_encode_image(h, w, hh, fp, rgb)

        lib = Lib()
        lib.third, lib.go = threading.Event(), threading.Event()
        a = V.Ahead(lib, 1)
        try:
            mm = self.mm(0, 1, 2, 3)
            a.prepare(mm)
            self.assertTrue(lib.third.wait(5))
            st = a.stats()
            self.assertEqual((st["held"], st["running"], st["queued"]), (2, 1, 1))
            a.release(mm)                                   # the client left
            st = a.stats()
            self.assertEqual((st["held"], st["running"], st["queued"], st["cancelled"]), (0, 1, 0, 1))
            self.assertEqual(sorted(lib.rel), sorted([self.p[0].fp, self.p[1].fp]))
            lib.go.set()
            self.assertTrue(until(lambda: a.stats()["running"] == 0 and a.stats()["tracked"] == 0))
            self.assertTrue(until(lambda: lib.held == []))
            self.assertEqual(sorted(lib.rel), sorted(p.fp for p in self.p[:3]))   # each hold given back once
            self.assertEqual(len(lib.enc), 3)               # the queued one never reached the tower
            self.assertEqual((a._reqs, len(a._q), a._qbytes), ({}, 0, 0))
        finally:
            lib.go.set()
            a.close()

    def test_a_dead_worker_does_not_hold_requests_back(self):
        # whatever ends the worker's thread (found in review: its own log line failing on a closed stdout, or the
        # wake callback raising), no request may wait for it forever
        import contextlib
        import io
        import threading

        class Closed(io.TextIOBase):
            def write(self, text):
                raise BrokenPipeError("stdout gone")

        lib = self.lib
        lib.boom = OSError("ctypes: bad call")              # 1) the log line of a failed call fails itself
        a = V.Ahead(lib, 1)
        try:
            m1 = self.mm(0)
            with contextlib.redirect_stdout(Closed()):
                a.prepare(m1)
                self.assertTrue(until(lambda: a.ready(m1)))  # the picture failed; the request is ready for its answer
            self.assertEqual(a.failure(m1)[0], -3)
            lib.boom = None
            m2 = self.mm(1)
            a.prepare(m2)
            self.assertTrue(until(lambda: a.ready(m2) and a.failure(m2) is None))   # the worker goes on
            self.assertTrue(a.alive())
        finally:
            a.close()
        calls = []

        def wake():                                         # 2) the wake callback raises
            calls.append(1)
            raise RuntimeError("wake failed")

        b = V.Ahead(FakeEncLib(), 1, on_done=wake)
        try:
            m3, m4 = self.mm(2), self.mm(3)
            with contextlib.redirect_stdout(io.StringIO()):
                b.prepare(m3)
                self.assertTrue(until(lambda: b.ready(m3)))
                b.prepare(m4)
                self.assertTrue(until(lambda: b.ready(m4)))
            self.assertEqual(len(calls), 2)
            self.assertTrue(b.alive())
        finally:
            b.close()
        # 3) the thread is gone for a reason nobody foresaw: the queue is given up, requests start and encode inline
        c = V.Ahead(FakeEncLib(), 1)
        try:
            c._take = lambda: (_ for _ in ()).throw(SystemExit)    # (ends the thread from inside its loop)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                m5 = self.mm(4)
                c.prepare(m5)
                self.assertTrue(until(lambda: not c.alive()))
                self.assertTrue(c.ready(m5))                # not: False for ever
                self.assertTrue(c.ready(m5))
                m6 = self.mm(0)
                c.prepare(m6)
                self.assertTrue(c.ready(m6))
            self.assertEqual(out.getvalue().count("vision worker"), 1)   # said once
            self.assertIn("inline", out.getvalue())
        finally:
            c.close()

    def test_a_library_that_raises_fails_the_picture_not_the_worker(self):
        a = V.Ahead(self.lib, 1, start=False)
        mm, m2 = self.mm(0), self.mm(1)
        self.lib.boom = OSError("access violation")
        a.prepare(mm)
        self.assertTrue(a.step())
        self.assertEqual(a.failure(mm)[0], -3)
        self.lib.boom = None
        a.prepare(m2)
        self.assertTrue(a.step())
        self.assertTrue(a.ready(m2) and a.failure(m2) is None)

    def test_the_queue_is_bounded(self):
        a = V.Ahead(self.lib, 1, max_pictures=2, start=False)
        m1, m2 = self.mm(0, 1), self.mm(2, 3)
        a.prepare(m1)
        a.prepare(m2)                                       # no room: its pictures wait outside the queue
        self.assertEqual(a.stats()["queued"], 2)
        self.assertFalse(a.ready(m2))
        self.assertEqual(a.stats()["queued"], 2)            # asking again does not grow it
        a.step()
        self.assertFalse(a.ready(m2))                       # ... and takes the room that got free
        self.assertEqual(a.stats()["queued"], 2)
        while a.step():
            pass
        self.assertTrue(a.ready(m1))
        self.assertFalse(a.ready(m2))                       # picture 3 joined only now
        while a.step():
            pass
        self.assertTrue(a.ready(m2))
        self.assertEqual(len(self.lib.enc), 4)
        # bytes: two pictures of 3528 bytes do not wait together under a limit of 4000; one larger than the limit still goes
        b = V.Ahead(self.lib, 1, max_bytes=4000, start=False)
        b.prepare(m1)
        self.assertEqual(b.stats()["queued"], 1)
        c = V.Ahead(self.lib, 1, max_bytes=100, start=False)
        c.prepare(m1)
        self.assertEqual(c.stats()["queued"], 1)
        while c.step():
            c.ready(m1)
        self.assertTrue(c.ready(m1))

    def test_the_worker_thread_never_holds_up_its_callers(self):
        import threading
        import time
        self.lib.gate = threading.Event()                   # the tower is busy until the test lets go
        done = []
        a = V.Ahead(self.lib, 1, on_done=lambda: done.append(1))
        try:
            m1, m2 = self.mm(0), self.mm(1)
            t0 = time.time()
            a.prepare(m1)
            a.prepare(m2)
            self.assertTrue(self.lib.entered.wait(5))       # the worker is inside the first encode
            for _ in range(100):                            # the scheduler asks every round: an answer at once
                self.assertFalse(a.ready(m1))
                self.assertFalse(a.ready(m2))
            self.assertLess(time.time() - t0, 2.0)
            self.assertEqual(a.stats()["running"], 1)
            a.release(m2)                                   # queued behind the running one: cancelled
            a.release(m1)                                   # running: it ends by itself, then nothing is kept
            self.lib.gate.set()
            self.assertTrue(until(lambda: a.stats()["running"] == 0 and a.stats()["tracked"] == 0))
            self.assertEqual(len(self.lib.enc), 1)
            self.assertEqual(done, [1])                     # the scheduler is woken once per finished encode
            m3 = self.mm(2)
            a.prepare(m3)
            self.assertTrue(until(lambda: a.ready(m3)))
        finally:
            self.lib.gate.set()
            a.close()
        self.assertFalse(a.alive())
        m4 = self.mm(3)                                     # after close nothing waits for a worker that is gone
        n = a.stats()["tracked"]
        a.prepare(m4)
        self.assertEqual(a.stats()["tracked"], n)           # (nothing is queued for it either)
        self.assertTrue(a.ready(m4))
        self.assertEqual(len(self.lib.enc), 2)


class Sched(unittest.TestCase):
    """server/pics_sched.py: the scheduler's side of the encode ahead, in a module that imports without the web packages (app.py
    needs the web packages): which queued requests are candidates, a request's pictures handed to the worker and
    taken back, the worker's wake. And that app.py calls them where it must (its own tests run in the docker job)."""

    class Eng:
        def __init__(self, pending=()):
            self.pending, self.log, self.mm_wake = list(pending), [], None

        def mm_ready(self, mm):
            self.log.append(("ready", mm))
            return not any(mm is p for p in self.pending)

        def mm_prepare(self, mm):
            self.log.append(("prepare", mm))

        def mm_release(self, mm):
            self.log.append(("release", mm))

    @staticmethod
    def job(mm=None):
        import types
        ids = PromptIds([1, 2, 3])
        ids.mm = mm
        return types.SimpleNamespace(ids=ids)

    def setUp(self):
        import pics_sched
        self.S = pics_sched

    def test_candidates(self):
        S = self.S
        p1, p2 = [("a",)], [("b",)]
        e = self.Eng(pending=[p1])
        q = [self.job(p1), self.job(), self.job(p2), self.job([])]
        self.assertEqual(S.candidates(q, e), [1, 2, 3])        # the request whose pictures are still encoded is none
        self.assertEqual([x for x in e.log if x[0] == "ready"], [("ready", p1), ("ready", p2)])   # text requests are not asked about
        e.pending = []
        self.assertEqual(S.candidates(q, e), [0, 1, 2, 3])
        self.assertEqual(S.candidates([], e), [])
        self.assertEqual(S.candidates(q, object()), [0, 1, 2, 3])   # an engine without the worker: every request, as before
        self.assertTrue(S.pics_ready(e, q[1].ids) and S.pics_ready(object(), q[0].ids))
        e.pending = [p1]
        self.assertFalse(S.pics_ready(e, q[0].ids))

    def test_held(self):
        S = self.S
        p1 = [("a",)]
        e = self.Eng()
        with S.held(e, self.job(p1).ids):
            self.assertEqual(e.log, [("prepare", p1)])          # handed over before the body (the request is queued in it)
        self.assertEqual(e.log, [("prepare", p1), ("release", p1)])
        e = self.Eng()
        with self.assertRaises(KeyError):                       # however the request ends: taken back
            with S.held(e, self.job(p1).ids):
                raise KeyError("the request failed")
        self.assertEqual(e.log, [("prepare", p1), ("release", p1)])
        e = self.Eng()
        e.mm_prepare = lambda mm: (e.log.append(("prepare", mm)), {}["the hand-over failed half way"])
        with self.assertRaises(KeyError):                       # a hand-over that fails is taken back too, and the body does not run
            with S.held(e, self.job(p1).ids):
                e.log.append("body")
        self.assertEqual(e.log, [("prepare", p1), ("release", p1)])
        e = self.Eng()
        with S.held(e, self.job().ids):                         # a text request: the worker is not involved
            pass
        with S.held(object(), self.job(p1).ids):                # an engine without the worker
            pass
        self.assertEqual(e.log, [])

    def test_wake(self):
        import threading
        S = self.S
        cv, woke, e = threading.Condition(), [], self.Eng()
        self.assertIsNone(S.wire_wake(object(), cv))            # an engine without the worker: nothing to wire

        def waiter():
            with cv:
                woke.append(cv.wait(10))

        t = threading.Thread(target=waiter)
        t.start()
        self.assertTrue(until(lambda: bool(cv._waiters)))       # (the scheduler is waiting on its condition)
        wake = S.wire_wake(e, cv)
        self.assertIs(e.mm_wake, wake)                          # the engine's worker calls this after each encode
        e.mm_wake()
        t.join(5)
        self.assertEqual(woke, [True])                          # notified, not timed out

    def test_app_uses_them(self):
        # app.py cannot be imported here; its source can be read. The three places the encode ahead depends on:
        import ast
        src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "server", "app.py")
        with open(src) as f:
            tree = ast.parse(f.read())

        def method(cls, name):
            c = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls)
            return next(n for n in c.body if isinstance(n, ast.FunctionDef) and n.name == name)

        def called(node):
            return {ast.unparse(n.func) for n in ast.walk(node) if isinstance(n, ast.Call)}

        # 1. the admission order is made of the candidates only (a not-ready request is in no later rule)
        pick = method("Admission", "pick_next")
        order = next(n for n in ast.walk(pick) if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "order")
        self.assertIn("pics_sched.candidates", called(order))
        self.assertEqual(sum(1 for n in ast.walk(pick) if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "order"), 1)
        # 2. a request is queued and waited for inside held(): its pictures are released however it ends
        run = method("Generator", "run")
        held = [n for n in ast.walk(run) if isinstance(n, ast.With) and
                any(ast.unparse(i.context_expr).startswith("pics_sched.held(self.engine, ids)") for i in n.items)]
        self.assertEqual(len(held), 1)
        inside = called(held[0])
        self.assertIn("self.queue.append", inside)
        self.assertIn("job.done.wait", inside)
        outside = [ast.unparse(n.func) for n in ast.walk(run) if isinstance(n, ast.Call)]
        self.assertEqual(outside.count("self.queue.append"), 1)
        self.assertEqual(outside.count("job.done.wait"), 1)
        # 3. the worker's wake reaches the scheduler's condition
        init = method("Generator", "__init__")
        wire = [n for n in ast.walk(init) if isinstance(n, ast.Call) and ast.unparse(n.func) == "pics_sched.wire_wake"]
        self.assertEqual([ast.unparse(a) for a in wire[0].args] if wire else None, ["self.engine", "self.cv"])
        # 4. /api/stats reads the worker's numbers when it is asked, not from the scheduler's last pass
        live = [n for n in ast.walk(init) if isinstance(n, ast.Call) and ast.unparse(n.func) == "pics_sched.wire_live_stats"]
        self.assertEqual([ast.unparse(a) for a in live[0].args] if live else None, ["self.engine", "self.metrics"])


def import_adapter():
    """server/dsv4_engine.py. It imports numpy for its sampler; where numpy is not installed (a minimal image) a
    stand-in with the one call its constructor makes is enough for the prefill paths tested here."""
    try:
        import numpy  # noqa: F401
    except ImportError:
        import types
        np = types.ModuleType("numpy")
        np.random = types.SimpleNamespace(default_rng=lambda *a: None)
        sys.modules["numpy"] = np
    import dsv4_engine
    return dsv4_engine


class FakeC:
    ahead = False   # the next instance's library has dsv4_encode_image

    """dsv4_engine.CLib's interface as far as a prompt's way into the engine goes; log = every call that takes a
    request's ids, with the C API's picture list at that moment (FakeLib.want: start, width, height, fp, has pixels)"""

    def __init__(self, lib, args):
        FakeC.inst = self
        self.args, self.L, self.h, self.max_ctx = args, (FakeEncLib() if FakeC.ahead else FakeLib()), 1, 4096
        self.has_sched = self.has_vision = self.has_pfx = True
        self.has_ahead = FakeC.ahead
        self.vstats = None
        self.has_logits = self.has_abort = self.has_follow = self.has_kvhost = False
        self.on_lost = self.abort = None
        self.log, self.resume_ok = [], True

    def vision_info(self):
        return [14, 3, 1024, 544 * 544, 129264, 5120, 0, 0]

    def vision_stats(self):
        return self.vstats

    def _log(self, what, ids):
        self.log.append((what, len(ids), list(self.L.want)))

    def reusable(self, ids):
        self._log("reusable", ids)
        return 0

    def start(self, ids, cache=True):
        self._log("start", ids)
        return 7, 0

    def prefill_part(self, ids, follow=0):
        self._log("part", ids)
        return 0

    def resume(self, ids):
        self._log("resume", ids)
        return self.resume_ok

    def set_sampling(self, *a):
        pass

    def prefix_hint(self, n):
        pass

    def set_live(self, jid):
        pass

    def end_live(self, jid):
        pass

    def archive_info(self):
        return 0, 0.0, "", [0, 0, 0, 0]


class PromptIds(list):
    mm = None


class Adapter(unittest.TestCase):
    """server/dsv4_engine.py: a request's pictures stay with its slot and are the C API's list at every engine call
    that takes its ids, whatever another request did to the list in between (requests are time-sliced)."""

    def setUp(self):
        import types
        self.D = import_adapter()
        self.keep = self.D.CLib
        self.D.CLib = FakeC
        self.args = types.SimpleNamespace(
            model="/models/x", max_ctx=4096, no_dspark=True, ctx_static=0, tier_reset=0, archive_gib=32.0, kv_pool_mib=0,
            cache_dir=None, route_margin=None, drop_w=None, engine_args="", engine_lib="/nonexistent.so", serial=False,
            prefill_chunk=1024, slice_passes=16, max_active=8, vision=1, vision_dir="/models/vision", vision_resident=1)
        self.e = self.D.Dsv4Engine(self.args)
        self.c = FakeC.inst
        self.a = pic(42, 28, 1)                                # a 4-token span
        self.ids_a = [5] + [TOK] * 4 + [6, 7]
        self.mm_a = [(1, 42, 28, self.a.rgb, self.a.fp)]
        self.want_a = [(1, 42, 28, self.a.fp, True)]

    def tearDown(self):
        self.D.CLib = self.keep

    def test_engine_args_and_caps(self):
        self.assertIn("--vision 1 --vision-dir /models/vision", self.c.args)
        self.assertNotIn("--vision-resident", self.c.args)
        self.args.vision_resident = 0
        self.assertIn("--vision 1 --vision-dir /models/vision --vision-resident 0", self.D.engine_args(self.args))
        self.args.vision = 0
        self.assertNotIn("--vision", self.D.engine_args(self.args))   # off: nothing of it reaches the engine
        self.assertTrue(self.e.has("vision") and self.e.has("mm_slices"))
        self.assertEqual(self.e.vision_geometry(), G)

    def test_pictures_follow_their_request(self):
        e, c = self.e, self.c
        slot_a = e.start_begin(self.ids_a, mm=self.mm_a)
        self.assertEqual(c.L.want, self.want_a)                # taken at the start, with the pixels
        slot_b = e.start_begin([1, 2, 3])                      # a text request is admitted beside it
        # the scheduler probes a queued text request: the C list is now empty ...
        self.assertEqual(e.probe_cached(PromptIds([9, 9, 9])), 0)
        self.assertEqual(c.log[-1], ("reusable", 3, []))
        # ... and request A's prefill call still carries A's pictures
        e.prefill_more(0, slot_a)
        self.assertEqual([x for x in c.log if x[0] in ("start", "part")][-1][2], self.want_a)
        # request B's call carries none (A's must not leak into a text prompt)
        e.prefill_more(0, slot_b)
        self.assertEqual([x for x in c.log if x[0] in ("start", "part")][-1], ("start", 3, []))
        # a resume of A (its turn to decode again) sets A's pictures before the engine looks for its conversation
        e.held = slot_b
        e._activate(slot_a)
        self.assertEqual(c.log[-1][0], "resume")
        self.assertEqual(c.log[-1][2], self.want_a)

    def test_probe_sends_no_pixels(self):
        e, c = self.e, self.c
        q = PromptIds(self.ids_a)
        q.mm = self.mm_a
        for _ in range(5):                                      # the scheduler's estimate, twice a second
            e.probe_cached(q)
        self.assertEqual(c.L.adds(), [("add", 1, 42, 28, self.a.fp, None)])   # once, by fingerprint, without pixels
        self.assertEqual(c.log[-1], ("reusable", 7, [(1, 42, 28, self.a.fp, False)]))
        e.start_begin(self.ids_a, mm=self.mm_a)                 # the start sends the pixels
        self.assertEqual(c.L.adds()[-1], ("add", 1, 42, 28, self.a.fp, 42 * 28 * 3))
        e.probe_cached(q)                                       # a later probe of the same pictures: nothing to send
        self.assertEqual(len(c.L.adds()), 2)

    def ahead_engine(self):
        """an engine whose library has dsv4_encode_image (FakeC.has_ahead) and its fake"""
        FakeC.ahead = True
        try:
            e = self.D.Dsv4Engine(self.args)
        finally:
            FakeC.ahead = False
        self.addCleanup(e.mm_close)
        return e, FakeC.inst

    def test_pictures_are_encoded_ahead_and_the_request_waits_for_them(self):
        import threading
        e, c = self.ahead_engine()
        e.mm_prepare(None)
        self.assertTrue(e.mm_ready(None) and e.mm_ready([]))    # text requests never wait ...
        e.mm_release(None)
        self.assertFalse(e._ahead.alive())                      # ... and a server that sees no picture starts no worker thread
        woke = []
        e.mm_wake = lambda: woke.append(1)
        c.L.gate = threading.Event()
        e.mm_prepare(self.mm_a)                                 # the request was queued (app.py Generator.run)
        self.assertTrue(c.L.entered.wait(5))
        self.assertFalse(e.mm_ready(self.mm_a))                 # the scheduler leaves it in the queue
        self.assertEqual(c.L.adds(), [])                        # nothing reached the scheduler's side of the C API
        c.L.gate.set()
        self.assertTrue(until(lambda: e.mm_ready(self.mm_a)))
        self.assertEqual(woke, [1])
        self.assertEqual(c.L.enc, [(42, 28, self.a.fp, 3528)])
        self.assertEqual(e.start_begin(self.ids_a, mm=self.mm_a), 0)
        self.assertEqual(c.L.want, self.want_a)                 # the start registers the pictures as before (a cache hit in the engine)
        e.mm_release(self.mm_a)
        self.assertTrue(e.mm_ready(None) and e.mm_ready([]))    # text requests never wait
        e.mm_prepare(None)
        e.mm_release(None)

    def test_other_requests_keep_running_while_pictures_are_encoded(self):
        # the scheduler's loop in small: each round starts what is ready and gives the running text request a step.
        # The tower is busy with request A's picture the whole time (the gate): B's steps go on, A is not started,
        # and nobody waits for the tower on this thread
        import threading
        import time
        e, c = self.ahead_engine()
        c.L.gate = threading.Event()
        slot_b = e.start_begin([1, 2, 3])
        e.prefill_more(0, slot_b)
        other = PromptIds([9, 9, 9, 9])                         # (a text request the scheduler looks at every round)
        e.mm_prepare(self.mm_a)                                 # request A is queued
        self.assertTrue(c.L.entered.wait(5))
        t0, slot_a = time.time(), None
        for _ in range(150):
            if slot_a is None and e.mm_ready(self.mm_a):
                slot_a = e.start_begin(self.ids_a, mm=self.mm_a)
            e.probe_cached(other)                               # this round's calls into the engine, on this thread
            e._activate(slot_b)
        self.assertIsNone(slot_a)                               # not ready: not started
        self.assertEqual(len([x for x in c.log if x[0] == "reusable" and x[1] == 4]), 150)   # every round ran
        self.assertLess(time.time() - t0, 2.0)                  # ... without waiting (the gate would hold for 10 s)
        self.assertEqual(c.L.adds(), [])
        c.L.gate.set()                                          # the tower is done
        self.assertTrue(until(lambda: e.mm_ready(self.mm_a)))
        slot_a = e.start_begin(self.ids_a, mm=self.mm_a)
        self.assertEqual(c.L.want, self.want_a)
        self.assertEqual(c.L.inline, 0)                         # the start found the rows: no encode on this thread
        self.assertEqual(len(c.L.enc), 1)
        self.assertNotIn(threading.get_ident(), c.L.enc_threads)   # the tower ran on the worker's thread
        e.prefill_more(0, slot_a)
        self.assertEqual(c.L.inline, 0)
        # the fallback is still there and shows: a request started without the encode ahead encodes in its start
        b = pic(42, 28, 9)
        e.start_begin([5] + [TOK] * 4 + [6], mm=[(1, 42, 28, b.rgb, b.fp)])
        self.assertEqual(c.L.inline, 1)

    def test_a_failed_encode_ahead_fails_the_start_without_the_tower(self):
        from engine import StartRefused
        e, c = self.ahead_engine()
        c.L.enc_rc[self.a.fp] = -2                              # a picture the engine refuses
        e.mm_prepare(self.mm_a)
        self.assertTrue(until(lambda: e.mm_ready(self.mm_a)))   # ready: so that it starts and gets its answer
        with self.assertRaises(StartRefused) as cm:
            e.start_begin(self.ids_a, mm=self.mm_a)
        self.assertEqual(cm.exception.code, StartRefused.BAD_INPUT)
        self.assertEqual(c.L.adds(), [])                        # the scheduler thread did not run the tower for it
        self.assertEqual(e.seqs, {})
        e.mm_release(self.mm_a)
        c.L.enc_rc[self.a.fp] = -3                              # the tower failed: an engine error, as without the worker
        e.mm_prepare(self.mm_a)
        self.assertTrue(until(lambda: e.mm_ready(self.mm_a)))
        with self.assertRaises(RuntimeError) as cm:
            e.start_begin(self.ids_a, mm=self.mm_a)
        self.assertNotIsInstance(cm.exception, StartRefused)
        self.assertEqual(c.L.adds(), [])
        e.mm_release(self.mm_a)
        del c.L.enc_rc[self.a.fp]                               # the same picture later: tried again, fine
        e.mm_prepare(self.mm_a)
        self.assertTrue(until(lambda: e.mm_ready(self.mm_a)))
        self.assertEqual(e.start_begin(self.ids_a, mm=self.mm_a), 0)

    def test_a_library_without_the_encode_ahead_works_as_before(self):
        e, c = self.e, self.c                                   # (FakeC without has_ahead: an older library)
        e.mm_prepare(self.mm_a)
        self.assertTrue(e.mm_ready(self.mm_a))                  # nothing to wait for: the start encodes, as before
        e.mm_release(self.mm_a)
        e.mm_close()
        self.assertEqual(e.start_begin(self.ids_a, mm=self.mm_a), 0)
        self.assertEqual(c.L.want, self.want_a)

    def test_stats_show_the_fallback(self):
        e, c = self.ahead_engine()
        c.vstats = [3.0, 5.0, 26.4, 1050.0, 2.0, 1.0, 351.0, 4.0, 41.9]   # dsv4_vision_counters
        e.mm_prepare(self.mm_a)
        self.assertTrue(until(lambda: e.mm_ready(self.mm_a)))
        v = e.vision_stats_dict()
        self.assertEqual((v["encoded"], v["cache_hits"], v["encode_ms"]), (3, 5, 1050.0))
        self.assertEqual((v["ahead"], v["inline"], v["inline_ms"]), (2, 1, 351.0))   # inline: the scheduler thread ran the tower
        self.assertEqual((v["held"], v["held_mb"]), (4, 41.9))                       # rows held for requests in the queue or in service
        self.assertEqual((v["ahead_queue"], v["ahead_not_held"]), (0, 0))
        e.mm_release(self.mm_a)
        self.assertEqual(c.L.rel, [self.a.fp])                  # the request is over: the engine's hold ends
        self.c.vstats = [3.0, 5.0, 26.4, 1050.0]                # an older library: the four it has
        v = self.e.vision_stats_dict()
        self.assertEqual((v["encoded"], v["cache_hits"]), (3, 5))
        self.assertNotIn("inline", v)

    def new_metrics(self):
        import tempfile
        from metrics import Metrics
        d = tempfile.mkdtemp(prefix="qe_live_stats_")
        self.addCleanup(lambda: __import__("shutil").rmtree(d, ignore_errors=True))
        return Metrics(os.path.join(d, "stats.json"), "test")

    def test_stats_are_read_live_not_from_the_schedulers_last_pass(self):
        # GPU check, step "cancel": /api/stats showed ahead_queue 4 for 15 s after a cancelled picture request and held 1
        # for minutes after everything had ended. Nothing was left over: the engine block of /api/stats is a snapshot
        # the scheduler takes on its passes, and an idle scheduler makes none, while the worker thread and the request
        # threads (release) go on changing the numbers. Replayed here: the scheduler's last pass falls where it did on
        # the GPU, then only the other threads run
        import threading
        import pics_sched
        e, c = self.ahead_engine()
        m = self.new_metrics()
        b = pic(42, 28, 2)
        mm = [(1, 42, 28, self.a.rgb, self.a.fp), (9, 42, 28, b.rgb, b.fp)]

        def sched_pass():   # app.py: self.metrics.engine_snapshot(e.pool_info()); the vision block is pool_info()["dsv4"]["vision"]
            m.engine_snapshot({"dsv4": {"held": 0, "vision": e.vision_stats_dict()}, "slots": []})

        def seen():         # what GET /api/stats answers
            return m.snapshot()["engine"]["dsv4"]["vision"]

        c.vstats = [0.0] * 9                                # (the engine's own counters: not what this is about)
        pics_sched.wire_live_stats(e, m)
        c.L.gate = threading.Event()                        # the tower is busy with the first picture
        e.mm_prepare(mm)
        self.assertTrue(c.L.entered.wait(5))
        sched_pass()                                        # the pass that sees the cancel and drops the request ...
        self.assertEqual(seen()["ahead_queue"], 2)
        e.mm_release(mm)                                    # ... then the request's thread releases; the scheduler is idle from here
        self.assertEqual((seen()["ahead_queue"], seen()["ahead_cancelled"]), (1, 1))   # one dropped, one still in the tower
        c.L.gate.set()
        self.assertTrue(until(lambda: seen()["ahead_queue"] == 0))   # no later pass, and the queue reads empty
        self.assertEqual(c.L.held, [])
        self.assertEqual(c.L.rel, [self.a.fp])              # the encode that could not be stopped: its rows were given back
        # a request that ends normally: the scheduler's last pass sees its hold, the release comes after it
        c.L.gate = None
        e.mm_prepare(mm)
        self.assertTrue(until(lambda: e.mm_ready(mm)))
        sched_pass()
        self.assertEqual(c.L.held, [self.a.fp, b.fp])
        e.mm_release(mm)
        self.assertEqual(c.L.held, [])
        self.assertEqual(m.engine["dsv4"]["vision"]["ahead_queue"], 0)   # (the stored pass itself is left as it was taken)
        self.assertEqual(m.snapshot()["engine"]["dsv4"]["held"], 0)      # the rest of the engine block is the pass's
        self.assertEqual(m.snapshot()["engine"]["slots"], [])
        # the fake library's counters stand in for the engine's: read at the request, not at the pass
        c.vstats = [3.0, 5.0, 26.4, 1050.0, 2.0, 0.0, 0.0, 1.0, 8.8]
        sched_pass()
        self.assertEqual(seen()["held"], 1)
        c.vstats = [3.0, 5.0, 26.4, 1050.0, 2.0, 0.0, 0.0, 0.0, 0.0]
        self.assertEqual((seen()["held"], seen()["held_mb"]), (0, 0.0))
        self.assertEqual(m.engine["dsv4"]["vision"]["held"], 1)

    def test_live_stats_overlay(self):
        import pics_sched
        m = self.new_metrics()
        self.assertEqual(m.snapshot()["engine"], {})
        m.engine_snapshot({"dsv4": {"vision": {"held": 1}, "held": 7}, "slots": [1]})
        self.assertEqual(m.snapshot()["engine"]["dsv4"]["vision"], {"held": 1})   # no live source: the pass, as before
        live = {("dsv4", "vision"): {"held": 0}}
        m.set_engine_live(lambda: live)
        self.assertEqual(m.snapshot()["engine"], {"dsv4": {"vision": {"held": 0}, "held": 7}, "slots": [1]})
        self.assertEqual(m.engine, {"dsv4": {"vision": {"held": 1}, "held": 7}, "slots": [1]})   # not written into the pass
        live = {}
        self.assertEqual(m.snapshot()["engine"]["dsv4"]["vision"], {"held": 1})   # nothing live now: the pass
        live = {("dsv4", "vision"): None}
        self.assertEqual(m.snapshot()["engine"]["dsv4"]["vision"], {"held": 1})
        m.engine_snapshot({})                                # before the scheduler's first pass: the live values alone
        live = {("dsv4", "vision"): {"held": 2}}
        self.assertEqual(m.snapshot()["engine"], {"dsv4": {"vision": {"held": 2}}})
        m.engine_snapshot({"dsv4": {"vision": {"held": 1}}})

        def boom():
            raise RuntimeError("the engine is gone")

        m.set_engine_live(boom)                              # a failing source never fails /api/stats
        self.assertEqual(m.snapshot()["engine"]["dsv4"]["vision"], {"held": 1})
        # the wiring: an engine with stats_live gets it, others are left alone
        self.assertIsNone(pics_sched.wire_live_stats(object(), m))
        e, c = self.ahead_engine()
        m2 = self.new_metrics()
        self.assertIs(pics_sched.wire_live_stats(e, m2), m2.live)
        self.assertEqual(e.stats_live(), {})                 # (this fake library has no vision counters yet)
        c.vstats = [0.0] * 9
        self.assertEqual(sorted(e.stats_live()), [("dsv4", "vision")])
        self.assertEqual(self.D.Dsv4Engine.stats_live(self.e), {})   # (an engine whose library has no vision stats: nothing live)

    def test_refused_picture_is_bad_input(self):
        from engine import StartRefused
        e, c = self.e, self.c
        c.L.rc = -2
        with self.assertRaises(StartRefused) as cm:
            e.start_begin(self.ids_a, mm=self.mm_a)
        self.assertEqual(cm.exception.code, StartRefused.BAD_INPUT)
        self.assertFalse(cm.exception.retry)                    # final: HTTP 400 (app.bad_input)
        self.assertEqual(e.seqs, {})                            # the refused request holds no slot
        c.L.rc = -3                                             # the tower failed: an engine error, not bad input
        with self.assertRaises(RuntimeError):
            e.start_begin(self.ids_a, mm=self.mm_a)
        self.assertEqual(e.seqs, {})
        c.L.rc = 0
        self.assertEqual(e.start_begin(self.ids_a, mm=self.mm_a), 0)


class Chat(unittest.TestCase):
    MSGS = [{"role": "system", "content": "You are a helpful vision assistant."},
            {"role": "user", "content": [{"type": "text", "text": "first"}, {"type": "image"},
                                         {"type": "text", "text": "second"}, {"type": "image_url"},
                                         {"type": "text", "text": "what are they?"}]}]

    def test_image_blocks(self):
        # the model's template: text and image blocks joined by blank lines, an image as the image token's literal
        p = C.encode(self.MSGS, thinking=False, images=True)
        self.assertEqual(C.IMG, V.PLACEHOLDER)
        self.assertIn(C.USER + "first\n\n" + C.IMG + "\n\nsecond\n\n" + C.IMG + "\n\nwhat are they?" + C.ASST, p)
        self.assertEqual(p.count(C.IMG), 2)
        # inside a tool result too (a tool that returned a picture)
        msgs = [{"role": "user", "content": "look"},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "function": {"name": "shot", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "c1", "content": [{"type": "text", "text": "the screen"}, {"type": "image"}]}]
        p = C.encode(msgs, thinking=False, images=True)
        self.assertIn("<tool_result>the screen\n\n" + C.IMG + "</tool_result>", p)

    def test_every_role(self):
        # the model's template writes an image block wherever a content list has one (its joined_text): system and
        # assistant messages too. The renderer does the same, so the server's image count and the prompt's agree
        msgs = [{"role": "system", "content": [{"type": "text", "text": "House style:"}, {"type": "image"}]},
                {"role": "user", "content": "look"},
                {"role": "assistant", "content": [{"type": "text", "text": "I drew"}, {"type": "image"}]},
                {"role": "user", "content": "again"}]
        p = C.encode(msgs, thinking=False, images=True)
        self.assertEqual(p.count(C.IMG), 2)
        self.assertIn("House style:\n\n" + C.IMG, p)
        self.assertIn("I drew\n\n" + C.IMG + C.EOS, p)
        self.assertEqual(C.encode(msgs, thinking=False).count(C.IMG), 0)

    def test_image_order(self):
        # tool results are written in the order of their calls, not of the messages: the renderer reports which image
        # block (its "_i", set by the server in the request's order) each placeholder stands for
        msgs = [{"role": "user", "content": [{"type": "image", "_i": 0}, {"type": "text", "text": "two shots please"}]},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "function": {"name": "shot", "arguments": "{}"}},
                                                                    {"id": "c2", "function": {"name": "shot", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "c2", "content": [{"type": "text", "text": "second"}, {"type": "image", "_i": 1}]},
                {"role": "tool", "tool_call_id": "c1", "content": [{"type": "text", "text": "first"}, {"type": "image", "_i": 2}]},
                {"role": "user", "content": [{"type": "text", "text": "and this"}, {"type": "image", "_i": 3}]}]
        order = []
        p = C.encode(msgs, thinking=False, images=True, image_order=order)
        self.assertEqual(p.count(C.IMG), 4)
        self.assertLess(p.index("<tool_result>first"), p.index("<tool_result>second"))
        self.assertEqual(order, [0, 2, 1, 3])
        order = []
        C.encode(self.MSGS, thinking=False, images=True, image_order=order)   # blocks without an index: None each
        self.assertEqual(order, [None, None])

    def test_off_is_unchanged(self):
        # without image input the renderer is v2.4.0's: no image literal can come out of it
        p = C.encode(self.MSGS, thinking=False)
        self.assertNotIn(C.IMG, p)
        self.assertIn("first\n\n[Unsupported image]\n\nsecond\n\n[Unsupported image_url]\n\nwhat are they?", p)
        text_only = [{"role": "user", "content": "hello"}]
        self.assertEqual(C.encode(text_only, thinking=False), C.encode(text_only, thinking=False, images=True))


class RouteCheck(unittest.TestCase):
    """tools/dsv4_route_check.py: from an engine check dump (DSV4_VISDUMP: the router's logits and picks, the pictures'
    spans) and the model's two routing biases, was every image row routed with the image bias and every text row with
    the text bias? No reference engine is needed for that."""

    def setUp(self):
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
        import dsv4_route_check as R
        self.R = R
        import random
        rnd = random.Random(7)
        self.ne, self.n, self.p0 = 384, 40, 3
        self.bt = [9.59 + 0.29 * rnd.random() for _ in range(self.ne)]      # the 1214 layer-0 shapes
        self.bv = [20.54 + 0.87 * rnd.random() for _ in range(self.ne)]
        self.logits = [[-4 + 8 * rnd.random() for _ in range(self.ne)] for _ in range(self.n)]
        self.spans = [(10, 3, 4)]                                           # 17 tokens: positions 10 .. 26

    def picks(self, image_bias_on_image_rows=True, text_bias_on_text_rows=True):
        out = []
        for i, lg in enumerate(self.logits):
            img = 10 <= self.p0 + i < 27
            b = (self.bv if image_bias_on_image_rows else self.bt) if img else (self.bt if text_bias_on_text_rows else self.bv)
            out.append(self.R.top_k(self.R.scores(lg, b), 6))
        return out

    def test_scores_and_rows(self):
        R = self.R
        self.assertAlmostEqual(R.scores([0.0], [1.5])[0], 1.5 + (0.6931471805599453 ** 0.5), places=9)
        self.assertAlmostEqual(R.scores([30.0], [0.0])[0], 30.0 ** 0.5, places=9)      # softplus(x) = x above 20
        s = [5.0, 4.0, 3.0, 2.0, 1.0, 0.5, 0.4]
        self.assertEqual(R.top_k(s, 3), [0, 1, 2])
        self.assertTrue(R.row_ok(s, [2, 0, 1], 1e-4) and not R.row_ok(s, [0, 1, 3], 1e-4))
        self.assertTrue(R.row_ok([1.0, 1.0 - 1e-6, 0.0], [1], 1e-4))                   # a tie within the tolerance
        self.assertFalse(R.row_ok(s, [0, 0, 1], 1e-4) or R.row_ok(s, [0, 1, 99], 1e-4))  # repeated / out of range
        self.assertEqual(R.image_rows(self.spans, 3, 40), [10 <= 3 + i < 27 for i in range(40)])
        self.assertEqual(R.image_rows([], 0, 5), [False] * 5)

    def test_check_layer(self):
        R = self.R
        good = R.check_layer(self.p0, self.picks(), self.logits, self.bt, self.bv, self.spans)
        self.assertEqual((good["image_rows"], good["image_ok"], good["text_rows"], good["text_ok"]), (17, 17, 23, 23))
        self.assertEqual(good["image_rows_also_fit_text_bias"], 0)       # the two biases tell the rows apart
        self.assertTrue(good["pass"])
        bad = R.check_layer(self.p0, self.picks(image_bias_on_image_rows=False), self.logits, self.bt, self.bv, self.spans)
        self.assertEqual((bad["image_ok"], bad["text_ok"]), (0, 23))     # image rows routed with the text bias: caught
        self.assertFalse(bad["pass"])
        bad = R.check_layer(self.p0, self.picks(text_bias_on_text_rows=False), self.logits, self.bt, self.bv, self.spans)
        self.assertEqual((bad["image_ok"], bad["text_ok"]), (17, 0))
        self.assertFalse(bad["pass"])
        none = R.check_layer(self.p0, self.picks(), self.logits, self.bt, None, self.spans)   # a model without the image bias
        self.assertEqual(none["image_ok"], 0)
        one = self.picks()                                               # one image row with one wrong expert
        worst = R.top_k(R.scores(self.logits[12], self.bv), self.ne)[-1]
        one[12] = one[12][:5] + [worst]
        bad = R.check_layer(self.p0, one, self.logits, self.bt, self.bv, self.spans)
        self.assertEqual((bad["image_ok"], bad["text_ok"], bad["first_bad_positions"]), (16, 23, [self.p0 + 12]))
        self.assertFalse(bad["pass"])

    def test_files_and_gguf(self):
        import struct
        import tempfile
        R = self.R
        d = tempfile.mkdtemp(prefix="qe_route_check_")
        ids = self.picks()
        for layer in (0, 20):
            with open(os.path.join(d, f"route_L{layer}_p{self.p0}.i32"), "wb") as f:
                f.write(struct.pack("<ii", self.p0, self.n) + struct.pack(f"<{self.n * 6}i", *[e for r in ids for e in r]))
            with open(os.path.join(d, f"route_L{layer}_p{self.p0}.logits.f32"), "wb") as f:
                f.write(struct.pack(f"<{self.n * self.ne}f", *[x for r in self.logits for x in r]))
        with open(os.path.join(d, "spans.txt"), "w") as f:
            f.write("10 3 4\n")
        self.assertEqual(R.read_spans(os.path.join(d, "spans.txt")), [(10, 3, 4)])
        cut = os.path.join(d, "cut.i32")                                 # a truncated file is an error, not fewer rows
        with open(cut, "wb") as f:
            f.write(struct.pack("<ii", 0, 3) + struct.pack("<12i", *range(12)))
        self.assertRaises(ValueError, R.read_route, cut)
        os.remove(cut)
        p0, rows = R.read_route(os.path.join(d, f"route_L0_p{self.p0}.i32"))
        self.assertEqual((p0, rows), (self.p0, ids))
        # a GGUF file with the two biases of layers 0 and 20 (header, tensor infos, aligned data)
        def gstr(s):
            return struct.pack("<Q", len(s)) + s.encode()
        names = [f"blk.{layer}.exp_probs_b{v}.bias" for layer in (0, 20) for v in ("", "_vl")]
        head = b"GGUF" + struct.pack("<IQQ", 3, len(names), 1) + gstr("general.alignment") + struct.pack("<II", 4, 32)
        infos = b"".join(gstr(n) + struct.pack("<IQIQ", 1, self.ne, 0, i * self.ne * 4) for i, n in enumerate(names))
        pad = b"\0" * (-(len(head) + len(infos)) % 32)
        f32 = lambda v: struct.unpack(f"<{len(v)}f", struct.pack(f"<{len(v)}f", *v))   # (as stored: float32)
        data = b"".join(struct.pack(f"<{self.ne}f", *(self.bv if "_vl" in n else self.bt)) for n in names)
        g = os.path.join(d, "m-00001-of-00001.gguf")
        with open(g, "wb") as f:
            f.write(head + infos + pad + data)
        bias = R.read_biases(d, [0, 20])
        self.assertEqual(bias[20], (list(f32(self.bt)), list(f32(self.bv))))
        rep = R.check_dump(d, d, [0, 20, 39])
        self.assertTrue(rep["layers"]["0"]["pass"] and rep["layers"]["20"]["pass"])
        self.assertTrue(rep["layers"]["39"]["missing"])
        self.assertFalse(rep["pass"])                                      # a requested layer without a dump is no pass
        self.assertTrue(R.check_dump(d, d, [0, 20])["pass"])
        import contextlib
        import io
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            self.assertEqual(R.main(["--gguf", d, "--dump", d, "--layers", "0,last"]), 0)      # last = 20 in this file
            self.assertEqual(R.main(["--gguf", d, "--dump", d, "--layers", "0,20,39"]), 1)
            self.assertEqual(R.main(["--gguf", os.path.join(d, "none.gguf"), "--dump", d]), 2)   # unreadable: not a verdict
        self.assertIn("ROUTE CHECK PASS", out.getvalue())
        self.assertIn("layer 39: no dump (FAIL)", out.getvalue())
        # a dump folder of an engine run: a sub-folder per prefill call of a sequence with pictures
        import shutil
        top = tempfile.mkdtemp(prefix="qe_route_check_top_")
        shutil.copy(g, top)
        self.assertFalse(R.check_all(top, top, [0, 20])["pass"])           # nothing dumped: silence is no pass
        for k in (0, 1, 2):
            os.mkdir(os.path.join(top, f"prefill_{k}"))
            shutil.copy(os.path.join(d, "spans.txt"), os.path.join(top, f"prefill_{k}"))
        for name in os.listdir(d):
            if name.startswith("route_"):
                shutil.copy(os.path.join(d, name), os.path.join(top, "prefill_0"))
                if "_L0_" in name:
                    shutil.copy(os.path.join(d, name), os.path.join(top, "prefill_2"))
        rep = R.check_all(top, top, [0, 20])
        self.assertTrue(rep["prefills"]["prefill_0"]["pass"])
        self.assertTrue(rep["prefills"]["prefill_1"]["skipped"])           # a prefill without image rows in a chunk
        self.assertFalse(rep["prefills"]["prefill_2"]["pass"])             # a layer's dump missing beside another's
        self.assertFalse(rep["pass"])
        shutil.rmtree(os.path.join(top, "prefill_2"))
        self.assertTrue(R.check_all(top, top, [0, 20])["pass"])
        self.assertTrue(R.check_all(d, d, [0, 20])["pass"])                # a prefill folder given directly
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            self.assertEqual(R.main(["--gguf", top, "--dump", top, "--layers", "0,20"]), 0)
        shutil.rmtree(d)
        shutil.rmtree(top)


def have_pillow():
    try:
        import PIL  # noqa: F401
        return True
    except ImportError:
        return False


@unittest.skipUnless(have_pillow(), "no Pillow (runs in the Docker test stage)")
class Prepare(unittest.TestCase):
    """The pixels the engine gets: DeepSeek's load_image up to the pixels (RGB, the plan's size, gray 127 padding)."""

    def png(self, w, h, color, mode="RGB"):
        from PIL import Image
        buf = io.BytesIO()
        Image.new(mode, (w, h), color).save(buf, format="PNG")
        return buf.getvalue()

    def test_letterbox(self):
        # 800 x 600 red -> 812 x 602: the picture scaled to 802 x 602 (aspect kept), gray 127 columns at both sides
        w, h, rgb = V.prepare(self.png(800, 600, (255, 0, 0)), G)
        self.assertEqual((w, h, len(rgb)), (812, 602, 812 * 602 * 3))
        at = lambda x, y: self.at(w, rgb, x, y)
        self.assertEqual(at(406, 301), (255, 0, 0))
        self.assertEqual(at(0, 301), (127, 127, 127))
        self.assertEqual(at(811, 0), (127, 127, 127))
        self.assertEqual(at(10, 10), (255, 0, 0))

    def test_small_is_scaled_up(self):
        w, h, rgb = V.prepare(self.png(100, 100, (0, 0, 255)), G)
        self.assertEqual((w, h), (546, 546))
        self.assertEqual(tuple(rgb[:3]), (0, 0, 255))
        self.assertEqual(tuple(rgb[-3:]), (0, 0, 255))

    def at(self, w, rgb, x, y):
        return tuple(rgb[(y * w + x) * 3:(y * w + x) * 3 + 3])

    def test_modes_become_rgb(self):
        w, h, rgb = V.prepare(self.png(602, 602, 200, "L"), G)
        self.assertEqual((w, h, len(rgb)), (602, 602, 602 * 602 * 3))
        self.assertEqual({self.at(w, rgb, x, y) for x, y in ((0, 0), (301, 301), (601, 601))}, {(200, 200, 200)})
        w, h, rgb = V.prepare(self.png(602, 602, (10, 20, 30, 255), "RGBA"), G)   # opaque: its own colour
        self.assertEqual({self.at(w, rgb, x, y) for x, y in ((0, 0), (301, 301), (601, 601))}, {(10, 20, 30)})
        from PIL import Image
        im = Image.new("P", (602, 602), 1)
        im.putpalette([0, 0, 0, 40, 90, 160] + [0, 0, 0] * 254)
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        w, h, rgb = V.prepare(buf.getvalue(), G)
        self.assertEqual(self.at(w, rgb, 301, 301), (40, 90, 160))

    def test_transparent_becomes_white(self):
        # a plain RGB conversion would show the hidden colour under the alpha (black for most screenshots)
        w, h, rgb = V.prepare(self.png(602, 602, (0, 0, 0, 0), "RGBA"), G)
        self.assertEqual({self.at(w, rgb, x, y) for x, y in ((0, 0), (301, 301), (601, 601))}, {(255, 255, 255)})
        w, h, rgb = V.prepare(self.png(602, 602, (255, 0, 0, 128), "RGBA"), G)       # half transparent red over white
        r, g, b = self.at(w, rgb, 301, 301)
        self.assertEqual(r, 255)
        self.assertTrue(120 <= g <= 135 and 120 <= b <= 135, (r, g, b))
        w, h, rgb = V.prepare(self.png(602, 602, (0, 0), "LA"), G)
        self.assertEqual(self.at(w, rgb, 301, 301), (255, 255, 255))
        from PIL import Image
        im = Image.new("P", (602, 602), 0)                                           # palette index 0 marked transparent
        im.putpalette([255, 0, 0] + [0, 0, 0] * 255)
        buf = io.BytesIO()
        im.save(buf, format="PNG", transparency=0)
        w, h, rgb = V.prepare(buf.getvalue(), G)
        self.assertEqual(self.at(w, rgb, 301, 301), (255, 255, 255))

    def test_exif_orientation(self):
        # stored 800 x 600 with EXIF orientation 6 (shown turned a quarter clockwise): the picture a viewer shows is
        # 600 x 800 with the stored left half on top
        from PIL import Image
        im = Image.new("RGB", (800, 600), (0, 0, 255))
        im.paste((255, 0, 0), (0, 0, 400, 600))                                      # stored: left half red, right half blue
        exif = Image.Exif()
        exif[0x0112] = 6
        buf = io.BytesIO()
        im.save(buf, format="PNG", exif=exif)
        w, h, rgb = V.prepare(buf.getvalue(), G)
        self.assertEqual((w, h), (602, 812))                                         # the plan of 600 x 800
        self.assertEqual(self.at(w, rgb, 301, 100), (255, 0, 0))
        self.assertEqual(self.at(w, rgb, 301, 700), (0, 0, 255))
        buf = io.BytesIO()
        im.save(buf, format="PNG")                                                   # no orientation: as stored
        w, h, rgb = V.prepare(buf.getvalue(), G)
        self.assertEqual((w, h), (812, 602))
        self.assertEqual(self.at(w, rgb, 100, 301), (255, 0, 0))

    def test_too_many_pixels_is_400(self):
        # 7000 x 6000 = 42 megapixels in a few kilobytes of PNG: refused from its header, before a pixel is decoded
        data = self.png(7000, 6000, (1, 2, 3))
        self.assertLess(len(data), 1 << 20)
        with self.assertRaises(V.ImageError) as cm:
            V.prepare(data, G)
        self.assertEqual(cm.exception.status, 400)
        self.assertIn("pixels", str(cm.exception))

    def test_no_needless_copies(self):
        # an RGB picture without an orientation tag at its plan's size goes through unchanged, pixel for pixel
        from PIL import Image
        im = Image.new("RGB", (812, 602))
        im.putdata([(x % 256, y % 256, (x + y) % 256) for y in range(602) for x in range(812)])
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        w, h, rgb = V.prepare(buf.getvalue(), G)
        self.assertEqual((w, h), (812, 602))
        self.assertEqual(rgb, im.tobytes())

    def test_bad_images_are_400(self):
        for data in (b"not an image", self.png(64, 64, (1, 2, 3))[:40], b""):
            with self.assertRaises(V.ImageError) as cm:
                V.prepare(data, G)
            self.assertEqual(cm.exception.status, 400)

    def test_through_pictures(self):
        p = V.Pictures(G)
        src = "data:image/png;base64," + b64(self.png(800, 600, (0, 255, 0)))
        ids, mm = p.build([src], [7, TOK, 8])
        self.assertEqual(len(ids), 2 + 15 * 21 + 2)
        self.assertEqual(mm[0][:3], (1, 812, 602))


if __name__ == "__main__":
    unittest.main()
