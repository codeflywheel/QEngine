"""Banded prefill on the time-sliced DSV4 engine (--prefill-band-ms, --prefill-band-passes). stdlib only: the real
server/dsv4_engine.Dsv4Engine with its C library replaced by a recording fake (numpy stubbed when it is not installed).
[dsv4-pf-band]

  python3 tests/test_dsv4_bands.py

A new prompt's prefill pass froze every decoding stream for its whole length (2.3 s for 3.5K tokens beside a long
stream). With --prefill-band-ms N the engine may stop the pass at a layer boundary (dsv4_prefill_budget, then -7 =
more) and continue it later (dsv4_prefill_more); between two bands every request that can decode gets
--prefill-band-passes passes. What the server must do with that:
- flag off (the default): no budget is ever set, the calls are the ones before the flag;
- a budget only while another request can decode (alone, beside a prompt still prefilling, beside a request at its
  token limit: none), and on every call of the banded prompt while that holds (the rest without cuts otherwise);
- between two bands the decoders decode, band-passes each, in turn; after the last band the rotation is as before;
- one band at a time: the banded prompt goes on before a newer one (prefill_pick); a second prompt that runs while a
  band is parked anyway gets no budget;
- a prompt fed in chunks: a chunk counts as fed only when its last band is done;
- a request cancelled (released) between two bands drops its band; a lost band (-8) starts the prompt again.
"""
import os
import sys
import types
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "server"))
try:
    import numpy  # noqa: F401
except ImportError:   # (dsv4_engine.py imports it at the top; of this path only Dsv4Engine.__init__ touches it)
    _np = sys.modules["numpy"] = types.ModuleType("numpy")
    _np.random = types.SimpleNamespace(default_rng=lambda *a: None)
import dsv4_engine  # noqa: E402

SLICE = 3   # --slice-passes
BANDP = 2   # --prefill-band-passes
MORE, LOST = -7, -8


class FakeL:
    def dsv4_set_nocache(self, h):
        return 0

    def dsv4_pos(self, h):   # (the cancel's log line: rows the engine holds)
        return 0


class FakeCLib:
    """dsv4_engine.CLib with banded prefill. A prompt call made with a budget stops `cuts` times (returns more); each
    dsv4_prefill_more with a budget stops again while cuts remain, without one it runs the rest. log: (call, the first
    token of the conversation it ran on[, the budget])"""
    inst = None

    def __init__(self, lib, args):
        self.log = []
        self.L, self.h = FakeL(), None
        self.max_ctx, self.has_sched, self.has_logits, self.has_abort = 65536, True, False, False
        self.has_band = True
        self.on_lost = self.abort = None
        self.held = None
        self.cuts = 2
        self.budget = 0
        self.band = None        # [first token, kind, cuts left] of the call in flight
        self.more = False
        self.lose_next = False  # the next dsv4_prefill_more answers -8
        FakeCLib.inst = self

    def set_sampling(self, *a):
        pass

    def end_live(self, jid):
        pass

    def set_live(self, jid):
        pass

    def prefix_hint(self, hint):
        pass

    def reusable(self, ids):
        return 0

    def band_budget(self, ms):
        self.budget = ms

    def _call(self, kind, first, done):
        b, self.budget = self.budget, 0
        self.held = first
        self.log.append((kind, first, b))
        self.more = False
        if b > 0 and self.band is None and self.cuts > 0:
            self.band = [first, kind, self.cuts - 1]
            self.more = True
            return MORE
        return done

    def start(self, ids, sample):
        t = self._call("start", ids[0], 7)
        return t, 0

    def prefill_part(self, ids, rest=0):
        self._call("part", ids[0], 0)
        return 0

    def prefill_more(self):
        b, self.budget = self.budget, 0
        assert self.band is not None, "dsv4_prefill_more without a band in flight"
        first, kind, left = self.band
        self.held = first
        self.log.append(("more", first, b))
        self.more = False
        if self.lose_next:
            self.lose_next = False
            self.band = None
            self.held = None
            return LOST, 0
        if b > 0 and left > 0:
            self.band[2] -= 1
            self.more = True
            return MORE, 0
        self.band = None
        return (7 if kind == "start" else 0), 0

    def prefill_drop(self):
        self.log.append(("drop", self.band[0] if self.band else None, 0))
        self.band = None

    def band_info(self):   # [dsv4-pf-band] the library's counters (dsv4_band_info)
        return [0] * 8

    def band_reserve(self):   # [dsv4-pf-band] the rows buffer at start (dsv4_prefill_band_reserve)
        self.log.append(("reserve", None, 0))

    def resume(self, seq):
        self.held = seq[0]
        self.log.append(("resume", seq[0], 0))
        return True

    def step(self, cap=32):
        self.log.append(("step", self.held, 0))
        return [9]

    def archive_info(self):
        return 0, 0.0, "archive", [0, 0, 0, 0]


def make_engine(band_ms=None, chunk=1024, band_passes=BANDP, turns="slices", share=0.5):
    dsv4_engine.CLib = FakeCLib
    a = types.SimpleNamespace(engine_lib="/nonexistent.so", slice_passes=SLICE, max_active=4, ctx_static=0,
                              max_ctx=65536, archive_gib=8, serial=False, tier_reset=False, prefill_chunk=chunk,
                              model="/models/x", no_dspark=True, kv_pool_mib=0, cache_dir="", route_margin=None,
                              drop_w=None, engine_args="--profile none", prefill_turns=turns, prefill_share=share)
    if band_ms is not None:
        a.prefill_band_ms = band_ms
        a.prefill_band_passes = band_passes
    return dsv4_engine.Dsv4Engine(a), FakeCLib.inst


def admit(eng, first, n=3):
    return eng.start_begin([first] + [1] * (n - 1))


def decoding(eng, first):
    """a request in service that has decoded one pass (its prompt prefilled alone: no band)"""
    s = admit(eng, first)
    while not eng.prefill_more(0, s):
        pass
    eng.start_finish(s)
    eng.step_batch([s])
    return s


def sched_prefill(eng, slot, slots, budget=0, record=None):
    """app.py's loop for one prompt beside decoders (--prefill-turns slices), as it runs: the loop iteration that makes
    a prefill call also runs one decode pass after it (the step block follows the prefill block in the same iteration),
    and app.py sets dec_left = more loop iterations that only decode: eng.band_turns(decoders) after a band cut, else
    slice-passes x decoders (its rule before the flag). record: the decode passes after each cut"""
    while True:
        done = eng.prefill_more(budget, slot)
        if done:
            eng.start_finish(slot)
            return
        ndec = sum(1 for x in slots if x != slot and x in eng.seqs and eng.seqs[x].first is not None)
        bt = eng.band_turns(ndec)
        dec_left = bt if bt is not None else max(1, SLICE) * ndec
        n = 0
        for _ in range(1 + dec_left if ndec else 0):   # (the pass of the prefill's own iteration, then dec_left more)
            if any(eng.step_batch(slots)):
                n += 1
        if record is not None and bt is not None:
            record.append(n)


def calls(c, kinds=("start", "part", "more", "drop", "resume")):
    return [e for e in c.log if e[0] in kinds]


class Bands(unittest.TestCase):
    def test_off_by_default_no_budget_and_the_calls_as_before(self):
        for flag in (None, 0):
            eng, c = make_engine(flag)
            a = decoding(eng, 100)
            b = admit(eng, 200)
            del c.log[:]
            sched_prefill(eng, b, [a, b])
            self.assertEqual(calls(c), [("start", 200, 0)], flag)
            self.assertIsNone(eng.band_turns(1), flag)

    def test_beside_a_decoder_the_prompt_goes_in_bands_and_the_decoder_decodes_between(self):
        eng, c = make_engine(500)
        a = decoding(eng, 100)
        b = admit(eng, 200)
        del c.log[:]
        sched_prefill(eng, b, [a, b])
        got = [(e[0], e[1]) for e in c.log]
        # start (cut) | 2 passes of the decoder | more (cut) | 2 passes | more (the last band)
        self.assertEqual(got, [("start", 200), ("resume", 100)] + [("step", 100)] * BANDP + [("more", 200)] +
                         [("resume", 100)] + [("step", 100)] * BANDP + [("more", 200)])
        # every call of the banded prompt carried the budget while the decoder could decode
        self.assertEqual([e[2] for e in calls(c, ("start", "more"))], [500, 500, 500])
        self.assertIsNone(eng.band_turns(1))
        self.assertEqual(eng.seqs[b].first, 7)
        self.assertEqual(eng.counters.get("bands"), 2)

    def test_app_loop_runs_exactly_band_passes_per_decoder_between_bands(self):
        """test_dsv4_shared section 16 (through app.py) saw 3 passes between two bands with --prefill-band-passes 2:
        app.py's prefill iteration runs a decode pass of its own besides its dec_left decode-only iterations, so
        dec_left must be band-passes x decoders - 1 (band_turns)"""
        for passes in (1, 2, 4):
            for ndec in (1, 2):
                eng, c = make_engine(500, band_passes=passes)
                dec = [decoding(eng, 100 + 100 * i) for i in range(ndec)]
                b = admit(eng, 900)
                got = []
                sched_prefill(eng, b, dec + [b], record=got)
                self.assertEqual(got, [passes * ndec] * 2, (passes, ndec))
                self.assertIsNone(eng.band_turns(ndec))   # (no band in flight: app.py's own rule)
                self.assertEqual(eng.seqs[b].first, 7)

    def test_after_the_last_band_the_rotation_is_as_before(self):
        eng, c = make_engine(500)
        a = decoding(eng, 100)
        b = admit(eng, 200)
        sched_prefill(eng, b, [a, b])
        del c.log[:]
        for _ in range(2 * SLICE):
            eng.step_batch([a, b])
        self.assertEqual([e[1] for e in c.log if e[0] == "step"], [200] * SLICE + [100] * SLICE)

    def test_alone_in_service_no_budget(self):
        eng, c = make_engine(500)
        b = admit(eng, 200)
        del c.log[:]
        sched_prefill(eng, b, [b])
        self.assertEqual(calls(c), [("start", 200, 0)])

    def test_no_budget_beside_a_prompt_still_prefilling_or_a_request_at_its_limit(self):
        eng, c = make_engine(500)
        admit(eng, 100)   # (in service, its prompt not done: it cannot decode)
        b = admit(eng, 200)
        del c.log[:]
        sched_prefill(eng, b, [b])
        self.assertEqual(calls(c), [("start", 200, 0)])
        eng, c = make_engine(500)
        a = decoding(eng, 100)
        eng.set_limit(a, 0)
        b = admit(eng, 200)
        del c.log[:]
        sched_prefill(eng, b, [a, b])
        self.assertEqual(calls(c), [("start", 200, 0)])

    def test_the_decoder_ends_between_two_bands_the_rest_runs_without_cuts(self):
        eng, c = make_engine(500)
        a = decoding(eng, 100)
        b = admit(eng, 200)
        del c.log[:]
        self.assertFalse(eng.prefill_more(0, b))   # band 1
        self.assertEqual(eng.band_turns(1), BANDP - 1)
        eng.set_limit(a, 0)                         # (its reply is done)
        self.assertTrue(eng.prefill_more(0, b))     # the rest in one call
        self.assertEqual([(e[0], e[2]) for e in calls(c, ("start", "more"))], [("start", 500), ("more", 0)])

    def test_two_decoders_take_turns_of_band_passes_between_bands(self):
        eng, c = make_engine(500)
        a = decoding(eng, 100)
        d = decoding(eng, 300)
        b = admit(eng, 200)
        del c.log[:]
        self.assertFalse(eng.prefill_more(0, b))
        steps = []
        for _ in range(BANDP * 2):
            steps += [x for x in eng.step_batch([a, d, b]) if x]
        got = [e[1] for e in c.log if e[0] == "step"]
        self.assertEqual(sorted(set(got)), [100, 300])
        self.assertEqual(got[:BANDP], [got[0]] * BANDP)            # whole band slices
        self.assertEqual(got[BANDP:], [got[BANDP]] * BANDP)
        self.assertNotEqual(got[0], got[BANDP])
        self.assertNotIn(200, got)                                  # (the banded prompt has no token yet)

    def test_one_band_at_a_time_a_second_prompt_has_no_budget(self):
        eng, c = make_engine(500)
        a = decoding(eng, 100)
        b = admit(eng, 200)
        self.assertFalse(eng.prefill_more(0, b))   # b's band in flight
        e2 = admit(eng, 400)
        del c.log[:]
        self.assertTrue(eng.prefill_more(0, e2))
        self.assertEqual(calls(c), [("start", 400, 0)])
        sched_prefill(eng, b, [a, b, e2])          # b goes on with its band
        self.assertEqual(eng.seqs[b].first, 7)
        self.assertEqual(calls(c)[1][0], "more")

    def test_a_chunk_counts_as_fed_when_its_last_band_is_done(self):
        eng, c = make_engine(500, chunk=4)
        a = decoding(eng, 100)
        b = admit(eng, 200, n=10)
        del c.log[:]
        self.assertFalse(eng.prefill_more(4, b))
        self.assertEqual(eng.prefill_pos(b), 0)    # (band 1 of chunk 1)
        self.assertFalse(eng.prefill_more(4, b))
        self.assertEqual(eng.prefill_pos(b), 0)
        self.assertFalse(eng.prefill_more(4, b))   # chunk 1's last band
        self.assertEqual(eng.prefill_pos(b), 4)
        c.cuts = 0   # (the later chunks in one band each)
        sched_prefill(eng, b, [a, b], budget=4)
        self.assertEqual([e[0] for e in calls(c, ("start", "part", "more"))], ["part", "more", "more", "part", "start"])

    def test_a_release_between_two_bands_drops_the_band(self):
        eng, c = make_engine(500)
        a = decoding(eng, 100)
        b = admit(eng, 200)
        self.assertFalse(eng.prefill_more(0, b))
        eng.release(b)
        self.assertIn(("drop", 200, 0), c.log)
        self.assertIsNone(eng.band_turns(1))
        self.assertIsNone(c.band)
        e2 = admit(eng, 400)           # the next prompt starts as usual (a band of its own)
        del c.log[:]
        sched_prefill(eng, e2, [a, e2])
        self.assertEqual(calls(c, ("start", "more"))[0], ("start", 400, 500))
        self.assertEqual(eng.seqs[e2].first, 7)

    def test_a_cancel_flag_between_bands_stops_the_prompt(self):
        eng, c = make_engine(500)
        a = decoding(eng, 100)
        b = admit(eng, 200)
        self.assertFalse(eng.prefill_more(0, b))

        def cancelled():
            raise dsv4_engine.PrefillCancelled("cancelled while its prompt was prefilled (the client left)")
        c.prefill_more = cancelled
        self.assertFalse(eng.prefill_more(0, b))   # (the scheduler releases it next)
        self.assertIsNone(eng.band_turns(1))
        n = [e[0] for e in c.log].count("drop")   # (the -5 dropped it in the library; a drop after it is a no-op)
        eng.release(b)
        self.assertEqual([e[0] for e in c.log].count("drop"), n)   # (the release does not drop it again)
        self.assertIsNone(c.band)

    def test_a_lost_band_starts_the_prompt_again(self):
        eng, c = make_engine(500)
        a = decoding(eng, 100)
        b = admit(eng, 200)
        self.assertFalse(eng.prefill_more(0, b))
        c.lose_next = True
        self.assertFalse(eng.prefill_more(0, b))
        self.assertIsNone(eng.band_turns(1))
        del c.log[:]
        sched_prefill(eng, b, [a, b])
        self.assertEqual(calls(c, ("start", "part", "more"))[0][0], "start")
        self.assertEqual(eng.seqs[b].first, 7)

    def test_bad_values_are_refused_at_start(self):
        with self.assertRaises(ValueError):
            make_engine(-1)
        with self.assertRaises(ValueError):
            make_engine(500, band_passes=0)

    def test_the_banded_prompt_goes_on_before_a_newer_prompt(self):
        """review band F1: app.py runs the newest prompt in flight first (prefills[-1]); a prompt that arrived while
        another one's pass is stopped at a cut waits for that pass (else it ran unbanded and doubled the first one's
        first-token time)"""
        eng, c = make_engine(500)
        a = decoding(eng, 100)
        b = admit(eng, 200)
        e2 = admit(eng, 400)
        self.assertEqual(eng.prefill_pick([b, e2]), e2)   # (no band: the newest, as before)
        self.assertFalse(eng.prefill_more(0, b))          # b stopped at a cut
        self.assertEqual(eng.prefill_pick([b, e2]), b)
        self.assertEqual(eng.prefill_pick([e2, b]), b)
        sched_prefill(eng, b, [a, b, e2])
        self.assertEqual(eng.prefill_pick([b, e2]), e2)   # (its last band done)
        self.assertEqual(eng.prefill_pick([e2]), e2)

    def test_bands_need_the_slice_turns_and_chunks(self):
        """review band F8: the decoders' slices between two bands come from --prefill-turns slices with chunks on and
        a decode share; otherwise no budget is set (the calls as before)"""
        for kw in ({"turns": "time"}, {"chunk": 0}, {"share": 0.0}):
            eng, c = make_engine(500, **kw)
            self.assertEqual(eng.band_ms, 0, kw)
            a = decoding(eng, 100)
            b = admit(eng, 200)
            del c.log[:]
            sched_prefill(eng, b, [a, b])
            self.assertEqual(calls(c), [("start", 200, 0)], kw)

    def test_an_engine_fault_in_a_continuation_drops_the_band(self):
        """review band F10: an exception out of dsv4_prefill_more: the band slot is free and the library's band is
        dropped too (whatever state the library was left in)"""
        eng, c = make_engine(500)
        a = decoding(eng, 100)
        b = admit(eng, 200)
        self.assertFalse(eng.prefill_more(0, b))

        def broken():
            raise RuntimeError("engine fault")
        c.prefill_more = broken
        with self.assertRaises(RuntimeError):
            eng.prefill_more(0, b)
        self.assertIsNone(eng.band_turns(1))
        self.assertIn(("drop", 200, 0), c.log)

    def test_a_lost_band_is_not_banded_again(self):
        """after -8 the prompt starts again without a budget (under memory pressure a banded
        restart could be lost again and again)"""
        eng, c = make_engine(500, chunk=4)
        a = decoding(eng, 100)
        b = admit(eng, 200, n=10)
        self.assertFalse(eng.prefill_more(4, b))
        c.lose_next = True
        self.assertFalse(eng.prefill_more(4, b))
        self.assertEqual(eng.prefill_pos(b), 0)   # (fed = 0: the chunks before went with the band)
        del c.log[:]
        sched_prefill(eng, b, [a, b], budget=4)
        self.assertEqual([e[2] for e in calls(c, ("start", "part", "more"))], [0, 0, 0])
        self.assertEqual(eng.seqs[b].first, 7)

    def test_minus_one_from_a_continuation_is_a_lost_band(self):
        eng, c = make_engine(500)
        a = decoding(eng, 100)
        b = admit(eng, 200)
        self.assertFalse(eng.prefill_more(0, b))

        def minus_one():   # (as CLib: more = the call answered -7)
            c.more = False
            return -1, 0
        c.prefill_more = minus_one
        self.assertFalse(eng.prefill_more(0, b))
        self.assertIsNone(eng.band_turns(1))
        self.assertTrue(eng.seqs[b].band_lost)

    def test_no_budget_for_a_constrained_prompt(self):
        """a constrained (grammar) prompt's first token goes through the mask: never banded, counted (F2)"""
        eng, c = make_engine(500, chunk=4)
        a = decoding(eng, 100)
        b = admit(eng, 200, n=10)
        eng.seqs[b].constrained = True
        del c.log[:]
        self.assertFalse(eng.prefill_more(4, b))   # (a chunk: prefill_part, no budget)
        self.assertEqual(calls(c, ("part",)), [("part", 200, 0)])
        self.assertEqual(eng.counters.get("bands_not_constrained"), 1)

    def test_reset_clears_the_band(self):
        eng, c = make_engine(500)
        a = decoding(eng, 100)
        b = admit(eng, 200)
        self.assertFalse(eng.prefill_more(0, b))
        c.L.dsv4_reset = lambda h: None
        eng.reset()
        self.assertIsNone(eng.band_slot)
        self.assertIsNone(eng.seqs[b].band)

    def test_the_rows_buffer_is_reserved_at_start_with_the_flag(self):
        """Measured: the first band pinned its rows buffer (340 MB in 209 ms) inside the gap; with the flag on the
        server reserves it when the engine starts, without the flag never"""
        for flag, want in ((None, 0), (0, 0), (500, 1)):
            eng, c = make_engine(flag)
            self.assertEqual(sum(1 for e in c.log if e[0] == "reserve"), want, flag)

    def test_a_budget_under_100_ms_is_refused(self):
        with self.assertRaises(ValueError):
            make_engine(50)
        self.assertEqual(make_engine(100)[0].band_ms, 100)

    def test_stats_carry_the_band_counters(self):
        """/api/stats engine.dsv4.bands: the library's counters and the server's"""
        eng, c = make_engine(500)
        c.L.dsv4_pos = lambda h: 0
        c.archive_info = lambda: (0, 0.0, "", [0, 0, 0, 0])
        c.kvpool_info = lambda: (0, 0.0, 0.0, [0] * 5)
        c.kvhost_info = lambda: (0.0, 0.0, [0, 0, 0])
        c.prefix_info = lambda: (0, 0)
        c.stats = lambda: None
        b = eng.pool_info()["dsv4"]["bands"]
        for k in ("yielded", "banded", "lost", "not_banded_held", "cancel_finished", "not_banded_shared_prefix",
                  "not_banded_busy", "released", "not_banded_constrained", "budget_ms", "passes"):
            self.assertIn(k, b)

    def test_app_loop_two_prompts_two_decoders(self):
        """app.py's loop as it runs (prefill_pick, band_turns, one pass in the prefill iteration) with two decoders and
        a second prompt arriving between two bands: the banded prompt finishes first, every gap gives each decoder
        band-passes passes, then the second prompt is prefilled (banded too)"""
        eng, c = make_engine(500)
        a, d = decoding(eng, 100), decoding(eng, 300)
        b = admit(eng, 200)
        prefills = [b]
        gaps, order, e2 = [], [], None
        for it in range(200):
            if not prefills:
                break
            cur = eng.prefill_pick(prefills)
            done = eng.prefill_more(0, cur)
            order.append(cur)
            if done:
                eng.start_finish(cur)
                prefills.remove(cur)
            elif e2 is None:   # (a newer prompt arrives after the first cut)
                e2 = admit(eng, 400)
                prefills.append(e2)
            live = [x for x in (a, d) if eng.seqs[x].first is not None]
            bt = eng.band_turns(len(live))
            n = 0
            for _ in range(1 + (bt if bt is not None else SLICE * len(live))):
                if any(eng.step_batch([a, d] + prefills)):
                    n += 1
            if bt is not None:
                gaps.append(n)
        self.assertEqual(order[:order.index(e2)] if e2 in order else order, [b] * 3)   # (b's three bands first)
        self.assertEqual(eng.seqs[b].first, 7)
        self.assertEqual(eng.seqs[e2].first, 7)
        self.assertTrue(gaps and all(g == BANDP * 2 for g in gaps), gaps)

    def test_a_library_without_bands_ignores_the_flag(self):
        dsv4_engine.CLib = FakeCLib
        orig = FakeCLib.__init__

        def init(self, lib, args):
            orig(self, lib, args)
            self.has_band = False
        FakeCLib.__init__ = init
        try:
            eng, c = make_engine(500)
        finally:
            FakeCLib.__init__ = orig
        a = decoding(eng, 100)
        b = admit(eng, 200)
        del c.log[:]
        sched_prefill(eng, b, [a, b])
        self.assertEqual(calls(c), [("start", 200, 0)])


if __name__ == "__main__":
    unittest.main()
