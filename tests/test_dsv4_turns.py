"""Who decodes first after a prompt's prefill on the time-sliced DSV4 engine (--first-slice). stdlib only: the real
server/dsv4_engine.Dsv4Engine with its C library replaced by a recording fake (numpy stubbed when it is not installed).
[dsv4-first-slice]

  python3 tests/test_dsv4_turns.py

While a prompt is prefilled the requests already decoding get no token. --first-slice new (the default) gives the new
request the first decode slice after its prefill, so the others wait for that slice too; --first-slice waiting gives
every request that waited one slice first (the new request's first token is its prefill's, so it is not later).
- new: the pass after the prefill is the new request's, no switch (as before the flag);
- waiting: one slice for each request that can decode, then the new one, then the rotation as before;
- waiting with nobody to wait for (alone, the other one still prefilling, the other one at its token limit): the new
  request decodes at once, without a switch;
- the same after a prompt fed in chunks (dsv4_prefill_part).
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

SLICE = 3


class FakeL:
    def dsv4_set_nocache(self, h):
        return 0


class FakeCLib:
    """dsv4_engine.CLib: one held conversation, the others parked. log: ("start" | "part" | "resume" | "step", the
    first token of the conversation the call ran on), in order."""
    inst = None

    def __init__(self, lib, args):
        self.log = []
        self.L, self.h = FakeL(), None
        self.max_ctx, self.has_sched, self.has_logits, self.has_abort = 65536, True, False, False
        self.on_lost = self.abort = None
        self.held = None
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

    def start(self, ids, sample):
        self.held = ids[0]
        self.log.append(("start", ids[0]))
        return 7, 0

    def prefill_part(self, ids, rest=0):
        self.held = ids[0]
        self.log.append(("part", ids[0]))
        return 0

    def resume(self, seq):
        self.held = seq[0]
        self.log.append(("resume", seq[0]))
        return True

    def step(self, cap=32):
        self.log.append(("step", self.held))
        return [9]

    def archive_info(self):
        return 0, 0.0, "archive", [0, 0, 0, 0]


def make_engine(first_slice=None, chunk=1024):
    dsv4_engine.CLib = FakeCLib
    a = types.SimpleNamespace(engine_lib="/nonexistent.so", slice_passes=SLICE, max_active=4, ctx_static=0,
                              max_ctx=65536, archive_gib=8, serial=False, tier_reset=False, prefill_chunk=chunk,
                              model="/models/x", no_dspark=True, kv_pool_mib=0, cache_dir="", route_margin=None,
                              drop_w=None, engine_args="--profile none")
    if first_slice is not None:
        a.first_slice = first_slice
    return dsv4_engine.Dsv4Engine(a), FakeCLib.inst


def admit(eng, first, n=3):
    """a request whose prompt starts with the token `first` (the conversation's name in the fake's log)"""
    return eng.start_begin([first] + [1] * (n - 1))


def prefill(eng, slot, budget=0):
    """the scheduler's calls for one prompt: chunks until done, then start_finish"""
    while not eng.prefill_more(budget, slot):
        pass
    eng.start_finish(slot)


def passes(eng, c, slots, n):
    """the conversations of the next n decode passes (the scheduler's step_batch calls)"""
    del c.log[:]
    for _ in range(n):
        eng.step_batch(slots)
    return [e[1] for e in c.log if e[0] == "step"]


class FirstSlice(unittest.TestCase):
    def decoding(self, eng, c, first):
        """a request in service that has decoded one pass"""
        s = admit(eng, first)
        prefill(eng, s)
        eng.step_batch([s])
        return s

    def test_default_is_the_new_request_first(self):
        for flag in (None, "new"):
            eng, c = make_engine(flag)
            a = self.decoding(eng, c, 100)
            b = admit(eng, 200)
            prefill(eng, b)
            self.assertEqual(passes(eng, c, [a, b], 2 * SLICE), [200] * SLICE + [100] * SLICE, flag)
            self.assertEqual([e for e in c.log if e[0] == "resume"], [("resume", 100)], flag)   # (one switch, after its slice)

    def test_waiting_gives_the_decoding_request_its_slice_first(self):
        eng, c = make_engine("waiting")
        a = self.decoding(eng, c, 100)
        b = admit(eng, 200)
        prefill(eng, b)
        self.assertEqual(passes(eng, c, [a, b], 4 * SLICE), [100] * SLICE + [200] * SLICE + [100] * SLICE + [200] * SLICE)

    def test_waiting_every_request_that_waited_goes_before_the_new_one(self):
        eng, c = make_engine("waiting")
        a = self.decoding(eng, c, 100)
        b = admit(eng, 200)   # (admitted before c2 decodes: the new request holds the middle slot)
        c2 = self.decoding(eng, c, 300)
        prefill(eng, b)
        got = passes(eng, c, [a, b, c2], 3 * SLICE)
        self.assertEqual(got[2 * SLICE:], [200] * SLICE)
        self.assertEqual(sorted(set(got[:2 * SLICE])), [100, 300])
        self.assertEqual(got[:SLICE], [got[0]] * SLICE)   # (whole slices, not single passes)

    def test_waiting_after_a_prompt_fed_in_chunks(self):
        eng, c = make_engine("waiting", chunk=4)
        a = self.decoding(eng, c, 100)
        b = admit(eng, 200, n=10)
        del c.log[:]
        prefill(eng, b, budget=4)
        self.assertEqual([e[0] for e in c.log], ["part", "part", "start"])
        self.assertEqual(passes(eng, c, [a, b], 2 * SLICE), [100] * SLICE + [200] * SLICE)

    def test_waiting_alone_in_service_decodes_at_once_without_a_switch(self):
        eng, c = make_engine("waiting")
        b = admit(eng, 200)
        prefill(eng, b)
        self.assertEqual(passes(eng, c, [b], SLICE + 1), [200] * (SLICE + 1))
        self.assertEqual([e for e in c.log if e[0] == "resume"], [])

    def test_waiting_does_not_wait_for_a_prompt_still_being_prefilled(self):
        eng, c = make_engine("waiting")
        a = admit(eng, 100)   # (in service, its prompt not done: it cannot decode)
        b = admit(eng, 200)
        prefill(eng, b)
        self.assertEqual(passes(eng, c, [b], SLICE), [200] * SLICE)
        self.assertEqual([e for e in c.log if e[0] == "resume"], [])
        self.assertEqual(eng.prefill_pos(a), 0)

    def test_waiting_does_not_wait_for_a_request_at_its_token_limit(self):
        eng, c = make_engine("waiting")
        a = self.decoding(eng, c, 100)
        eng.set_limit(a, 0)
        b = admit(eng, 200)
        prefill(eng, b)
        self.assertEqual(passes(eng, c, [a, b], SLICE), [200] * SLICE)

    def test_an_unknown_value_is_refused_at_start(self):
        with self.assertRaises(ValueError):
            make_engine("sometimes")


if __name__ == "__main__":
    unittest.main()
