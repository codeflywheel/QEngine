"""Per-request "ablate" (the switch of directional-ablation servers) on a server whose steering vectors include a shared
single-direction ablation file. stdlib only: the real server/steering.py and the real server/dsv4_engine.Dsv4Engine (its
C library replaced by a recording fake; numpy, which this path does not use, stubbed when it is not installed).
[dsv4-refusal-direction]

  python3 tests/test_ablate_request.py

- resolve_steering: "ablate" true / false / absent against a loaded default vector, a loaded vector that is not the
  default (QE_STEER_DEFAULT=off: true picks the lone vector; several and no default: a 400), no vectors (ignored there: no new HTTP 400); once a vector is
  loaded a non-boolean "ablate" other than null is a 400 (param "ablate"), null counts as absent.
- Dsv4Engine: each request's selection reaches qe_set_steering_ex before every engine call on its conversation: its own
  dsv4_start (also when another request with another selection was admitted in between), each decode pass after a switch
  (dsv4_resume, time-sliced), and the re-prefill of a failed trim (_back_to).
The HTTP routes (GET /v1/steering, the 400s, params["steering_sel"] into the scheduler's start) are in
tests/test_ablate_server.py (needs fastapi: the CPU docker job).
"""
import json
import os
import sys
import types
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "server"))
try:
    import numpy  # noqa: F401
except ImportError:   # (engine.py / dsv4_engine.py import it at the top; of this path only Dsv4Engine.__init__ touches it,
    _np = sys.modules["numpy"] = types.ModuleType("numpy")   # for an rng the grammar path uses)
    _np.random = types.SimpleNamespace(default_rng=lambda *a: None)
import dsv4_engine  # noqa: E402
from steering import DEFAULT, OFF, SteeringError, resolve_steering  # noqa: E402

# what the engine's qe_steer_info reports (src/steer.h steer_info_json) for a shared file, project mode, layers 0..39
VECTOR = {"name": "refusal", "mode": "project", "layers": [0, 39], "scale": 1.375, "file_layers": [0, 39],
          "modes": {"add": {"layers": [0, 39], "scale": 1}, "project": {"layers": [0, 39], "scale": 1.375}},
          "description": "", "intended": "removes refusals", "file": "/models/refusal-direction.bin"}
OTHER = dict(VECTOR, name="french", mode="add", file="/models/french.gguf")
LOADED_DEFAULT_ON = {"default": "refusal", "vectors": [VECTOR], "dropped": []}
LOADED_DEFAULT_OFF = {"default": None, "vectors": [VECTOR], "dropped": []}   # QE_STEER_DEFAULT=off
TWO_NO_DEFAULT = {"default": None, "vectors": [OTHER, VECTOR], "dropped": []}
UNLOADED = {"default": None, "vectors": [], "dropped": []}
LONE = (0, 1.0, -1, -1, -1)   # the lone vector (index 0) with its sidecar defaults


class AblateField(unittest.TestCase):
    def test_absent_uses_the_server_default_vector(self):
        self.assertEqual(resolve_steering(LOADED_DEFAULT_ON, {}), DEFAULT)
        self.assertEqual(resolve_steering(LOADED_DEFAULT_ON, {"model": "x", "messages": []}), DEFAULT)

    def test_true_forces_it_on(self):
        self.assertEqual(resolve_steering(LOADED_DEFAULT_ON, {"ablate": True}), DEFAULT)

    def test_false_opts_out(self):
        self.assertEqual(resolve_steering(LOADED_DEFAULT_ON, {"ablate": False}), OFF)

    def test_steering_field_wins_over_ablate(self):
        self.assertEqual(resolve_steering(LOADED_DEFAULT_ON, {"ablate": False, "steering": True}), DEFAULT)
        self.assertEqual(resolve_steering(LOADED_DEFAULT_ON, {"ablate": True, "steering": False}), OFF)

    def test_non_boolean_ablate_is_refused_once_a_vector_is_loaded(self):
        # a malformed opt-out ("false", 0) must not be served ablated (Maya: "ablate: true or false"); also next to a
        # "steering" field, which otherwise wins
        for info in (LOADED_DEFAULT_ON, LOADED_DEFAULT_OFF, TWO_NO_DEFAULT):
            for bad in ("false", "no", 0, 1, [], {}):
                for body in ({"ablate": bad}, {"ablate": bad, "steering": False}):
                    with self.assertRaises(SteeringError, msg=(info["default"], body)) as cm:
                        resolve_steering(info, body)
                    self.assertIn('"ablate" must be true or false', str(cm.exception))
                    self.assertEqual(cm.exception.param, "ablate")

    def test_null_ablate_counts_as_absent(self):   # as Maya (check_request: `ablate is not None`)
        self.assertEqual(resolve_steering(LOADED_DEFAULT_ON, {"ablate": None}), DEFAULT)
        self.assertEqual(resolve_steering(LOADED_DEFAULT_OFF, {"ablate": None}), DEFAULT)
        self.assertEqual(resolve_steering(LOADED_DEFAULT_ON, {"ablate": None, "steering": False}), OFF)

    def test_other_refusals_name_the_steering_field(self):
        with self.assertRaises(SteeringError) as cm:
            resolve_steering(LOADED_DEFAULT_ON, {"steering": "nope"})
        self.assertEqual(cm.exception.param, "steering")

    def test_loaded_without_default_true_picks_the_lone_vector(self):
        # QE_STEER_DEFAULT=off: the vector is loaded, requests are unsteered unless they opt in with "ablate": true
        self.assertEqual(resolve_steering(LOADED_DEFAULT_OFF, {"ablate": True}), LONE)
        with self.assertRaises(SteeringError):   # "steering": true keeps its meaning (the server default, none here)
            resolve_steering(LOADED_DEFAULT_OFF, {"steering": True})
        self.assertEqual(resolve_steering(LOADED_DEFAULT_OFF, {"ablate": False}), OFF)
        self.assertEqual(resolve_steering(LOADED_DEFAULT_OFF, {}), DEFAULT)   # the engine's default is then off
        self.assertEqual(resolve_steering(LOADED_DEFAULT_OFF, {"steering": "refusal"}), LONE)   # the opt-in by name

    def test_several_vectors_without_default_true_is_refused(self):
        with self.assertRaises(SteeringError) as cm:
            resolve_steering(TWO_NO_DEFAULT, {"ablate": True})
        self.assertEqual(cm.exception.param, "ablate")
        self.assertIn("french", str(cm.exception))
        self.assertIn("refusal", str(cm.exception))
        self.assertEqual(resolve_steering(TWO_NO_DEFAULT, {"ablate": False}), OFF)
        self.assertEqual(resolve_steering(TWO_NO_DEFAULT, {"ablate": True, "steering": "refusal"}), (1, 1.0, -1, -1, -1))

    def test_nothing_loaded_ignores_ablate(self):   # no new HTTP 400 on a server without vectors
        for body in ({"ablate": True}, {"ablate": False}, {}, {"ablate": "no"}, {"ablate": None}):
            self.assertEqual(resolve_steering(UNLOADED, body), DEFAULT, body)


class Fn:
    """a ctypes function of the fake library: records its calls; restype / argtypes are set by the caller"""

    def __init__(self, log, name, ret):
        self.log, self.name, self.ret = log, name, ret

    def __call__(self, *a):
        self.log.append((self.name,) + a[1:])
        return self.ret(*a[1:]) if callable(self.ret) else self.ret


class FakeL:
    def __init__(self, info, log):
        self.qe_steer_info = Fn([], "qe_steer_info", json.dumps(info).encode())
        self.qe_set_steering_ex = Fn(log, "steer", 0)
        self.qe_set_steering = Fn(log, "steer1", 0)
        self.dsv4_set_nocache = Fn(log, "nocache", 0)


class FakeCLib:
    """dsv4_engine.CLib: what Dsv4Engine.__init__, a one-call prefill, a decode pass after a switch (dsv4_resume) and a
    failed trim's re-prefill use (time-sliced engine, 4 seats). log: the C calls in order."""
    info, inst = LOADED_DEFAULT_ON, None

    def __init__(self, lib, args):
        self.log = []
        self.L, self.h = FakeL(FakeCLib.info, self.log), None
        self.max_ctx, self.has_sched, self.has_logits, self.has_abort = 65536, True, False, False
        self.on_lost = self.abort = None
        FakeCLib.inst = self

    def set_sampling(self, *a):
        pass

    def end_live(self, jid):
        pass

    def set_live(self, jid):
        pass

    def prefix_hint(self, hint):
        pass

    def start(self, ids, sample):
        self.log.append(("start", tuple(ids)))
        return 7, 0

    def resume(self, seq):
        self.log.append(("resume", tuple(seq)))
        return True

    def step(self, cap=32):
        self.log.append(("step",))
        return [9]

    def trim(self, keep):   # (the trim cannot move back exactly: the hold is dropped, _back_to re-prefills)
        return False

    def prefill_part(self, ids, rest=0):
        self.log.append(("part", tuple(ids)))
        return 0

    def set_next(self, t):
        return 1

    def archive_info(self):
        return 0, 0.0, "archive", [0, 0, 0, 0]


def make_engine(info, slice_passes=16):
    dsv4_engine.CLib, FakeCLib.info = FakeCLib, info
    a = types.SimpleNamespace(engine_lib="/nonexistent.so", slice_passes=slice_passes, max_active=4, ctx_static=0,
                              max_ctx=65536, archive_gib=8, serial=False, tier_reset=False, prefill_chunk=1024,
                              model="/models/x", no_dspark=True, kv_pool_mib=0, cache_dir="", route_margin=None,
                              drop_w=None, engine_args="--profile none")
    return dsv4_engine.Dsv4Engine(a), FakeCLib.inst


def under(c, kinds):
    """[(the selection the C API holds, call)] for every C call of these kinds, in order"""
    sel, out = None, []
    for e in c.log:
        if e[0] == "steer":
            sel = e[1:]
        elif e[0] in kinds:
            out.append((sel,) + e)
    return out


class Dsv4Wiring(unittest.TestCase):
    """app.py's Job.begin_start: engine.set_steering(*params["steering_sel"]) right before engine.start_begin"""

    def admit(self, eng, info, body, ids):
        eng.set_steering(*resolve_steering(info, body))
        return eng.start_begin(ids)

    def test_steer_info_comes_from_the_library(self):
        eng, _ = make_engine(LOADED_DEFAULT_ON)
        info = eng.steer_info()
        self.assertEqual((info["default"], [v["name"] for v in info["vectors"]]), ("refusal", ["refusal"]))

    def test_each_request_starts_with_its_own_selection(self):
        eng, c = make_engine(LOADED_DEFAULT_ON)
        a = self.admit(eng, LOADED_DEFAULT_ON, {}, [1, 2, 3])                 # ablated (the default)
        b = self.admit(eng, LOADED_DEFAULT_ON, {"ablate": False}, [4, 5, 6])  # admitted next: the C API now holds OFF
        self.assertEqual(eng.prefill_more(0, a), True)
        self.assertEqual(eng.prefill_more(0, b), True)
        self.assertEqual(under(c, ("start",)), [(DEFAULT, "start", (1, 2, 3)), (OFF, "start", (4, 5, 6))])

    def test_off_mode_opt_in_by_name_reaches_the_engine(self):
        eng, c = make_engine(LOADED_DEFAULT_OFF)
        a = self.admit(eng, LOADED_DEFAULT_OFF, {"steering": "refusal"}, [1, 2])
        b = self.admit(eng, LOADED_DEFAULT_OFF, {}, [3, 4])
        self.assertTrue(eng.prefill_more(0, b))
        self.assertTrue(eng.prefill_more(0, a))
        self.assertEqual(under(c, ("start",)), [(DEFAULT, "start", (3, 4)), (LONE, "start", (1, 2))])

    def test_off_mode_ablate_true_reaches_the_engine_as_the_lone_vector(self):
        eng, c = make_engine(LOADED_DEFAULT_OFF)
        a = self.admit(eng, LOADED_DEFAULT_OFF, {"ablate": True}, [1, 2])
        b = self.admit(eng, LOADED_DEFAULT_OFF, {}, [3, 4])
        self.assertTrue(eng.prefill_more(0, b))
        self.assertTrue(eng.prefill_more(0, a))
        self.assertEqual(under(c, ("start",)), [(DEFAULT, "start", (3, 4)), (LONE, "start", (1, 2))])

    def test_alternating_decode_passes_switch_the_selection(self):
        # time slicing, one pass per turn: every pass after a switch (dsv4_resume, _activate) runs under its own slot's
        # selection, never under the one the other slot left in the C API
        eng, c = make_engine(LOADED_DEFAULT_ON, slice_passes=1)
        a = self.admit(eng, LOADED_DEFAULT_ON, {}, [1, 2, 3])
        b = self.admit(eng, LOADED_DEFAULT_ON, {"ablate": False}, [4, 5, 6])
        eng.prefill_more(0, a)
        eng.prefill_more(0, b)
        del c.log[:]
        turns = []
        for _ in range(4):
            out = eng.step_batch([a, b])
            turns.append(a if out[0] else b)
        self.assertEqual(turns, [a, b, a, b])
        want = {a: DEFAULT, b: OFF}
        steps = under(c, ("step",))
        self.assertEqual([s[0] for s in steps], [want[t] for t in turns])
        self.assertEqual([r[0] for r in under(c, ("resume",))], [want[t] for t in turns])

    def test_failed_trim_reprefills_under_the_slots_selection(self):
        # _back_to (a banned token redone through the mask; driven directly: the public path's masked step needs numpy):
        # when the trim cannot move back, the slot's conversation is prefilled again, under its own selection
        eng, c = make_engine(LOADED_DEFAULT_ON)
        a = self.admit(eng, LOADED_DEFAULT_ON, {}, [1, 2, 3])
        eng.prefill_more(0, a)
        self.admit(eng, LOADED_DEFAULT_ON, {"ablate": False}, [4, 5, 6])   # the C API now holds OFF
        eng._back_to(eng.seqs[a], 3)
        self.assertEqual(under(c, ("part",))[-1], (DEFAULT, "part", (1, 2)))


if __name__ == "__main__":
    unittest.main()
