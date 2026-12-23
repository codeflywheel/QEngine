"""Per-request "ablate" through server/app.py's real routes and its real scheduler start (Job.begin_start), on a stub
Generator (no model, no tokenizer, no engine library; needs fastapi: the CPU docker job). [dsv4-refusal-direction]

  python3 tests/test_ablate_server.py

- GET /v1/steering serves the engine's steer_info() (the vector and the default).
- POST /v1/chat/completions and /v1/messages: "ablate" absent / null / true / false (and "steering") becomes
  params["steering_sel"] (the stub's run() records the params and ends the request with an engine fault; PARAMS); a
  refused selection is HTTP 400 with the request field as "param" before the prompt is rendered (REFUSED).
- Job.begin_start applies params["steering_sel"] to the engine (set_steering) before engine.start_begin.
The selection rules themselves and the DSV4 engine's per-slot selection: tests/test_ablate_request.py (stdlib).
"""
import json
import os
import sys
import tempfile
import threading
import types
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "server"))
_nv = types.ModuleType("pynvml")


def _no_nvml():
    raise RuntimeError("NVML disabled in the test")


_nv.nvmlInit = _no_nvml
sys.modules["pynvml"] = _nv
TMP = tempfile.mkdtemp(prefix="qe_ablate_srv_")
os.environ["QE_DIAG_LOG"] = os.path.join(TMP, "diag.log")
os.environ["QE_WARMUP"] = "0"

import app  # noqa: E402
from engine import SequenceFault  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from steering import DEFAULT, OFF  # noqa: E402

VECTOR = {"name": "refusal", "mode": "project", "layers": [0, 39], "scale": 1.375, "file_layers": [0, 39],
          "modes": {"add": {"layers": [0, 39], "scale": 1}, "project": {"layers": [0, 39], "scale": 1.375}},
          "description": "", "intended": "removes refusals", "file": "/models/refusal-direction.bin"}
LOADED_DEFAULT_ON = {"default": "refusal", "vectors": [VECTOR], "dropped": []}
LOADED_DEFAULT_OFF = {"default": None, "vectors": [VECTOR], "dropped": []}
UNLOADED = {"default": None, "vectors": [], "dropped": []}
TWO_NO_DEFAULT = {"default": None, "vectors": [dict(VECTOR, name="french", mode="add"), VECTOR], "dropped": []}
LONE = (0, 1.0, -1, -1, -1)
# (server, request fields, params["steering_sel"])
PARAMS = (
    (LOADED_DEFAULT_ON, {}, DEFAULT),
    (LOADED_DEFAULT_ON, {"ablate": True}, DEFAULT),
    (LOADED_DEFAULT_ON, {"ablate": False}, OFF),
    (LOADED_DEFAULT_ON, {"ablate": None}, DEFAULT),   # null = absent (as Maya)
    (LOADED_DEFAULT_OFF, {}, DEFAULT),
    (LOADED_DEFAULT_OFF, {"steering": "refusal"}, LONE),
    (LOADED_DEFAULT_OFF, {"ablate": True}, LONE),   # the opt-in of a loaded vector that is not the default
    (UNLOADED, {"ablate": True}, DEFAULT),   # ignored without vectors (no new HTTP 400 there)
    (UNLOADED, {"ablate": False}, DEFAULT),
    (UNLOADED, {"ablate": "false"}, DEFAULT),   # no vectors: other values change nothing either
)
# (server, request fields, the error's "param" on /v1/chat/completions)
REFUSED = (
    (LOADED_DEFAULT_OFF, {"steering": True}, "steering"),   # "steering": true without a default vector
    (TWO_NO_DEFAULT, {"ablate": True}, "ablate"),   # which one? (no default, several loaded)
    (LOADED_DEFAULT_ON, {"ablate": "false"}, "ablate"),   # a malformed opt-out, once a vector is loaded
    (LOADED_DEFAULT_ON, {"ablate": 0}, "ablate"),
    (LOADED_DEFAULT_ON, {"ablate": 0, "steering": False}, "ablate"),   # also next to "steering"
)


class Ended(Exception):
    """raised by the stub engine's start_begin: Job.begin_start got that far"""


class StubEngine:
    max_t = 4096

    def __init__(self, info):
        self.info, self.calls = info, []

    def steer_info(self):
        return json.loads(json.dumps(self.info))

    def has(self, name):
        return False

    def set_steering(self, *sel):
        self.calls.append(("set_steering", sel))

    def start_begin(self, *a):
        self.calls.append(("start_begin",))
        raise Ended()


class StubGen:
    """the Generator attributes the routes read up to gen.run, and Job.begin_start up to engine.start_begin"""

    def __init__(self, info):
        self.engine = StubEngine(info)
        self.args = types.SimpleNamespace(empty_retry=0, mtp_k=0)
        self.param_notes = types.SimpleNamespace(check=lambda body: [])
        self.effort_rules = types.SimpleNamespace(client_effort=lambda kw: kw, off=())
        self.budget_map = 0
        self.grammars = None
        self.tool_tier = None
        self.sampling_defaults = {t: {"temperature": 0.0, "top_p": 1.0, "top_k": 0, "min_p": 0.0} for t in (True, False)}
        self.metrics = types.SimpleNamespace(prefill_start=lambda job: None)
        self.agents = types.SimpleNamespace(is_main_now=lambda info: False)
        self.cv = threading.Condition()   # (Cancel.set on a client disconnect wakes the scheduler)
        self.runs, self.prompts = [], 0

    def prompt(self, *a, **kw):
        self.prompts += 1
        return [1, 2, 3], 0

    def too_long(self, ids):
        return 0

    def system_end(self, ids):
        return 0

    def run(self, ids, params, on_text, cancel, affinity):
        self.runs.append(params)
        raise SequenceFault("stub: the request ends here")


ARGS = types.SimpleNamespace(served_name="stub", think=False, reasoning_effort=None, metrics_port=0)
MSGS = [{"role": "user", "content": "hi"}]


def client(info):
    gen = StubGen(info)
    return gen, TestClient(app.build_app(gen, ARGS), raise_server_exceptions=False)


def chat(c, **extra):
    return c.post("/v1/chat/completions", json=dict(messages=MSGS, max_tokens=8, **extra))


def messages(c, **extra):
    return c.post("/v1/messages", json=dict(messages=MSGS, max_tokens=8, **extra))


class AblateServer(unittest.TestCase):
    def test_get_v1_steering_lists_the_loaded_vector_and_the_default(self):
        for info in (LOADED_DEFAULT_ON, LOADED_DEFAULT_OFF, UNLOADED):
            _, c = client(info)
            r = c.get("/v1/steering")
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.json(), info)

    def test_ablate_reaches_the_job_params(self):
        for post in (chat, messages):
            for info, extra, want in PARAMS:
                gen, c = client(info)
                r = post(c, **extra)
                self.assertEqual(r.status_code, 500, (post.__name__, extra, r.text))   # the stub's engine fault
                self.assertIn("stub: the request ends here", r.text)
                self.assertEqual(len(gen.runs), 1, (post.__name__, extra))
                self.assertEqual(tuple(gen.runs[0]["steering_sel"]), want, (post.__name__, info["default"], extra))

    def test_refused_selection_is_a_400_before_the_prompt(self):
        for info, extra, param in REFUSED:
            for post in (chat, messages):
                gen, c = client(info)
                r = post(c, **extra)
                self.assertEqual(r.status_code, 400, (post.__name__, extra, r.text))
                self.assertTrue(r.json()["error"]["message"])
                if post is chat:
                    self.assertEqual(r.json()["error"]["param"], param, extra)
                self.assertEqual((gen.prompts, gen.runs), (0, []), (post.__name__, extra))

    def test_job_start_applies_the_selection_before_start_begin(self):
        for extra, want in (({}, DEFAULT), ({"ablate": False}, OFF)):
            gen, c = client(LOADED_DEFAULT_ON)
            chat(c, **extra)
            job = app.Job(gen, [1, 2, 3], gen.runs[0], lambda s: None, lambda: False, 0)
            with self.assertRaises(Ended):
                job.begin_start()
            self.assertEqual(gen.engine.calls, [("set_steering", want), ("start_begin",)], extra)


if __name__ == "__main__":
    unittest.main()
