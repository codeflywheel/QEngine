"""The real server/dsv4_engine.CLib on a fake ctypes library: what dsv4_create receives. stdlib only (numpy stubbed when
it is not installed). [dsv4-pf-band]

  python3 tests/test_dsv4_clib.py

An earlier argtypes loop in CLib.__init__ (`for f, res, args in ...`) rebound the constructor's `args` parameter to an
argtypes list, so dsv4_create got a list and the server died at start ("'list' object has no attribute 'encode'"). The
other tests replace CLib whole and never build it. Here the real class runs against a stand-in for ctypes.CDLL:
- dsv4_create gets exactly engine_args(a), encoded, with every optional function of the library present (the band
  calls included) and with none of them (an older library);
- the band calls get their restype / argtypes; the handle and the max context are the library's.
"""
import ctypes
import os
import sys
import types
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "server"))
try:
    import numpy  # noqa: F401
except ImportError:   # (dsv4_engine.py imports it at the top; CLib never touches it)
    _np = sys.modules["numpy"] = types.ModuleType("numpy")
    _np.random = types.SimpleNamespace(default_rng=lambda *a: None)
import dsv4_engine  # noqa: E402

# the functions every library has (CLib sets them up unconditionally)
BASE = ("dsv4_create", "dsv4_start", "dsv4_step", "dsv4_pos", "dsv4_max_ctx", "dsv4_set_sampling", "dsv4_reset",
        "dsv4_end_request", "dsv4_trim", "dsv4_archive_info", "dsv4_archive_pressure", "dsv4_set_nocache",
        "dsv4_kvpool_info")


class Fn:
    """a ctypes function stand-in: restype / argtypes as attributes, calls recorded"""

    def __init__(self, lib, name):
        self.lib, self.name, self.restype, self.argtypes = lib, name, None, None

    def __call__(self, *a):
        self.lib.calls.append((self.name, a))
        if self.name == "dsv4_create":
            return 1234   # (a non-null handle)
        if self.name == "dsv4_max_ctx":
            return 65536
        return 0


class FakeLib:
    """ctypes.CDLL(path) stand-in: the functions named in `names`, nothing else (hasattr sees only those)"""

    def __init__(self, names):
        self.calls = []
        for n in names:
            setattr(self, n, Fn(self, n))


def args_ns():
    return types.SimpleNamespace(model="/models/x", max_ctx=65536, no_dspark=True, ctx_static=0, tier_reset=False,
                                 archive_gib=8, kv_pool_mib=0, cache_dir="", route_margin=None, drop_w=None,
                                 engine_args="--profile none --dyn-window -1")


def build(names):
    lib = FakeLib(names)
    orig = dsv4_engine.ctypes.CDLL
    dsv4_engine.ctypes.CDLL = lambda path: lib
    try:
        a = args_ns()
        want = dsv4_engine.engine_args(a)
        c = dsv4_engine.CLib("/fake/libqdsv4.so", want)
    finally:
        dsv4_engine.ctypes.CDLL = orig
    return c, lib, want


def all_names():
    """every dsv4_* / qe_* name the module refers to (every optional feature on)"""
    import re
    src = open(dsv4_engine.__file__).read()
    return sorted(set(BASE) | set(re.findall(r"\b((?:dsv4|qe)_[a-z0-9_]+)\b", src)))


class CLibArgs(unittest.TestCase):
    def created_with(self, lib):
        return [a for n, a in lib.calls if n == "dsv4_create"]

    def test_dsv4_create_gets_engine_args_with_every_optional_function(self):
        names = all_names()
        for f in ("dsv4_prefill_budget", "dsv4_prefill_more", "dsv4_prefill_drop", "dsv4_prefill_band_reserve",
                  "dsv4_prefill_band_pos", "dsv4_band_info"):
            self.assertIn(f, names)   # (the band calls are among them)
        c, lib, want = build(names)
        self.assertEqual(self.created_with(lib), [(want.encode(),)])
        self.assertEqual(c.h, 1234)
        self.assertEqual(c.max_ctx, 65536)
        self.assertTrue(c.has_band)
        self.assertEqual(lib.dsv4_prefill_band_reserve.argtypes, [ctypes.c_void_p, ctypes.c_int])
        self.assertEqual(lib.dsv4_prefill_band_pos.restype, ctypes.c_int)

    def test_dsv4_create_gets_engine_args_from_an_older_library(self):
        c, lib, want = build(BASE)
        self.assertEqual(self.created_with(lib), [(want.encode(),)])
        self.assertFalse(c.has_band)


if __name__ == "__main__":
    unittest.main()
