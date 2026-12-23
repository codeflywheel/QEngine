"""Activation steering in the server, shared by the 27B and the Flash-Next engine wrappers (engine.py) and their
app.py: the engine calls (qe_capi.h tier 10) as a mixin, and the request field "steering".

Vectors are loaded by the engine at start (QE_STEER=<file.gguf>[:scale], QE_STEER_DIR=<dir>,
QE_STEER_DEFAULT=<name>). A request picks one with
    "steering": false | "<name>" | {"vector": name, "scale": s, "mode": "add"|"project", "layers": [lo, hi]}
(absent or true: the server default; "ablate": true / false is an alias of true / false). GET /v1/steering lists the loaded vectors and their defaults.
"""
import ctypes
import json

_SIGS = {
    "qe_set_steering": (ctypes.c_int, [ctypes.c_void_p, ctypes.c_int, ctypes.c_float]),
    "qe_set_steering_ex": (ctypes.c_int, [ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_int,
                                          ctypes.c_int]),
    "qe_steer_info": (ctypes.c_char_p, [ctypes.c_void_p]),
    "qe_capture": (ctypes.c_int, [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int,
                                  ctypes.POINTER(ctypes.c_float)]),
}
def _dropped_note(info, name):
    """the start-up drop reason of a vector (by name: the file stem), or of all dropped vectors, for an error message"""
    d = info.get("dropped") or []
    if name is not None:
        d = [x for x in d if x.get("file", "").rsplit("/", 1)[-1].rsplit(".", 1)[0] == name or x.get("file", "").endswith("=" + name)]
    return ("; dropped at start: " + "; ".join("%s (%s)" % (x.get("file"), x.get("reason")) for x in d)) if d else ""


class SteeringError(ValueError):
    """A request's steering selection the server refuses (HTTP 400); param: the request field at fault ("steering" or
    "ablate", the error's "param")."""

    def __init__(self, message, param="steering"):
        super().__init__(message)
        self.param = param


DEFAULT = (-2, 1.0, -1, -1, -1)  # the server default vector with its defaults
OFF = (-1, 1.0, -1, -1, -1)


class SteeringMixin:
    """Engine methods for steering; needs self.lib (ctypes.CDLL) and self.h (the engine handle). Engines without
    the calls: no vectors, set_steering only accepts the default / off, capture raises."""

    def _steer_fn(self, name):
        f = getattr(self.lib, name, None)
        if f is not None:
            f.restype, f.argtypes = _SIGS[name]
        return f

    def steer_info(self):
        """{"default": name or None, "vectors": [{name, mode, layers, scale (the defaults), file_layers,
        modes: {add|project: {layers, scale}}, description, intended, file}]}"""
        f = self._steer_fn("qe_steer_info")
        if f is None:
            return {"default": None, "vectors": [], "dropped": []}
        return json.loads(f(self.h).decode("utf-8", "replace"))

    def set_steering(self, vec=-2, scale=1.0, mode=-1, lo=-1, hi=-1):
        """Steering of the next start: vector index (steer_info order), -1 off, -2 the server default; scale
        multiplies the mode's sidecar scale; mode -1 (the vector's default) / 0 add / 1 project; lo, hi the layer
        range (-1, -1: the mode's default; else inside the vector's file_layers). The engine keys its cached
        prefixes / checkpoints / archive by (vector, mode, layers, scale)."""
        ex, one = self._steer_fn("qe_set_steering_ex"), self._steer_fn("qe_set_steering")
        if ex is not None:
            r = ex(self.h, int(vec), float(scale), int(mode), int(lo), int(hi))
        elif one is not None:
            if (mode, lo, hi) != (-1, -1, -1):
                raise ValueError("this engine has no per-request steering mode / layers (qe_set_steering_ex)")
            r = one(self.h, int(vec), float(scale))
        else:
            if vec not in (-1, -2):
                raise ValueError("this engine has no activation steering")
            return
        if r != 0:
            raise ValueError("bad steering selection: vector %d, mode %d, layers %d..%d" % (vec, mode, lo, hi))

    def capture(self, ids, r0, layers, hidden):
        """Mean layer-output residual over the positions [r0, len(ids)) of a fresh unsteered prefill: a flat ctypes
        float array of layers * hidden (layer-major)."""
        f = self._steer_fn("qe_capture")
        if f is None:
            raise RuntimeError("this engine has no activation capture (qe_capture)")
        out = (ctypes.c_float * (layers * hidden))()
        arr = (ctypes.c_int * len(ids))(*ids)
        if f(self.h, arr, len(ids), int(r0), out) != 0:
            raise RuntimeError("capture failed (prompts in flight or no free slot)")
        return out


def _ablate_alias(info, body):
    """"ablate": true / false (the per-request switch of directional-ablation servers) as an alias of "steering": true /
    false (the server default vector / off); "steering" wins when both are given; null counts as absent (as Maya). A
    server without vectors ignores it (review M2: no new HTTP 400 there). [dsv4-refusal-direction] Once a vector is
    loaded, any other value (0, "false") is refused, also next to "steering": a malformed opt-out must not be served
    ablated. "ablate": true on a server with no default vector selects the lone loaded vector (QE_STEER_DEFAULT=off: a
    loaded ablation file that requests opt into); with several and no default it is refused (which one?)."""
    ab, vecs = body.get("ablate"), info.get("vectors")
    if ab is None or not vecs:
        return body
    if not isinstance(ab, bool):
        raise SteeringError('"ablate" must be true or false', "ablate")
    if "steering" in body:
        return body
    if ab is True and info.get("default") is None:
        if len(vecs) > 1:
            raise SteeringError('"ablate": true, but the server has no default vector and %d are loaded; name one with '
                                '"steering": "<name>" (%s)' % (len(vecs), ", ".join(v["name"] for v in vecs)), "ablate")
        return dict(body, steering={"vector": vecs[0]["name"]})
    return dict(body, steering=ab)


def resolve_steering(info, body):
    """The request's "steering" field -> (vector index, scale, mode, lo, hi) for Engine.set_steering. Absent / true:
    the server default (-2); false / null: off (-1); "name" or {"vector": name, "scale": s, "mode": "add"|"project",
    "layers": [lo, hi]}: that vector; the scale multiplies the mode's sidecar scale, mode and layers default to the
    sidecar's (the layers to the chosen mode's default range) and the layers must lie in the vector's file. info: the
    engine's steer_info(). "ablate": see _ablate_alias. Raises SteeringError (a ValueError; HTTP 400, its param the
    field) for an unknown name or a bad value."""
    body = _ablate_alias(info, body)
    if "steering" not in body:
        return DEFAULT
    if body["steering"] is True:
        if info.get("default") is None:
            raise SteeringError('"steering": true, but the server has no default vector%s' % _dropped_note(info, None))
        return DEFAULT
    st = body["steering"]
    if st is False or st is None:
        return OFF
    if isinstance(st, str):
        st = {"vector": st}
    if not isinstance(st, dict):
        raise SteeringError('"steering" must be false, a vector name or {"vector": name, "scale": number, '
                         '"mode": "add"|"project", "layers": [lo, hi]}')
    unknown = sorted(set(st) - {"vector", "scale", "mode", "layers"})
    if unknown:
        raise SteeringError('"steering": unknown field(s) %s (vector, scale, mode, layers)' % ", ".join(unknown))
    vecs = info["vectors"]
    names = [v["name"] for v in vecs]
    name = st.get("vector")
    if name is None:
        if info["default"] is None:
            raise SteeringError('"steering": no default vector; name one of: %s' % (", ".join(names) or "(none loaded)"))
        name = info["default"]
    if name not in names:
        raise SteeringError('unknown steering vector "%s"; loaded: %s%s' % (name, ", ".join(names) or "(none)", _dropped_note(info, name)))
    v = vecs[names.index(name)]
    scale = st.get("scale", 1.0)
    if isinstance(scale, bool) or not isinstance(scale, (int, float)) or scale != scale or abs(scale) == float("inf"):
        raise SteeringError('"steering.scale" must be a finite number')
    mode = st.get("mode")
    if mode is None:
        mi = -1
    elif mode in ("add", "project"):
        mi = 0 if mode == "add" else 1
    else:
        raise SteeringError('"steering.mode" must be "add" or "project"')
    lo = hi = -1
    layers = st.get("layers")
    if layers is not None:
        fl = v.get("file_layers", v.get("layers"))
        if (not isinstance(layers, (list, tuple)) or len(layers) != 2
                or any(isinstance(x, bool) or not isinstance(x, int) for x in layers)):
            raise SteeringError('"steering.layers" must be [lo, hi] (integers, inclusive)')
        lo, hi = int(layers[0]), int(layers[1])
        if lo > hi or lo < fl[0] or hi > fl[1]:
            raise SteeringError('"steering.layers" [%d, %d] not within the layers of vector "%s" (%d..%d)'
                             % (lo, hi, name, fl[0], fl[1]))
    return (names.index(name), float(scale), mi, lo, hi)
