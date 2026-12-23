#!/usr/bin/env python3
"""Check the routing of image rows from an engine dump: no reference engine needed.

DeepSeek-V4's router picks, per row and layer, the top 6 experts of sqrt(softplus(logit)) + bias; rows of a picture use
the layer's image bias (GGUF `blk.N.exp_probs_b_vl.bias`) and every other row the text bias (`blk.N.exp_probs_b.bias`).
The engine, run with DSV4_VISDUMP=<dir>, writes for the prefill chunks that hold image rows the router's logits and
picks of a few layers and the pictures' spans (src/dsv4/dsv4.cu documents the files). This tool recomputes the picks on
the CPU from the logits and the model's own biases and says, per layer, how many image rows match the image bias and
how many text rows the text bias. The two biases differ enough that a row routed with the wrong one fails; the count
`image_rows_also_fit_text_bias` shows how well they tell the rows apart (0 = every image row would fail with the text
bias).

    python3 tools/dsv4_route_check.py --gguf <model dir or .gguf> --dump <DSV4_VISDUMP dir> [--layers 0,20,last]

--dump: the engine's folder (every prefill_<k> sub-folder in it is checked) or one prefill_<k> sub-folder.
Exit status: 0 every requested layer of every checked prefill passed, 1 a layer failed or has no dump (or nothing was
dumped), 2 a file could not be read.
Standard library only.
"""
import argparse
import glob
import json
import math
import os
import re
import struct
import sys

TOPK = 6
_SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}   # GGUF value types


def scores(logits, bias):
    """The router's choice scores of one row: sqrt(softplus(logit)) + bias (softplus(x) = x above 20, as the engine)."""
    return [math.sqrt(x if x > 20.0 else math.log1p(math.exp(x))) + b for x, b in zip(logits, bias)]


def top_k(s, k):
    """The k best indices, best first (equal scores: the lower index)."""
    return sorted(range(len(s)), key=lambda e: (-s[e], e))[:k]


def row_ok(s, picks, tol):
    """The picks are a top-len(picks) set of the scores: distinct, in range, none below the len(picks)-th best score
    by more than tol (the engine works in float32 and a tie may fall either way)."""
    if len(set(picks)) != len(picks) or any(e < 0 or e >= len(s) for e in picks):
        return False
    kth = sorted(s, reverse=True)[len(picks) - 1]
    return all(s[e] >= kth - tol for e in picks)


def image_rows(spans, p0, n):
    """Per row of a chunk at positions p0 .. p0 + n - 1: is it inside a picture's span? spans: (start, n_h, n_w); a
    span takes n_h * (n_w + 1) + 2 positions (start, per grid row its tokens and a newline, end)."""
    out = [False] * n
    for start, n_h, n_w in spans:
        for p in range(max(start, p0), min(start + n_h * (n_w + 1) + 2, p0 + n)):
            out[p - p0] = True
    return out


def check_layer(p0, picks, logits, bias_text, bias_image, spans, tol=1e-4):
    """One chunk of one layer. picks [rows][6], logits [rows][experts]; bias_image None = the model has none."""
    img = image_rows(spans, p0, len(picks))
    r = {"rows": len(picks), "image_rows": 0, "image_ok": 0, "text_rows": 0, "text_ok": 0,
         "image_rows_also_fit_text_bias": 0, "first_bad_positions": []}
    zero = [0.0] * len(bias_text)
    for i, (pk, lg) in enumerate(zip(picks, logits)):
        base = scores(lg, zero)
        st = [a + b for a, b in zip(base, bias_text)]
        ok_text = row_ok(st, pk, tol)
        if img[i]:
            ok = bias_image is not None and row_ok([a + b for a, b in zip(base, bias_image)], pk, tol)
            r["image_rows"] += 1
            r["image_ok"] += ok
            r["image_rows_also_fit_text_bias"] += ok_text
        else:
            ok = ok_text
            r["text_rows"] += 1
            r["text_ok"] += ok
        if not ok and len(r["first_bad_positions"]) < 8:
            r["first_bad_positions"].append(p0 + i)
    _verdict(r)
    return r


def _verdict(r):
    # a pass needs image rows (a dump without any proves nothing) and biases that tell the rows apart
    r["pass"] = bool(r["image_rows"] > 0 and r["image_ok"] == r["image_rows"] and r["text_ok"] == r["text_rows"]
                     and r["image_rows_also_fit_text_bias"] < r["image_rows"])


def read_spans(path):
    with open(path) as f:
        return [tuple(int(x) for x in line.split()) for line in f if line.strip()]


def read_route(path):
    """route_L<layer>_p<pos>.i32: int32 position of row 0, int32 rows, [rows][6] int32 expert ids."""
    with open(path, "rb") as f:
        d = f.read()
    p0, n = struct.unpack_from("<ii", d, 0)
    if n < 0 or len(d) != 8 + n * TOPK * 4:
        raise ValueError(f"{path}: {len(d)} bytes do not hold {n} rows of {TOPK} ids")
    ids = struct.unpack_from(f"<{n * TOPK}i", d, 8)
    return p0, [list(ids[i * TOPK:(i + 1) * TOPK]) for i in range(n)]


def read_logits(path, rows):
    with open(path, "rb") as f:
        d = f.read()
    if rows <= 0 or len(d) % (4 * rows):
        raise ValueError(f"{path}: {len(d)} bytes are not {rows} rows of float32")
    ne = len(d) // (4 * rows)
    v = struct.unpack(f"<{rows * ne}f", d)
    return [v[i * ne:(i + 1) * ne] for i in range(rows)]


def _gguf_str(f):
    (n,) = struct.unpack("<Q", f.read(8))
    return f.read(n).decode("utf-8", "replace")


def _gguf_skip(f, t):
    if t in _SCALAR:
        return struct.unpack("<" + _SCALAR[t], f.read(struct.calcsize(_SCALAR[t])))[0]
    if t == 8:
        return _gguf_str(f)
    if t == 9:
        (et,) = struct.unpack("<I", f.read(4))
        (n,) = struct.unpack("<Q", f.read(8))
        if et in _SCALAR:
            f.seek(n * struct.calcsize(_SCALAR[et]), 1)
        else:
            for _ in range(n):
                _gguf_skip(f, et)
        return None
    raise ValueError(f"GGUF value type {t}")


def _gguf_files(path):
    files = sorted(glob.glob(os.path.join(path, "*.gguf"))) if os.path.isdir(path) else [path]
    if not files:
        raise ValueError(f"{path}: no .gguf file")
    return files


def _bias_tensors(path):
    """{(layer, is_image): (file, absolute offset, elements, GGUF tensor type)} over the model's files."""
    out = {}
    for fn in _gguf_files(path):
        with open(fn, "rb") as f:
            if f.read(4) != b"GGUF":
                raise ValueError(f"{fn}: not a GGUF file")
            _ver, nt, nkv = struct.unpack("<IQQ", f.read(20))
            align = 32
            for _ in range(nkv):
                k = _gguf_str(f)
                (t,) = struct.unpack("<I", f.read(4))
                v = _gguf_skip(f, t)
                if k == "general.alignment":
                    align = int(v)
            infos = []
            for _ in range(nt):
                name = _gguf_str(f)
                (nd,) = struct.unpack("<I", f.read(4))
                dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
                ty, off = struct.unpack("<IQ", f.read(12))
                infos.append((name, dims, ty, off))
            data = (f.tell() + align - 1) // align * align
        for name, dims, ty, off in infos:
            m = re.fullmatch(r"blk\.(\d+)\.exp_probs_b(_vl)?\.bias", name)
            if m:
                out[(int(m.group(1)), bool(m.group(2)))] = (fn, data + off, math.prod(dims), ty)
    return out


def _read_bias(entry):
    fn, off, n, ty = entry
    fmt = {0: "f", 1: "e"}.get(ty)   # F32, F16
    if fmt is None:
        raise ValueError(f"{fn}: routing bias of GGUF tensor type {ty} (F32 or F16 expected)")
    with open(fn, "rb") as f:
        f.seek(off)
        return list(struct.unpack(f"<{n}{fmt}", f.read(n * struct.calcsize(fmt))))


def bias_layers(path):
    """The layers that have a text routing bias."""
    return sorted(layer for (layer, vl) in _bias_tensors(path) if not vl)


def read_biases(path, layers):
    """{layer: (text bias, image bias or None)} from a GGUF file or a folder of them."""
    t = _bias_tensors(path)
    out = {}
    for layer in layers:
        if (layer, False) not in t:
            raise ValueError(f"{path}: no blk.{layer}.exp_probs_b.bias")
        out[layer] = (_read_bias(t[(layer, False)]), _read_bias(t[(layer, True)]) if (layer, True) in t else None)
    return out


def check_dump(gguf, dump, layers, tol=1e-4):
    """Every chunk of the requested layers in a DSV4_VISDUMP folder. A requested layer without a dump is no pass."""
    spans = read_spans(os.path.join(dump, "spans.txt"))
    found = {layer: sorted(glob.glob(os.path.join(dump, f"route_L{layer}_p*.i32"))) for layer in layers}
    bias = read_biases(gguf, [layer for layer in layers if found[layer]])
    rep = {"spans": [list(s) for s in spans], "layers": {}}
    for layer in layers:
        files = found[layer]
        if not files:
            rep["layers"][str(layer)] = {"missing": True, "pass": False}
            continue
        tot = None
        for fn in files:
            p0, picks = read_route(fn)
            r = check_layer(p0, picks, read_logits(fn[:-4] + ".logits.f32", len(picks)), bias[layer][0], bias[layer][1], spans, tol)
            if tot is None:
                tot = r
            else:
                for k in ("rows", "image_rows", "image_ok", "text_rows", "text_ok", "image_rows_also_fit_text_bias"):
                    tot[k] += r[k]
                tot["first_bad_positions"] = (tot["first_bad_positions"] + r["first_bad_positions"])[:8]
        tot["chunks"] = len(files)
        tot["image_bias_in_model"] = bias[layer][1] is not None
        _verdict(tot)
        rep["layers"][str(layer)] = tot
    rep["pass"] = all(v["pass"] for v in rep["layers"].values())
    return rep


def check_all(gguf, dump, layers, tol=1e-4):
    """A DSV4_VISDUMP folder of an engine run (a sub-folder prefill_<k> per prefill call of a sequence with pictures),
    or one such sub-folder. A prefill without any routing dump had no image rows in a chunk (a later turn's text after
    pictures already held): skipped. A pass needs at least one checked prefill."""
    if os.path.exists(os.path.join(dump, "spans.txt")):
        dirs = {os.path.basename(os.path.normpath(dump)): dump}
    else:
        subs = [x for x in glob.glob(os.path.join(dump, "prefill_*")) if os.path.isdir(x)]
        dirs = {os.path.basename(x): x for x in sorted(subs, key=lambda x: int(x.rsplit("_", 1)[1]) if x.rsplit("_", 1)[1].isdigit() else -1)}
    rep = {"prefills": {}}
    for name, path in dirs.items():
        if not glob.glob(os.path.join(path, "route_L*_p*.i32")):
            rep["prefills"][name] = {"skipped": True}
            continue
        rep["prefills"][name] = check_dump(gguf, path, layers, tol)
    done = [r for r in rep["prefills"].values() if not r.get("skipped")]
    rep["pass"] = bool(done) and all(r["pass"] for r in done)
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--gguf", required=True, help="the model's GGUF file or folder")
    ap.add_argument("--dump", required=True, help="the engine's DSV4_VISDUMP folder")
    ap.add_argument("--layers", default="0,20,last", help="layers to check (the engine dumps 0, 20 and the last)")
    ap.add_argument("--tol", type=float, default=1e-4, help="score tolerance for ties")
    ap.add_argument("--json", action="store_true", help="print the report as JSON")
    a = ap.parse_args(argv)
    try:
        have = bias_layers(a.gguf)
        if not have:
            raise ValueError(f"{a.gguf}: no routing bias (blk.N.exp_probs_b.bias)")
        layers = sorted({have[-1] if x == "last" else int(x) for x in a.layers.split(",") if x})
        rep = check_all(a.gguf, a.dump, layers, a.tol)
    except (OSError, ValueError, struct.error) as e:
        print(f"dsv4_route_check: {e}", file=sys.stderr)
        return 2
    if a.json:
        print(json.dumps(rep, indent=1))
        return 0 if rep["pass"] else 1
    for name, one in rep["prefills"].items():
        if one.get("skipped"):
            print(f"{name}: no routing dump (no image rows in a chunk): skipped")
            continue
        for layer, r in one["layers"].items():
            if r.get("missing"):
                print(f"{name} layer {layer}: no dump (FAIL)")
                continue
            print(f"{name} layer {layer}: image rows {r['image_ok']}/{r['image_rows']} match the image bias, text rows "
                  f"{r['text_ok']}/{r['text_rows']} match the text bias; {r['image_rows_also_fit_text_bias']} image rows would "
                  f"also fit the text bias ({'PASS' if r['pass'] else 'FAIL'})"
                  + (f"; first bad positions {r['first_bad_positions']}" if r["first_bad_positions"] else ""))
    if not rep["prefills"]:
        print("no prefill dump in the folder")
    print("ROUTE CHECK PASS" if rep["pass"] else "ROUTE CHECK FAIL")
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
