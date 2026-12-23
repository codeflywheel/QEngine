"""[dsv4-vision] CPU test of DSV4 image input through server/app.py with the fake DSV4 C library of
tests/test_dsv4_shared.py (no GPU, no weights; the real tokenizer from a DSV4 GGUF's metadata, skipped without it;
needs the server's packages and Pillow).

  QE_DSV4_MODEL=<Maya-S dir> python3 tests/test_dsv4_vision_server.py

The fake gains the image calls (dsv4_vision_info's values, dsv4_add_image_fp, dsv4_clear_images) and records what the
server hands it. Checks: with --vision 1 the engine arguments carry it, /v1/models and /props report image input, a
data: URL image (OpenAI) and a base64 image block (Anthropic) reach the engine as the resized pixels with their span in
the prompt (every position the image token), an http(s) URL / an undecodable image / an image over the byte cap / a
picture the engine refuses are HTTP 400, the placeholder typed as text stays text, a second request with the same
image is not registered again, a text request after it clears the engine's list, tool results with images written in
call order get their own pictures, an image request starts beside a long prompt in flight (the scheduler); without
--vision the image becomes the text note (HTTP 200), as before.
"""
import base64
import io
import os
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import test_dsv4_shared as S  # noqa: E402  (sets up sys.path, the fake NVML, the temp dir)

import dsv4_engine  # noqa: E402

INFO = [14, 3, 1024, 544 * 544, 129264, 5120, 0, 0]   # DeepSeek-V4.1-Flash-1214's vision container
IMG = INFO[4]
NOTE = "[image omitted: this server runs without vision]"


class VisL(S.FakeL):
    def dsv4_clear_images(self, h):
        self.f.want = []
        self.f.clears += 1

    def dsv4_add_image_fp(self, h, start, w, hh, fp, rgb):   # (rgb None: a reuse probe, fingerprint and span only)
        self.f.adds.append((start, w, hh, None if rgb is None else len(rgb)))
        if self.f.refuse:
            return self.f.refuse
        self.f.want.append((start, w, hh, rgb is not None))
        return 0


class VisCLib(S.FakeCLib):
    def __init__(self, lib, args):
        super().__init__(lib, args)
        self.L = VisL(self)
        self.has_vision = "--vision 1" in args
        self.want, self.adds, self.clears, self.refuse = [], [], 0, 0
        self.seen = []   # (ids, the engine's picture list) of every start / prompt part

    def vision_info(self):
        return list(INFO) if self.has_vision else None

    def vision_stats(self):
        return [float(len(self.pixels())), 0.0, 0.0, 0.0] if self.has_vision else None

    def pixels(self):   # the registrations that carried pixels (a start; probes carry none)
        return [a for a in self.adds if a[3] is not None]

    def start(self, ids, cache=True):
        self.seen.append((list(ids), list(self.want)))
        return super().start(ids, cache)

    def prefill_part(self, ids, follow=0):
        self.seen.append((list(ids), list(self.want)))
        return super().prefill_part(ids, follow)


def make(extra=()):
    S.FakeCLib, keep = VisCLib, S.FakeCLib
    try:
        app, gen, c, f = S.make(extra)
    finally:
        S.FakeCLib = keep
    return app, gen, c, f


def png(w, h, color):
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def user(*parts):
    return [{"role": "user", "content": list(parts)}]


def text(t):
    return {"type": "text", "text": t}


def image_url(url):
    return {"type": "image_url", "image_url": {"url": url}}


def main():
    if not os.path.isdir(S.MAYA):
        print(f"SKIP: no DSV4 GGUF dir at {S.MAYA} (QE_DSV4_MODEL)")
        return 0
    try:
        import PIL  # noqa: F401
    except ImportError:
        print("SKIP: no Pillow")
        return 0
    check = S.check
    dsv4_engine.CLib = VisCLib
    app, gen, c, f = make(["--vision", "1", "--vision-dir", "/models/vision", "--max-image-mib", "2"])
    S.TOK = gen.tok
    check("engine args carry --vision", "--vision 1" in f.args and "--vision-dir /models/vision" in f.args, f.args)
    check("image input on", gen.dsv4_vision and gen.vision is None and gen.engine.has("vision"), gen.dsv4_vision)
    d = c.get("/v1/models").json()["data"][0]
    check("/v1/models reports image input", d["input_modalities"] == ["text", "image"], d)
    check("/props modalities.vision", c.get("/props").json()["modalities"]["vision"] is True)

    # 1. one image as a data: URL: 800 x 600 -> 812 x 602 pixels, a span of 15 * 21 + 2 = 317 image tokens
    red = "data:image/png;base64," + png(800, 600, (255, 0, 0))
    q = user(text("What colour is this?"), image_url(red))
    st, r = S.chat(c, q, reasoning_effort="none", max_tokens=32, temperature=0)
    ids, want = f.seen[-1]
    span = [i for i, t in enumerate(ids) if t == IMG]
    check("image request served", st == 200 and r["choices"][0]["message"]["content"] is not None, (st, r))
    check("the engine got the resized pixels, once", f.pixels() == [(span[0] if span else -1, 812, 602, 812 * 602 * 3)], f.adds)
    check("the span: 317 image tokens in a row at its start", len(span) == 317 and span == list(range(span[0], span[0] + 317))
          and want == [(span[0], 812, 602, True)], (len(span), want))
    check("prompt tokens count the span", r["usage"]["prompt_tokens"] == len(ids), (r["usage"], len(ids)))
    # 2. the same conversation again: the same picture list is not sent to the engine again
    n_add = len(f.pixels())
    st, r = S.chat(c, q, reasoning_effort="none", max_tokens=32, temperature=0)
    check("same image again: its pixels are not sent again", st == 200 and len(f.pixels()) == n_add, (st, f.adds))
    # 3. a text request after it: the engine's list is emptied before its start
    st, r = S.chat(c, [{"role": "user", "content": "Hello there."}], reasoning_effort="none", max_tokens=32, temperature=0)
    check("text request after an image: no pictures at its start", st == 200 and f.seen[-1][1] == [] and IMG not in f.seen[-1][0],
          f.seen[-1][1])
    # 4. two images, and the placeholder typed as text: the literal stays text, two spans
    blue = "data:image/png;base64," + png(100, 100, (0, 0, 255))   # 546 x 546 -> 13 * 14 + 2 = 184 tokens
    q2 = user(text("Compare <｜deepseek_image｜> (a literal) with these:"), image_url(red), text("and"), image_url(blue))
    st, r = S.chat(c, q2, reasoning_effort="none", max_tokens=32, temperature=0)
    ids, want = f.seen[-1]
    check("two images + a typed placeholder", st == 200 and sum(1 for t in ids if t == IMG) == 317 + 184
          and [(w, h) for _, w, h, _ in want] == [(812, 602), (546, 546)], (st, want))
    # 5. Anthropic image block (base64)
    r = c.post("/v1/messages", json={"model": "x", "max_tokens": 32, "temperature": 0,
                                     "messages": [{"role": "user", "content": [
                                         {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                                                      "data": png(800, 600, (0, 255, 0))}},
                                         {"type": "text", "text": "What colour is this?"}]}]})
    check("Anthropic image block", r.status_code == 200 and f.seen[-1][1] and f.seen[-1][1][0][1:3] == (812, 602),
          (r.status_code, f.seen[-1][1]))
    # 6. refusals: HTTP 400, nothing reaches the engine
    n_add, n_seen = len(f.adds), len(f.seen)
    bad = {"an http URL": "https://example.com/cat.png", "an http URL (plain)": "http://example.com/cat.png",
           "not base64": "data:image/png;base64,@@@", "not an image": "data:image/png;base64," + base64.b64encode(b"hello").decode(),
           "over the byte cap": "data:image/png;base64," + base64.b64encode(b"\0" * (3 << 20)).decode()}
    for name, url in bad.items():
        st, r = S.chat(c, user(text("see"), image_url(url)), reasoning_effort="none", max_tokens=8)
        check(f"400: {name}", st == 400 and r.get("error", {}).get("type") == "invalid_request_error", (st, r))
    r = c.post("/v1/messages", json={"model": "x", "max_tokens": 8, "messages": [{"role": "user", "content": [
        {"type": "image", "source": {"type": "url", "url": "https://example.com/cat.png"}}, {"type": "text", "text": "see"}]}]})
    check("400: an Anthropic URL source", r.status_code == 400, r.status_code)
    check("refused images never reach the engine", len(f.adds) == n_add and len(f.seen) == n_seen, (f.adds[n_add:], len(f.seen)))
    # 7. a picture the engine refuses (dsv4_add_image_fp -2): the request's fault, the next request is served
    f.refuse = -2
    green = "data:image/png;base64," + png(640, 480, (0, 255, 0))
    st, r = S.chat(c, user(text("see"), image_url(green)), reasoning_effort="none", max_tokens=8)
    check("400: the engine refuses the picture", st == 400, (st, r))
    f.refuse = 0
    st, r = S.chat(c, user(text("see"), image_url(green)), reasoning_effort="none", max_tokens=8, temperature=0)
    check("served after a refusal", st == 200 and f.seen[-1][1] and f.seen[-1][1][0][1:3] == (644, 490), (st, f.seen[-1][1]))
    pi = gen.engine.pool_info()   # (the metrics port is off in this harness: the engine's own stats)
    check("stats: engine.dsv4.vision", pi["dsv4"].get("vision", {}).get("encoded") == len(f.pixels()), pi["dsv4"].get("vision"))
    # 8. tool results with images: the renderer writes them in the order of their calls (c1, c2), the request lists
    # them the other way round; each span gets its own picture
    tools = [{"type": "function", "function": {"name": "shot", "description": "A screenshot",
                                               "parameters": {"type": "object", "properties": {}}}}]
    q3 = [{"role": "user", "content": "Take two shots."},
          {"role": "assistant", "content": None, "tool_calls": [
              {"id": "c1", "type": "function", "function": {"name": "shot", "arguments": "{}"}},
              {"id": "c2", "type": "function", "function": {"name": "shot", "arguments": "{}"}}]},
          {"role": "tool", "tool_call_id": "c2", "content": [text("the second"), image_url(red)]},    # 812 x 602
          {"role": "tool", "tool_call_id": "c1", "content": [text("the first"), image_url(blue)]}]    # 546 x 546
    st, r = S.chat(c, q3, tools=tools, reasoning_effort="none", max_tokens=16, temperature=0)
    check("tool results with images: each span its own picture", st == 200 and
          [(w, h) for _, w, h, _ in f.seen[-1][1]] == [(546, 546), (812, 602)], (st, f.seen[-1][1]))
    # 9. the scheduler: an image request behind a long prompt in flight starts before that prompt ends (its pictures
    # travel with its slot: capability mm_slices; the engines that take images at one start still wait)
    keep_pass = S.FakeCLib.PASS_S
    S.FakeCLib.PASS_S = 0.01
    res = {}
    td = threading.Thread(target=lambda: res.update(d=S.chat(c, [{"role": "user", "content": "Count for the long one."}],
                                                             reasoning_effort="none", max_tokens=700, temperature=0)))
    td.start()
    time.sleep(0.1)
    n0 = len(f.seen)
    tl = threading.Thread(target=lambda: res.update(l=S.chat(c, [{"role": "user", "content": "Summarise: " + "word " * 12000}],
                                                             reasoning_effort="none", max_tokens=8, temperature=0)))
    tl.start()
    time.sleep(0.15)
    st, r = S.chat(c, user(text("And this one?"), image_url(blue)), reasoning_effort="none", max_tokens=8, temperature=0)
    tl.join()
    td.join()
    S.FakeCLib.PASS_S = keep_pass
    calls = f.seen[n0:]
    long_calls = [i for i, (ids, _) in enumerate(calls) if len(ids) > 2000 and IMG not in ids]
    img_calls = [i for i, (ids, _) in enumerate(calls) if IMG in ids]
    check("the long prompt was fed in parts", len(long_calls) >= 3, len(long_calls))
    check("an image request starts beside a long prompt in flight", st == 200 and bool(img_calls) and bool(long_calls)
          and img_calls[0] < long_calls[-1], (st, img_calls[:1], long_calls[-1:], len(calls)))

    # 10. without --vision: v2.4.0's behaviour, the image becomes a text note and the engine is not asked
    app2, gen2, c2, f2 = make()
    S.TOK = gen2.tok
    check("vision off: not in the engine args", "--vision" not in f2.args and not gen2.dsv4_vision, f2.args)
    check("vision off: /v1/models text only", c2.get("/v1/models").json()["data"][0]["input_modalities"] == ["text"])
    st, r = S.chat(c2, user(text("What colour is this?"), image_url(red)), reasoning_effort="none", max_tokens=16, temperature=0)
    ids = f2.seen[-1][0]
    check("vision off: the note instead of the image (HTTP 200)", st == 200 and NOTE in gen2.tok.decode(ids, skip_special_tokens=False)
          and IMG not in ids and f2.adds == [], (st, f2.adds))
    st, r = S.chat(c2, user(text("see"), image_url("https://example.com/cat.png")), reasoning_effort="none", max_tokens=8)
    check("vision off: a URL is no error either", st == 200, st)

    print(f"{'FAIL: ' + ', '.join(S.FAILS) if S.FAILS else 'ALL PASS'}", flush=True)
    return 1 if S.FAILS else 0


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
