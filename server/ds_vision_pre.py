"""[dsv4-vision] DeepSeek-V4.1 image input, the server's half (the DSV4 engine runs the vision tower itself).

A picture is resized as DeepSeek's inference/image_processor.py does it: scaled up to at least `min_pixels`, each
side rounded up to a multiple of the patch size, shrunk (aspect kept) until its patch grid, merged `merge` x `merge` by
the aligner, costs at most `max_tokens` prompt tokens, then fitted with gray (127) padding. Its
<｜deepseek_image｜> placeholder in the prompt becomes the span

    [IMAGE_START] + ([IMAGE] * n_w + [IMAGE_NEW_LINE]) * n_h + [IMAGE_END]        n_h * (n_w + 1) + 2 tokens

every position carrying the image token. The engine gets the resized pixels and their fingerprint
(dsv4_add_image_fp: RGB bytes, row-major; SHA-256 based, computed here once per picture) and scales the pixels to
[-1, 1] in its patch kernel. Before the resize the EXIF orientation is applied and transparency gets a white matte. The geometry (patch, merge, token and pixel limits, the image token) is
the engine's (dsv4_vision_info: the vision container's config), not a constant of this file.

Images come as data: URLs or base64 only: this server fetches no image URL. Every refusal here is an ImageError
(HTTP 400). The resize plan and the span layout are ported from upstream PR #159 (wannagoxuf); the standard library is
all this module needs, except prepare(), which decodes with Pillow.

The resize plan (plan, _solve_resize_ratio: DeepSeek's image_processor.py as Project Maya's serve/ds4_vision.py
carries it), the span layout and prepare()'s two extra steps (EXIF orientation, a white matte under transparency) are
from Project Maya, used under its licence:

MIT License

Copyright (c) 2026 Peasant Smith and the Project Maya contributors
Copyright (c) 2026 Niko1221 and the Strata contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""
import base64
import binascii
import hashlib
import io
import math
import struct
import threading
from collections import OrderedDict, namedtuple

PLACEHOLDER = "<｜deepseek_image｜>"
MAX_IMAGE_BYTES = 64 << 20          # an encoded image larger than this is refused (--max-image-mib)
# A decoded size larger than this is refused from the image's header, before a pixel is read (a small file can hold a
# huge picture). It bounds a request's peak memory: 40 megapixels are 120 MB as RGB (160 MB with alpha), once for the
# decode and, only for a picture with an orientation tag or transparency, about once more for the turned / matted copy;
# everything after the resize is at most ~5.4 MB. An 8K screenshot (33 megapixels) fits.
MAX_SOURCE_PIXELS = 40_000_000
PICTURE_CACHE_BYTES = 64 << 20      # prepared pictures kept by a Pictures object (their pixel bytes)

Geometry = namedtuple("Geometry", "patch merge max_tokens min_pixels image_token max_wh_ratio", defaults=(None,))
# a prepared picture: the resized pixels (height * width * 3 bytes, row-major) and their fingerprint
Picture = namedtuple("Picture", "width height rgb fp")


def fingerprint(width, height, rgb):
    """The picture's 16-byte fingerprint: the first 16 bytes of SHA-256(width | height as 4 bytes little endian each |
    the pixels). The engine keys its encoder cache and every cached prompt state by it (dsv4_vision_plan.h img_fp is
    the same function). Computed here, once per prepared picture and off the engine's thread."""
    h = hashlib.sha256(struct.pack("<II", width, height))
    h.update(rgb)
    return h.digest()[:16]


class ImageError(ValueError):
    """An image input the server cannot use (not a data: URL, undecodable, too large, a geometry the engine refuses):
    the client's request is at fault, HTTP 400."""
    status, etype = 400, "invalid_request_error"


def geometry_from_info(info):
    """The engine's dsv4_vision_info values (patch, merge, max tokens, min pixels, image token, row width, 0, 0)."""
    patch, merge, max_tokens, min_pixels, image_token = (int(v) for v in info[:5])
    if patch <= 0 or merge <= 0 or max_tokens < 5 or image_token < 0:
        raise ValueError(f"the engine reports no usable vision geometry: {list(info)}")
    return Geometry(patch, merge, max_tokens, min_pixels, image_token)


def span_tokens(n_h, n_w):
    """Prompt tokens of a picture whose aligner grid is n_h x n_w."""
    return n_h * (n_w + 1) + 2


def _llm_grid(best_h, best_w, g):
    return math.ceil((best_h // g.patch) / g.merge), math.ceil((best_w // g.patch) / g.merge)


def _solve_resize_ratio(height, width, g):
    """Largest aspect-preserving pixel size whose token grid still fits in max_tokens (the reference's closed form)."""
    r = height / width
    max_w = math.sqrt((g.max_tokens - 2) / r + 0.25) - 0.5
    max_h = max_w * r
    cell = g.patch * g.merge
    if max_w < 1.0:   # very tall: a single column
        return (g.max_tokens - 2) // 2 * cell, cell
    if max_h < 1.0:   # very wide: a single row
        return cell, (g.max_tokens - 3) * cell
    beta = min(math.floor(max_w) * cell / width, math.floor(max_h) * cell / height)
    return math.floor(height * beta / g.patch) * g.patch, math.floor(width * beta / g.patch) * g.patch


def plan(width, height, g):
    """(n_h, n_w, best_height, best_width) of a picture of this size: the reference's plan_image_grid."""
    if width <= 0 or height <= 0:
        raise ImageError(f"an image of {width} x {height} pixels")
    p = g.patch
    if g.max_wh_ratio is not None and width > height * g.max_wh_ratio:
        width = height * g.max_wh_ratio
    if 0 < width * height < g.min_pixels:
        ratio = (g.min_pixels / (width * height)) ** 0.5
        width, height = int(width * ratio), int(height * ratio)
    best_w, best_h = math.ceil(width / p) * p, math.ceil(height / p) * p
    n_h, n_w = _llm_grid(best_h, best_w, g)
    if span_tokens(n_h, n_w) > g.max_tokens:
        best_h, best_w = _solve_resize_ratio(height, width, g)
        n_h, n_w = _llm_grid(best_h, best_w, g)
    check_grid(best_w, best_h, g)
    return n_h, n_w, best_h, best_w


def check_grid(width, height, g):
    """The engine's rule for the pixels it is handed (dsv4_vision_plan.h grid_of): both sides positive multiples of the
    patch size, at most max_tokens prompt tokens. Returns (n_h, n_w); ImageError otherwise."""
    if width <= 0 or height <= 0 or width % g.patch or height % g.patch:
        raise ImageError(f"an image of {width} x {height} pixels (both sides must be positive multiples of {g.patch})")
    n_h, n_w = _llm_grid(height, width, g)
    if span_tokens(n_h, n_w) > g.max_tokens:
        raise ImageError(f"an image of {width} x {height} pixels is {span_tokens(n_h, n_w)} image tokens, more than "
                         f"{g.max_tokens}")
    return n_h, n_w


def image_bytes(src, max_bytes=MAX_IMAGE_BYTES):
    """An image content part's source -> its encoded bytes. Accepted: a data: URL with base64 data, or bare base64 (the
    Anthropic `source.data`). An http(s) URL is refused (this server fetches nothing), as is anything else."""
    if not isinstance(src, str) or not src:
        raise ImageError("image input: no image data")
    s = src.lstrip()
    low = s[:8].lower()
    if low.startswith("http://") or low.startswith("https://"):
        raise ImageError("image input: image URLs are not fetched; send the image as a data: URL or as base64 data")
    if low.startswith("data:"):
        head, sep, payload = s.partition(",")
        if not sep or ";base64" not in head.lower():
            raise ImageError("image input: a data: URL must carry base64 data (data:image/...;base64,...)")
    elif "://" in s[:16] or low.startswith("file:"):
        raise ImageError("image input: only data: URLs and base64 data are read")
    else:
        payload = s
    if len(payload) * 3 // 4 > max_bytes + 3:   # (before decoding: the size a base64 text of this length holds)
        raise ImageError(f"image input: the image is larger than {max_bytes >> 20} MiB")
    try:
        data = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError):
        try:   # (line breaks / spaces inside the base64 text, as some clients wrap it)
            data = base64.b64decode("".join(payload.split()), validate=True)
        except (binascii.Error, ValueError) as ex:
            raise ImageError(f"image input: the image data is not valid base64 ({ex})") from None
    if not data:
        raise ImageError("image input: no image data")
    if len(data) > max_bytes:
        raise ImageError(f"image input: the image is larger than {max_bytes >> 20} MiB")
    return data


def prepare(data, g):
    """Encoded image bytes (any format Pillow reads) -> (width, height, rgb): the reference's load_image up to the
    pixels (RGB, the plan's size, gray 127 padding, no stretch); rgb = height * width * 3 bytes, row-major.
    Two steps the reference leaves out, as for this server's other models (and Project Maya's DSV4 server): the EXIF
    orientation is applied (the picture as a viewer shows it), and transparent areas become white, not the black a
    plain RGB conversion gives them."""
    try:
        from PIL import Image, ImageOps
    except ImportError:
        raise RuntimeError("image input needs Pillow (pip install pillow)") from None
    try:
        with Image.open(io.BytesIO(data)) as source:
            if source.width * source.height > MAX_SOURCE_PIXELS:
                raise ImageError(f"image input: {source.width} x {source.height} pixels is more than this server decodes")
            source.load()
            # (no full-size copy that is not needed: a turned copy only with an orientation tag, a converted one only
            # for another mode than RGB: MAX_SOURCE_PIXELS says what that bounds)
            image = ImageOps.exif_transpose(source) if source.getexif().get(0x0112, 1) != 1 else source
            if image.mode in ("RGBA", "LA", "PA") or (image.mode == "P" and "transparency" in image.info):
                image = image.convert("RGBA")
                matte = Image.new("RGB", image.size, (255, 255, 255))
                matte.paste(image, mask=image.getchannel("A"))
                image = matte
            elif image.mode != "RGB":
                image = image.convert("RGB")
            n_h, n_w, best_h, best_w = plan(image.width, image.height, g)
            if g.max_wh_ratio is not None and image.width >= g.max_wh_ratio * image.height:
                image = image.resize((best_w, best_h))
            else:
                image = ImageOps.pad(image, (best_w, best_h), color=(127, 127, 127))
            rgb = image.tobytes()
    except ImageError:
        raise
    except Exception as ex:  # whatever Pillow raises for bytes it cannot read (not an image, truncated, a bomb)
        raise ImageError(f"image input: the image could not be read ({ex})") from None
    if image.size != (best_w, best_h) or len(rgb) != best_w * best_h * 3:
        raise ImageError("image input: the resized image has an unexpected size")
    return best_w, best_h, rgb


def expand(ids, pictures, g):
    """Each image token of the rendered prompt (one placeholder per image, in order) -> its picture's span.
    pictures: [Picture]. -> (new ids, mm) with mm = [(start, width, height, rgb, fp)]: start = the span's first
    position in the new ids (the engine's dsv4_add_image_fp contract)."""
    tok = g.image_token
    marks = sum(1 for t in ids if t == tok)
    if marks != len(pictures):
        raise ImageError(f"image input: the prompt has {marks} image placeholders for {len(pictures)} images")
    out, mm, k = [], [], 0
    for t in ids:
        if t != tok:
            out.append(t)
            continue
        p = pictures[k]
        k += 1
        n_h, n_w = check_grid(p.width, p.height, g)
        mm.append((len(out), p.width, p.height, p.rgb, p.fp))
        out.extend([tok] * span_tokens(n_h, n_w))
    return out, mm


class Pictures:
    """The request side of the image input: sources -> prepared pictures -> the expanded prompt and the engine's mm.
    A conversation sends its pictures again with every turn, so the prepared pictures (resized pixels + fingerprint)
    are kept by the encoded bytes' SHA-256: the least recently used go first once their pixel bytes pass keep_bytes
    (64 MiB by default: at least 11 pictures of the largest size, 1,024 tokens = ~5.4 MB, and many more small ones; a
    picture larger than the limit is used and not kept). The limit is bytes, not a count, so it bounds the server's
    memory whatever the pictures' sizes; a picture a request in service still uses stays alive with that request.
    Used from the request threads (a lock around the cache; a picture's decode and resize run outside it)."""

    def __init__(self, geometry, max_bytes=MAX_IMAGE_BYTES, prepare_fn=None, keep_bytes=PICTURE_CACHE_BYTES):
        self.g, self.max_bytes, self.keep_bytes = geometry, int(max_bytes), int(keep_bytes)
        self._prepare = prepare_fn or prepare
        self._cache = OrderedDict()   # sha256 of the encoded bytes -> Picture
        self._bytes = 0
        self._mu = threading.Lock()

    def cached_bytes(self):
        return self._bytes

    def picture(self, src):
        data = image_bytes(src, self.max_bytes)
        key = hashlib.sha256(data).digest()
        with self._mu:
            pic = self._cache.get(key)
            if pic is not None:
                self._cache.move_to_end(key)
                return pic
        w, h, rgb = self._prepare(data, self.g)
        pic = Picture(w, h, rgb, fingerprint(w, h, rgb))
        if len(rgb) > self.keep_bytes:
            return pic
        with self._mu:
            if key in self._cache:   # (the same picture prepared twice at once: one object stays)
                pic = self._cache[key]
            else:
                self._cache[key] = pic
                self._bytes += len(pic.rgb)
            self._cache.move_to_end(key)
            while self._bytes > self.keep_bytes and len(self._cache) > 1:
                _, old = self._cache.popitem(last=False)
                self._bytes -= len(old.rgb)
        return pic

    def build(self, sources, ids, order=None):
        """The request's image sources (in the request's order) and its prompt ids -> (expanded ids, mm). order: the
        sources' indices in the order the renderer wrote their placeholders (it may differ from the request's: tool
        results are written in the order of their calls); None = the request's order. An image the renderer did not
        write exactly once is refused. ImageError: HTTP 400."""
        if order is not None:
            if len(order) != len(sources) or set(order) != set(range(len(sources))):
                raise ImageError(f"image input: {len(sources)} images, but the prompt format placed {len(order)} of them "
                                 "(an image in a place the format has none)")
            sources = [sources[i] for i in order]
        return expand(list(ids), [self.picture(s) for s in sources], self.g)


class ImageRefused(ImageError):
    """The engine refused a picture at dsv4_add_image_fp (its geometry, image input off): the request's fault."""


def mm_key(mm):
    """What tells two requests' picture lists apart for the engine link: positions, sizes and fingerprints (the
    pictures' content, whatever buffers hold them)."""
    return None if not mm else tuple((int(s), int(w), int(h), bytes(fp)) for s, w, h, _, fp in mm)


def register(lib, handle, mm, rows=True):
    """The pictures of the prompt the next engine calls carry: dsv4_clear_images, then dsv4_add_image_fp per picture.
    rows True: with the pixels (the engine encodes a picture unless it holds its rows); False: fingerprints and spans
    only, which is all a reuse probe needs (nothing is encoded or hashed). lib: the ctypes library (or a stand-in
    with the two functions). ImageRefused (HTTP 400) when the engine refuses one; RuntimeError when an encode fails
    (an engine error)."""
    lib.dsv4_clear_images(handle)
    for start, w, h, rgb, fp in mm or ():
        if len(rgb) != w * h * 3 or len(fp) != 16:
            lib.dsv4_clear_images(handle)
            raise ImageRefused(f"image input: {len(rgb)} bytes for a picture of {w} x {h} pixels")
        rc = lib.dsv4_add_image_fp(handle, int(start), int(w), int(h), fp, rgb if rows else None)
        if rc == 0:
            continue
        lib.dsv4_clear_images(handle)   # (no half-registered list stays behind)
        raise_encode(rc, start, w, h)


def raise_encode(rc, start, w, h):
    """The error of a picture the engine did not take (the code of dsv4_add_image_fp or dsv4_encode_image): the
    request's fault (ImageRefused, HTTP 400) when the engine refused it, an engine error when the tower failed."""
    if rc == -1:
        raise ImageRefused("image input: the engine runs without image input (--vision 1)")
    if rc == -2:
        raise ImageRefused(f"image input: the engine refused a picture of {w} x {h} pixels at prompt position {start} "
                           "(see the server log)")
    raise RuntimeError(f"the vision tower failed on a picture of {w} x {h} pixels (engine code {rc}; see the server log)")


class EngineLink:
    """The C API's picture list as the adapter tracks it: use(mm) before every engine call that takes a request's ids
    (requests are time-sliced: each sets its own list first). An unchanged list is not sent again; a list the engine
    has with its pixels also serves a probe of the same pictures."""

    def __init__(self, lib, handle):
        self.lib, self.h, self.key, self.rows = lib, handle, None, False

    def use(self, mm, rows=True):
        """rows False: for a reuse probe (no pixels sent). True when the list was sent to the engine."""
        key = mm_key(mm)
        if key == self.key and (self.rows or not rows or key is None):
            return False
        self.key, self.rows = None, False   # (a refusal leaves the C list empty)
        register(self.lib, self.h, mm, rows)
        self.key, self.rows = key, bool(rows)
        return True


def _say(msg):
    """A log line that cannot fail its caller (a closed stdout must not end the worker thread)."""
    try:
        print(msg, flush=True)
    except Exception:
        pass


class Ahead:
    """The pictures of queued requests, encoded before their request starts. The tower takes about a third of a second
    for a 1,024-token picture; run inside the start (dsv4_add_image_fp, on the thread that drives the engine) it holds
    up every other request's tokens for that long, per picture. Here one worker thread calls dsv4_encode_image, a C
    call that may run beside the others: the engine encodes the picture and HOLDS its rows until dsv4_release_image, so
    the request's start finds them whatever the encoder cache kept meanwhile.

    prepare(mm) when a request is queued; ready(mm) is what the scheduler asks before it starts one (False: leave it
    queued; it never waits here); failure(mm) the first picture whose encode failed (the request is ready then: its
    start reports the error); release(mm) when the request is over, however it ended: a queued encode nobody else
    wants is dropped (a client that left costs no tower time) and the engine's hold on the rows ends with the last
    request that wanted the picture. Nothing is remembered past the requests that brought a picture.

    At most max_pictures pictures and max_bytes of pixels wait at a time (one picture always may); what finds no room
    joins when ready() is asked again. The rows held are bounded by the engine (--vision-pin-mib): past it a picture
    is encoded but not held (stats not_held), and may be encoded again at its start if the cache dropped it. If the
    worker's thread ever ends, requests stop waiting for it: their starts encode, as without a worker.
    mm: [(start, width, height, rgb, fingerprint), ...] or None (a text request)."""

    QUEUED, RUNNING, READY, FAILED = range(4)

    class _Pic:
        __slots__ = ("state", "rc", "want", "w", "h", "rgb", "held")

        def __init__(self, state, rc, w, h, rgb):
            self.state, self.rc, self.want, self.w, self.h, self.rgb, self.held = state, rc, 0, w, h, rgb, False

    def __init__(self, lib, handle, max_pictures=16, max_bytes=128 << 20, on_done=None, start=True):
        import collections
        import threading
        self.lib, self.h, self.max_pictures, self.max_bytes, self.on_done = lib, handle, max_pictures, max_bytes, on_done
        self._cv = threading.Condition()
        self._e = {}                         # fingerprint -> _Pic
        self._q = collections.deque()        # fingerprints waiting, in order
        self._qbytes = 0
        self._reqs = {}                      # id(mm) -> the fingerprints that request counts as wanting
        self._n = {"encoded": 0, "failed": 0, "cancelled": 0, "not_held": 0}
        self._threaded, self._thread, self._closed = bool(start), None, False

    # ---- the requests' side (any thread)
    def _gone(self):
        """(locked) True when nothing encodes ahead any more: closed, or the worker's thread ended by itself. Then no
        request waits: ready() says yes and the start encodes."""
        if not self._closed and self._thread is not None and not self._thread.is_alive():
            self._closed = True
            for fp in list(self._q):   # (what waited is given up; a held picture stays held until its release)
                del self._e[fp]
            self._q.clear()
            self._qbytes = 0
            _say("[dsv4] vision worker: its thread ended; pictures are encoded inline, at their request's start, from now on")
        return self._closed

    def _want(self, mm, pic):
        """the picture is tracked (queued now if it is new and there is room) and this request counts as wanting it"""
        start, w, h, rgb, fp = pic
        fp = bytes(fp)
        e = self._e.get(fp)
        if e is None and (len(rgb) != int(w) * int(h) * 3 or len(fp) != 16):
            # what register() refuses before dsv4_add_image_fp is refused here before dsv4_encode_image (the C side
            # reads the buffer by the size it is told): the request is ready and its start answers 400
            e = self._e[fp] = self._Pic(self.FAILED, -2, int(w), int(h), None)
            self._n["failed"] += 1
            _say(f"[dsv4] image input: refused before the encode, at prompt position {start}: " +
                 (f"{len(rgb)} bytes for a picture of {w} x {h} pixels" if len(fp) == 16 else f"a fingerprint of {len(fp)} bytes"))
        if e is None:
            if self._q and (len(self._q) >= self.max_pictures or self._qbytes + len(rgb) > self.max_bytes):
                return None
            e = self._e[fp] = self._Pic(self.QUEUED, 0, int(w), int(h), rgb)
            self._q.append(fp)
            self._qbytes += len(rgb)
            if self._threaded and self._thread is None:
                import threading
                self._thread = threading.Thread(target=self._work, name="dsv4-vision-ahead", daemon=True)
                self._thread.start()
            self._cv.notify_all()
        mine = self._reqs.setdefault(id(mm), set())
        if fp not in mine:
            mine.add(fp)
            e.want += 1
        return e

    def prepare(self, mm):
        if not mm:
            return
        with self._cv:
            if self._gone():
                return
            for pic in mm:
                self._want(mm, pic)

    def ready(self, mm):
        if not mm:
            return True
        with self._cv:
            if self._gone():
                return True
            ok = True
            for pic in mm:
                e = self._want(mm, pic)
                ok = ok and e is not None and e.state in (self.READY, self.FAILED)
            return ok

    def failure(self, mm):
        """(the C call's code, start, width, height) of the first picture whose encode failed, or None"""
        with self._cv:
            for start, w, h, _, fp in mm or ():
                e = self._e.get(bytes(fp))
                if e is not None and e.state == self.FAILED:
                    return e.rc, int(start), int(w), int(h)
        return None

    def _unhold(self, fps):
        """the engine's hold on these pictures' rows ends (outside the lock: a C call)"""
        for fp in fps:
            try:
                self.lib.dsv4_release_image(self.h, fp)
            except Exception as ex:
                _say(f"[dsv4] vision worker: dsv4_release_image: {type(ex).__name__}: {ex}")

    def release(self, mm):
        if not mm:
            return
        free = []
        with self._cv:
            for fp in self._reqs.pop(id(mm), ()):
                e = self._e.get(fp)
                if e is None:
                    continue
                e.want -= 1
                if e.want > 0 or e.state == self.RUNNING:   # (a running encode ends by itself: _finish drops it)
                    continue
                if e.state == self.QUEUED:
                    self._q.remove(fp)
                    self._qbytes -= len(e.rgb)
                    self._n["cancelled"] += 1
                if e.held:
                    free.append(fp)
                del self._e[fp]
        self._unhold(free)

    def stats(self):
        with self._cv:
            st = [e.state for e in self._e.values()]
            return dict(self._n, queued=st.count(self.QUEUED), running=st.count(self.RUNNING), tracked=len(st),
                        held=sum(1 for e in self._e.values() if e.held))

    def alive(self):
        return self._thread is not None and self._thread.is_alive()

    def close(self):
        """No encode starts after this; the one running ends first, and what the engine still holds is given back
        (the caller may then unload the library)."""
        with self._cv:
            self._closed = True
            self._cv.notify_all()
        if self._thread is not None:
            self._thread.join()
        with self._cv:
            free = [fp for fp, e in self._e.items() if e.held]
            for fp in free:
                self._e[fp].held = False
        self._unhold(free)

    # ---- the worker's side
    def _take(self):
        fp = self._q.popleft()
        e = self._e[fp]
        self._qbytes -= len(e.rgb)
        e.state = self.RUNNING
        return fp, e

    def _encode(self, fp, e):
        try:
            return int(self.lib.dsv4_encode_image(self.h, e.w, e.h, fp, e.rgb))
        except Exception as ex:   # (a ctypes error must not end the worker: this picture failed, the next one is tried)
            _say(f"[dsv4] vision worker: {type(ex).__name__}: {ex}")
            return -3

    def _finish(self, fp, e, rc):
        """rc: 0 encoded and held by the engine, 1 encoded but not held (its bound), below 0 failed"""
        free = []
        with self._cv:
            e.state, e.rc, e.rgb, e.held = (self.READY if rc >= 0 else self.FAILED), rc, None, rc == 0
            self._n["encoded" if rc >= 0 else "failed"] += 1
            self._n["not_held"] += rc == 1
            if e.want <= 0 or self._closed:   # every request that wanted it is gone (or close() already ran)
                if e.held:
                    e.held = False
                    free.append(fp)
                if e.want <= 0:
                    self._e.pop(fp, None)
        self._unhold(free)
        if self.on_done is not None:
            try:
                self.on_done()
            except Exception as ex:   # (the scheduler polls its queue anyway: a failed wake costs at most a moment)
                _say(f"[dsv4] vision worker: the wake callback failed: {type(ex).__name__}: {ex}")

    def step(self):
        """One queued encode, on the calling thread (tests; the worker's loop is this). False: nothing was queued."""
        with self._cv:
            if not self._q:
                return False
            fp, e = self._take()
        self._finish(fp, e, self._encode(fp, e))
        return True

    def _work(self):
        while True:
            with self._cv:
                while not self._q and not self._closed:
                    self._cv.wait()
                if self._closed:
                    return
                fp, e = self._take()
            rc = -3
            try:
                rc = self._encode(fp, e)
            finally:   # (whatever happened, the picture gets its state: nobody waits for one that is no longer worked on)
                self._finish(fp, e, rc)
