"""[dsv4-vision] The scheduler's side of the encode ahead (DeepSeek-V4 image input; server/ds_vision_pre.py Ahead).

An engine may encode the pictures of a queued request on a worker thread, before the request starts (mm_prepare,
mm_ready, mm_release, mm_wake: server/dsv4_engine.py). The scheduler's part is three small rules, kept here in a module
without the web packages app.py needs, so they are tested wherever python3 runs (tests/test_dsv4_vision.py, class
Sched):

- candidates(): a queued request whose pictures are not encoded yet is no candidate for a start. It neither starts
  nor holds another request back, and it keeps its age.
- held(): a request's pictures go to the worker when the request is queued and are released however it ends, also
  when its client leaves while it is queued (its waiting encodes are dropped, the engine's hold on its rows ends).
- wire_wake(): the worker wakes the scheduler after each encode, so a request that became ready starts at once.
- wire_live_stats(): the worker's numbers in /api/stats are read when asked for, not from the scheduler's last pass.

Engines without these methods (every other engine): every request is a candidate, nothing is handed over."""
import contextlib


def pics_ready(engine, ids):
    """False while the engine still encodes one of the request's pictures. Text requests are not asked about."""
    mm = getattr(ids, "mm", None)
    if not mm:
        return True
    ready = getattr(engine, "mm_ready", None)
    return True if ready is None else bool(ready(mm))


def candidates(queue, engine):
    """The indices of the queued requests that may start now, in queue order."""
    return [i for i, j in enumerate(queue) if pics_ready(engine, j.ids)]


@contextlib.contextmanager
def held(engine, ids):
    """Around the time a request is queued and served: its pictures with the engine's worker, then released."""
    mm = getattr(ids, "mm", None)
    prepare, release = getattr(engine, "mm_prepare", None), getattr(engine, "mm_release", None)
    try:
        if mm and prepare is not None:
            prepare(mm)
        yield
    finally:
        if mm and release is not None:
            release(mm)


def wire_wake(engine, cv):
    """The engine's worker notifies the scheduler's condition after each finished encode. -> the wake function, or
    None for an engine without the worker."""
    if not hasattr(engine, "mm_wake"):
        return None

    def wake():
        with cv:
            cv.notify_all()

    engine.mm_wake = wake
    return wake


def wire_live_stats(engine, metrics):
    """/api/stats reads the engine's live values (its encode worker's queue, the rows it holds) when it is asked, not
    from the scheduler's last pass: an idle scheduler takes no snapshot while the worker and the request threads go on
    changing them (metrics.Metrics.set_engine_live). -> the source, or None for an engine without one."""
    live = getattr(engine, "stats_live", None)
    if live is None:
        return None
    metrics.set_engine_live(live)
    return live

