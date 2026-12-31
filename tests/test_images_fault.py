#!/usr/bin/env python3
"""A prompt that the engine gave up on while it waited for its images says why (qe_slot_fault), in its error and in the log.   python3 tests/test_images_fault.py"""
import contextlib
import io
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'server'))
from engine import Engine, ImagesFailed, SequenceFault  # noqa: E402

bad = 0


def check(what, ok, more=''):
    global bad
    bad += not ok
    print('ok  ' if ok else 'FAIL', what, '' if ok else more)


def engine(fault):
    e = Engine.__new__(Engine)
    e.slot_fault = lambda slot: fault
    return e


def fault(e, code):
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        ex = e.prompt_fault(3, code)
    return ex, log.getvalue()


ex, log = fault(engine('no memory for the images on the card within 180 s'), -3)
check('images: still an ImagesFailed (HTTP 503)', isinstance(ex, ImagesFailed), type(ex))
check('images: the error says why', 'no memory for the images on the card within 180 s' in str(ex), ex)
check('images: the log says why, with the slot', 'no memory for the images' in log and 'slot 3' in log, repr(log))
ex, log = fault(engine(None), -3)
check('images, no reason from the engine: the old message', str(ex) == 'image input: the vision tower failed; try again later', ex)
ex, _ = fault(engine('KV pool full'), -1)
check('another code: unchanged', type(ex) is SequenceFault and str(ex) == 'KV pool full', ex)
print('FAILED' if bad else 'all passed')
sys.exit(bool(bad))
