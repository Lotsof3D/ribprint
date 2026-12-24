"""Stopping a long step in the app soon after Stop is pressed.

The app frees itself at once (Session.stop in app/session.py): the stopped step can no
longer store anything. Its thread can't be cut off from outside, though, and until it ends
it holds the memory a new step would need. So the slow code calls check() often, which
raises Stopped once the step has been stopped, and the thread ends by itself.

Only a step started inside watch() is ever stopped. Everywhere else (the command line, an
export, the tests) check() does nothing at all.

`ndi` stands in for scipy.ndimage: the same functions, given the same arguments and handing
back the same results untouched, with a check() before and after each call.
"""
from contextlib import contextmanager
from contextvars import ContextVar

from scipy import ndimage as _ndimage

_stop = ContextVar("ribprint_stop", default=None)


class Stopped(BaseException):
    """Raised inside a step when the user presses Stop. Not an Exception on purpose, like
    KeyboardInterrupt: "except Exception" means "carry on without this", and a stopped step
    must never carry on."""


@contextmanager
def watch(event):
    """Inside this, on this thread, check() raises Stopped once `event` is set."""
    token = _stop.set(event)
    try:
        yield
    finally:
        _stop.reset(token)


def check():
    """End here if the step running on this thread has been stopped."""
    event = _stop.get()
    if event is not None and event.is_set():
        raise Stopped()


class _Checked:
    def __init__(self, module):
        self._module = module

    def __getattr__(self, name):
        if not callable(getattr(self._module, name)):
            return getattr(self._module, name)

        def run(*args, **kw):
            check()
            out = getattr(self._module, name)(*args, **kw)
            check()
            return out
        run.__name__ = name
        setattr(self, name, run)        # made once per function
        return run


ndi = _Checked(_ndimage)
