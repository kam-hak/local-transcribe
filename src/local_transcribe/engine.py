"""`transcribe_cpp`, imported without its start-up log.

The engine writes about 50 lines to stderr while it is being imported, before its own
`set_log_callback` can be reached. Other threads lose what they write to stderr meanwhile.
"""

import contextlib
import os
import sys
from collections.abc import Iterator


@contextlib.contextmanager
def _quiet_stderr() -> Iterator[None]:
    try:
        saved = os.dup(2)
    except OSError:  # stderr is closed, so there is nothing to keep quiet
        yield
        return
    if sys.stderr is not None:
        sys.stderr.flush()
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 2)
    os.close(devnull)
    try:
        yield
    finally:
        os.dup2(saved, 2)
        os.close(saved)


with _quiet_stderr():
    import transcribe_cpp

__all__ = ["transcribe_cpp"]
