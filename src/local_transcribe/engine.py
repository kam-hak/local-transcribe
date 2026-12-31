"""`transcribe_cpp`, imported without its start-up log.

The engine writes about 50 lines to stderr while it is being imported, before its own
`set_log_callback` can be reached.
"""

import os
import sys

sys.stderr.flush()
_stderr = os.dup(2)
_devnull = os.open(os.devnull, os.O_WRONLY)
os.dup2(_devnull, 2)
try:
    import transcribe_cpp
finally:
    os.dup2(_stderr, 2)
    os.close(_devnull)
    os.close(_stderr)

__all__ = ["transcribe_cpp"]
