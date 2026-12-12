"""Cross-process model concurrency slots; OS releases locks on interruption."""
from contextlib import contextmanager
from pathlib import Path
import fcntl
import os
import time

@contextmanager
def model_slot():
    folder = Path(os.environ['V8_LLM_SLOT_DIR'])
    folder.mkdir(parents=True, exist_ok=True)
    handle = None
    while handle is None:
        if os.environ.get('LLM_LOW_PRIORITY') == '1':
            priority = Path(os.environ['LLM_PRIORITY_LOCK']).open('a')
            try:
                fcntl.flock(priority, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                priority.close()
                time.sleep(0.2)
                continue
            fcntl.flock(priority, fcntl.LOCK_UN)
            priority.close()
        for i in range(4):
            candidate = (folder / f'slot_{i}.lock').open('a')
            try:
                fcntl.flock(candidate, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                candidate.close()
                continue
            handle = candidate
            break
        if handle is None:
            time.sleep(0.2)
    try:
        yield
    finally:
        fcntl.flock(handle, fcntl.LOCK_UN)
        handle.close()
