"""Cross-platform process lock, released by the operating system on crashes."""
from contextlib import contextmanager
import os
import time


@contextmanager
def exclusive_lock(path, *, wait_for_lock=False):
    handle = open(path, 'a+b')
    handle.seek(0)
    while True:
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except OSError as exc:
            if not wait_for_lock or exc.errno not in (11, 13, 35, 36):
                handle.close()
                raise RuntimeError(f'Another process holds {path}') from exc
            time.sleep(0.2)
    try:
        # Initialize only after acquiring the byte lock. A waiter must not
        # write another process's locked byte (Windows rejects that write).
        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            handle.write(b'0')
            handle.flush()
        yield
    finally:
        handle.close()


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, value):
        for stream in self.streams:
            stream.write(value)

    def flush(self):
        for stream in self.streams:
            stream.flush()
