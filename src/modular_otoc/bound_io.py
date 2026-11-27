"""Portable, deterministic compression for the within-study numerical tables."""
from contextlib import contextmanager
import gzip
import io


@contextmanager
def compressed_text(path):
    pending = path.with_suffix(path.suffix + ".tmp")
    with pending.open("wb") as dest:
        with gzip.GzipFile(filename="", mode="wb", fileobj=dest, mtime=0, compresslevel=5) as stream:
            with io.TextIOWrapper(stream, encoding="utf-8", newline="") as text:
                yield text
    pending.replace(path)
