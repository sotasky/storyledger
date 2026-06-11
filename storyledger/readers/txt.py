"""
Plain text (.txt) reader for StoryLedger.
"""

import os
import logging
import time
from pathlib import Path
from storyledger.readers.base import BaseReader, RawText

logger = logging.getLogger(__name__)


class TxtReader(BaseReader):
    """Reads plain .txt files with configurable encoding."""

    SUPPORTED_EXTENSIONS = {".txt"}

    @classmethod
    def supports(cls, path: str) -> bool:
        return Path(path).suffix.lower() in cls.SUPPORTED_EXTENSIONS

    def read(self, path: str, encoding: str = "utf-8") -> RawText:
        path = os.path.abspath(path)
        if not os.path.exists(path):
            raise FileNotFoundError(f"Novel file not found: {path}")

        start = time.perf_counter()
        logger.debug("Disk read start | path=%s encoding=%s", path, encoding)
        try:
            with open(path, "r", encoding=encoding, errors="replace") as f:
                content = f.read()
        except Exception:
            logger.debug(
                "Disk read failed | path=%s elapsed=%.3fs",
                path,
                time.perf_counter() - start,
                exc_info=True,
            )
            raise
        logger.debug(
            "Disk read end | path=%s elapsed=%.3fs chars=%s",
            path,
            time.perf_counter() - start,
            len(content),
        )

        metadata = {
            "filename": os.path.basename(path),
            "size_bytes": os.path.getsize(path),
            "char_count": len(content),
        }

        return RawText(
            content=content,
            source_path=path,
            encoding=encoding,
            metadata=metadata,
        )


# ── Extension point ───────────────────────────────────────────────────────────
# To add epub support:
#   from storyledger.readers.epub import EpubReader
#
# To add mobi support:
#   from storyledger.readers.mobi import MobiReader
#
# Register new readers in get_reader() below.

def get_reader(path: str) -> BaseReader:
    """
    Factory: return the appropriate reader for a given file path.
    Add new reader classes here as more formats are supported.
    """
    readers = [
        TxtReader,
        # EpubReader,   # TODO: add when epub support is implemented
        # MobiReader,   # TODO: add when mobi support is implemented
    ]
    for reader_cls in readers:
        if reader_cls.supports(path):
            return reader_cls()

    ext = Path(path).suffix.lower()
    raise ValueError(
        f"Unsupported file format: '{ext}'. "
        f"Currently supported: .txt. "
        f"To add support, implement a BaseReader subclass and register it in get_reader()."
    )
