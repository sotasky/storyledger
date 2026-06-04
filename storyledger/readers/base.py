"""
Base reader interface for StoryLedger.

To add support for a new format (epub, mobi, docx, etc.):
1. Create a new file in storyledger/readers/
2. Subclass BaseReader
3. Implement the `read()` method
4. Register in storyledger/readers/__init__.py
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional


@dataclass
class RawText:
    """Represents the raw content loaded from a novel file."""
    content: str                   # Full text content
    source_path: str               # Original file path
    encoding: str                  # Encoding used to read the file
    metadata: dict = None          # Optional: title, author, etc. (format-specific)

    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class BaseReader(ABC):
    """
    Abstract base class for novel file readers.

    Implementations must return a RawText object from read().
    Metadata extraction is optional but encouraged.
    """

    @abstractmethod
    def read(self, path: str, encoding: str = "utf-8") -> RawText:
        """
        Read a novel file and return its raw text content.

        Args:
            path: Path to the file.
            encoding: Text encoding (relevant for text-based formats).

        Returns:
            RawText with full content and metadata.
        """
        ...

    @classmethod
    def supports(cls, path: str) -> bool:
        """
        Return True if this reader supports the given file path.
        Override to implement file extension matching.
        """
        return False
