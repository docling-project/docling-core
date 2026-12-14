"""dclq."""

from importlib.metadata import version

from dclq.search import SectionMatch, search_section

__version__ = version("dclq")

__all__ = ["SectionMatch", "search_section"]
