from . import visualize
from . import tdcr
from . import caalm
from . import tkeg
from . import async_nli as async_nli

__all__ = ["visualize", "tdcr", "caalm", "tkeg", "async_nli"]

# Lazy import to avoid requiring nano_vectordb at import time
def __getattr__(name):
    if name == "DyRAG":
        from .dyrag import DyRAG
        return DyRAG
    if name == "QueryParam":
        from .base import QueryParam
        return QueryParam
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__version__ = "0.2.0"
__author__ = "DyRAG Team"
__url__ = ""

# Based on nano-graphrag by Jianbai Ye
# Original project: https://github.com/gusye1234/nano-graphrag

# dp stands for data pack
