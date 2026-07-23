"""
Plugin Examples
===============
Pre-built adapters for popular video generation models.
Users can add their own plugins by following the same pattern.
"""

from .ltx_plugin import LTXAdapter
from .longcat_plugin import LongCatAdapter
from .cogvideo_plugin import CogVideoAdapter

__all__ = ["LTXAdapter", "LongCatAdapter", "CogVideoAdapter"]
