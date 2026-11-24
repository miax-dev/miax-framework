"""Reusable web access: search contract, backends and agent tools. Needs the ``network`` extra."""

from .backends import BraveSearch, DuckDuckGoSearch, ModelNativeSearch
from .search import FallbackSearch, SearchBackend, SearchError, SearchHit, SearchResults
from .tools import web_tools

__all__ = ['BraveSearch', 'DuckDuckGoSearch', 'FallbackSearch', 'ModelNativeSearch', 'SearchBackend', 'SearchError',
           'SearchHit', 'SearchResults', 'web_tools']
