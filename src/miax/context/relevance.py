"""Replaceable local relevance scoring; no embedding or generation requests."""

import re
from math import sqrt
from typing import Protocol

_STOP = frozenset('''a an the and or but if then so of in on at to for from with as by is are was were be been being
it its this that these those i me my we our you your he she they them their what which who how why when where
can could would should will do does did have has had not no yes please hello hi hey thanks thank about also
just now again some any something anything tell say said conversation chat message reply response discuss question questions answer answers
think know want need let lets us very more most much really'''.split())


def terms(value: str) -> frozenset[str]:
    return frozenset(word for word in re.findall(r"[^\W_]+", value.casefold()) if len(word) > 2 and word not in _STOP)


class RelevanceScorer(Protocol):
    def score(self, query: str, candidate: str) -> float: ...


class LexicalRelevance:
    """Token overlap baseline. Semantic/paraphrase recall requires another scorer."""

    def score(self, query: str, candidate: str) -> float:
        left, right = terms(query), terms(candidate)
        return len(left & right) / sqrt(len(left) * len(right)) if left and right else 0.0
