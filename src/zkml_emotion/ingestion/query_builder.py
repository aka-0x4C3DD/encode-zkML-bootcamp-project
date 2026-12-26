"""Deterministic, spaCy-free Bluesky BM25 query builder."""

from __future__ import annotations

import re
from typing import Protocol

from zkml_emotion.domain.exceptions import ValidationError
from zkml_emotion.domain.models import QueryPlan

_QUOTED_PHRASE_RE = re.compile(r'"([^"]{2,80})"')
_TOKEN_RE = re.compile(r"(?:[#@$][A-Za-z0-9_.-]+|[A-Za-z0-9]+(?:[-_.][A-Za-z0-9]+)*)")
_WORD_BOUNDARY_TECH_RE = re.compile(
    r"\b(?:ai|ml|zk|fhe|ui|ux|vr|ar|llm|nlp|eth|btc|sol|gpu|api|sdk|tee|mpc)\b",
    re.IGNORECASE,
)

_LEAD_IN_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^(?:how|what)\s+(?:do|does|did|are|is)\s+"
        r"(?:people|users|folks|developers|devs|everyone|they)\s+"
        r"(?:feel|think|say|react)\s+(?:about|towards|regarding|on)\s+",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:what(?:'s|\s+is)\s+the\s+(?:sentiment|opinion|mood|vibe)\s+"
        r"(?:about|on|around|towards)\s+)",
        re.IGNORECASE,
    ),
)

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "about",
        "all",
        "am",
        "an",
        "and",
        "any",
        "anybody",
        "anyone",
        "are",
        "around",
        "as",
        "at",
        "be",
        "been",
        "being",
        "bluesky",
        "bsky",
        "but",
        "by",
        "can",
        "could",
        "currently",
        "did",
        "do",
        "does",
        "doing",
        "everyone",
        "feel",
        "feeling",
        "feelings",
        "folks",
        "for",
        "from",
        "get",
        "getting",
        "have",
        "how",
        "i",
        "in",
        "into",
        "is",
        "it",
        "its",
        "just",
        "lately",
        "like",
        "me",
        "mood",
        "more",
        "most",
        "my",
        "now",
        "of",
        "on",
        "opinion",
        "opinions",
        "or",
        "our",
        "people",
        "post",
        "posts",
        "react",
        "reacting",
        "reaction",
        "reactions",
        "really",
        "recent",
        "recently",
        "regarding",
        "right",
        "said",
        "say",
        "saying",
        "sentiment",
        "should",
        "so",
        "some",
        "someone",
        "something",
        "talking",
        "tell",
        "that",
        "the",
        "their",
        "them",
        "there",
        "these",
        "they",
        "think",
        "thinking",
        "this",
        "those",
        "thoughts",
        "to",
        "today",
        "towards",
        "up",
        "users",
        "very",
        "was",
        "we",
        "were",
        "what",
        "whats",
        "when",
        "where",
        "which",
        "who",
        "why",
        "with",
        "would",
        "you",
        "your",
    }
)


class QueryBuilder(Protocol):
    """Protocol for translating user questions into search plans."""

    def build_query_plan(self, question: str) -> QueryPlan:
        """Build a deterministic QueryPlan from a user question."""


class BlueskyQueryBuilder:
    """Zero-dependency deterministic query builder for Bluesky search_posts."""

    def __init__(self, max_question_length: int = 500) -> None:
        """Initialize the query builder with maximum input length."""
        self._max_question_length = max_question_length

    def build_query_plan(self, question: str) -> QueryPlan:
        """Normalize question and extract high-signal Bluesky search queries."""
        cleaned = " ".join(question.strip().split())
        if not cleaned:
            raise ValidationError("Question must not be empty.")
        if len(cleaned) > self._max_question_length:
            raise ValidationError(
                f"Question exceeds maximum length of {self._max_question_length} characters."
            )

        keywords = _extract_query_keywords(cleaned)
        if not keywords:
            fallback = _sanitize_raw_fallback(cleaned)
            return QueryPlan(
                original_question=cleaned,
                primary_query=fallback,
                fallback_queries=(),
                keywords=(fallback,),
            )

        primary_terms = keywords[:4]
        primary_query = " ".join(primary_terms)
        fallbacks = [
            q for q in (keywords[:6] if len(primary_terms) > 1 else ()) if q != primary_query
        ]
        return QueryPlan(
            original_question=cleaned,
            primary_query=primary_query,
            fallback_queries=tuple(dict.fromkeys(fallbacks)),
            keywords=keywords,
        )


def _extract_query_keywords(cleaned: str) -> tuple[str, ...]:
    """Extract ordered quoted phrases, signal tokens, and tech acronyms."""
    quoted = [f'"{m.strip()}"' for m in _QUOTED_PHRASE_RE.findall(cleaned) if m.strip()]
    stripped = _strip_lead_in(_QUOTED_PHRASE_RE.sub(" ", cleaned))
    tokens = _extract_signal_tokens(stripped)
    acronyms = [match.group(0) for match in _WORD_BOUNDARY_TECH_RE.finditer(stripped)]
    return tuple(dict.fromkeys([*quoted, *tokens, *acronyms]))


def _strip_lead_in(text: str) -> str:
    """Remove conversational lead-in phrasing before extracting topic terms."""
    result = text.strip()
    for pattern in _LEAD_IN_PATTERNS:
        result = pattern.sub("", result)
    return result.strip()


def _extract_signal_tokens(text: str) -> list[str]:
    """Extract informative tokens while preserving hashtags, cashtags, and handles."""
    selected: list[str] = []
    for raw in _TOKEN_RE.findall(text):
        lower = raw.lower()
        if lower in _STOPWORDS:
            continue
        is_special = raw.startswith(("#", "$", "@")) or any(ch.isupper() for ch in raw[1:])
        if is_special or len(raw) >= 3:
            selected.append(raw)
    return selected


def _sanitize_raw_fallback(text: str) -> str:
    """Produce a safe non-empty fallback query when only stopwords were entered."""
    words = [w for w in _TOKEN_RE.findall(text) if w]
    return " ".join(words[:4]) if words else text[:80]
