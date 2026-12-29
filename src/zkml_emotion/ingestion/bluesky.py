"""Resilient Bluesky API client with public AppView fallback and safe logging."""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable
from typing import Any, Protocol

from atproto import Client

from zkml_emotion.domain.exceptions import AuthenticationError, ExternalServiceError
from zkml_emotion.domain.models import PostRecord, QueryPlan

logger = logging.getLogger(__name__)


class PostFetcher(Protocol):
    """Protocol for fetching social posts and validating optional credentials."""

    def search(
        self,
        query_plan: QueryPlan,
        limit: int = 20,
        credentials: tuple[str, str] | None = None,
    ) -> list[PostRecord]:
        """Fetch deduplicated posts matching query_plan."""

    def verify_credentials(self, username: str, password: str) -> bool:
        """Return True if Bluesky accepts the supplied credentials."""


_DEFAULT_PUBLIC_FEED_URI = (
    "at://did:plc:z72i7hdynmk6r22z27h6tvur/app.bsky.feed.generator/whats-hot"
)


class BlueskyClient:
    """Thread-safe Bluesky search client using public AppView when unauthenticated."""

    def __init__(
        self,
        public_appview: str = "https://public.api.bsky.app",
        timeout_sec: float = 10.0,
        max_retries: int = 2,
        client_factory: Callable[..., Any] | None = None,
    ) -> None:
        """Initialize the Bluesky client with AppView endpoint and retry budget."""
        self._public_appview = public_appview
        self._timeout_sec = timeout_sec
        self._max_retries = max_retries
        self._client_factory = client_factory or Client

    def verify_credentials(self, username: str, password: str) -> bool:
        """Verify username and app password against Bluesky without logging secrets."""
        if not username.strip() or not password:
            return False
        client = self._build_client(authenticated=True)
        try:
            client.login(username.strip(), password)
            return True
        except Exception:
            logger.warning("Bluesky authentication failed.")
            return False

    @staticmethod
    def _append_unique_posts(
        batch: list[PostRecord],
        deduped: list[PostRecord],
        seen_texts: set[str],
        fetch_budget: int,
    ) -> bool:
        """Append unseen posts into deduped and return True once fetch_budget is filled."""
        for item in batch:
            if item.text in seen_texts:
                continue
            seen_texts.add(item.text)
            deduped.append(item)
            if len(deduped) >= fetch_budget:
                return True
        return False

    def _fetch_query_batch(
        self,
        client: Any,
        query: str,
        target: int,
        is_primary: bool,
        has_results: bool,
    ) -> list[PostRecord]:
        """Execute one Bluesky query, tolerating fallback failures once posts exist."""
        try:
            return self._search_single_query(client, query, min(target, 100))
        except ExternalServiceError:
            if is_primary or not has_results:
                raise
            logger.warning("Fallback Bluesky query failed; preserving collected posts.")
            return []

    @staticmethod
    def _non_empty_queries(query_plan: QueryPlan) -> list[str]:
        """Collect non-blank primary and fallback Bluesky search queries."""
        queries: list[str] = []
        for candidate in (query_plan.primary_query, *query_plan.fallback_queries):
            if candidate.strip():
                queries.append(candidate)
        return queries

    def search(
        self,
        query_plan: QueryPlan,
        limit: int = 20,
        credentials: tuple[str, str] | None = None,
    ) -> list[PostRecord]:
        """Fetch unique candidate posts across primary and fallback queries."""
        if limit <= 0:
            return []

        client = self._create_session_client(credentials)
        fetch_budget = min(max(limit * 2, limit), 100)
        queries = self._non_empty_queries(query_plan)
        per_query = max(1, fetch_budget // max(1, len(queries)))

        deduped: list[PostRecord] = []
        seen_texts: set[str] = set()
        for idx, query in enumerate(queries):
            target = fetch_budget if idx == 0 else per_query
            try:
                batch = self._fetch_query_batch(client, query, target, idx == 0, bool(deduped))
            except ExternalServiceError as exc:
                if credentials is None and not deduped:
                    return self._fallback_public_feed(client, query_plan, fetch_budget, exc)
                raise
            if self._append_unique_posts(batch, deduped, seen_texts, fetch_budget):
                return deduped
            if idx == 0 and len(deduped) >= limit:
                break

        return deduped

    def _fallback_public_feed(
        self,
        client: Any,
        query_plan: QueryPlan,
        fetch_budget: int,
        original_exc: ExternalServiceError,
    ) -> list[PostRecord]:
        """Fall back to topic-filtered whats-hot public feed when searchPosts fails."""
        feed_api = getattr(getattr(getattr(client, "app", None), "bsky", None), "feed", None)
        get_feed = getattr(feed_api, "get_feed", None)
        if not callable(get_feed):
            raise original_exc
        params = {"feed": _DEFAULT_PUBLIC_FEED_URI, "limit": 100}
        try:
            try:
                response = get_feed(params=params, timeout=self._timeout_sec)
            except TypeError:
                response = get_feed(params=params)
        except Exception:
            logger.warning("Bluesky public feed fallback failed after search_posts error.")
            raise original_exc from None

        raw_feed = getattr(response, "feed", None) or []
        posts = _extract_posts_from_items(
            [getattr(entry, "post", None) for entry in raw_feed],
            source="public_feed_fallback",
        )
        relevant = _filter_topic_relevant_posts(posts, query_plan)
        deduped: list[PostRecord] = []
        self._append_unique_posts(relevant, deduped, set(), fetch_budget)
        if not deduped:
            raise original_exc
        return deduped

    def _create_session_client(self, credentials: tuple[str, str] | None) -> Any:
        """Build an authenticated or public AppView ATProto client."""
        if credentials and credentials[0].strip() and credentials[1]:
            client = self._build_client(authenticated=True)
            try:
                client.login(credentials[0].strip(), credentials[1])
                return client
            except Exception as exc:
                logger.warning("Bluesky login rejected during search.")
                raise AuthenticationError("Failed to authenticate with Bluesky.") from exc
        return self._build_client(authenticated=False)

    def _build_client(self, authenticated: bool) -> Any:
        """Instantiate an ATProto client pointing at PDS or public AppView."""
        if authenticated:
            return self._client_factory()
        try:
            return self._client_factory(base_url=self._public_appview)
        except TypeError:
            return self._client_factory()

    def _search_single_query(self, client: Any, query: str, limit: int) -> list[PostRecord]:
        """Run a single search_posts query with bounded retry on transient errors."""
        last_error: Exception | None = None
        for attempt in range(self._max_retries + 1):
            try:
                response = client.app.bsky.feed.search_posts(
                    params={"q": query, "limit": limit},
                    timeout=self._timeout_sec,
                )
                return _extract_posts(response)
            except TypeError:
                try:
                    response = client.app.bsky.feed.search_posts(
                        params={"q": query, "limit": limit}
                    )
                    return _extract_posts(response)
                except Exception as exc:
                    last_error = exc
            except Exception as exc:
                last_error = exc

            if attempt < self._max_retries:
                time.sleep(0.4 * (attempt + 1))

        logger.warning("Bluesky search_posts failed after retries for query=%r", query[:64])
        raise ExternalServiceError("Unable to retrieve posts from Bluesky.") from last_error


def _extract_query_terms(query_plan: QueryPlan) -> tuple[str, ...]:
    """Extract normalized keyword and question tokens for topic filtering."""
    kw_tokens = [
        tok
        for kw in query_plan.keywords
        for tok in (
            *re.findall(r"[a-z0-9_]{2,}", kw.lower()),
            re.sub(r"[^a-z0-9_]", "", kw.lower()),
        )
        if len(tok) >= 2
    ]
    q_tokens = re.findall(r"[a-z0-9_]{3,}", query_plan.original_question.lower())
    return tuple(dict.fromkeys([*kw_tokens, *q_tokens]))


def _post_matches_terms(text: str, terms: tuple[str, ...]) -> bool:
    """Return True when post text contains a whole-word token or 4+ char substring."""
    lower_text = text.lower()
    words = set(re.findall(r"[a-z0-9_]+", lower_text))
    return any((term in words) or (len(term) >= 4 and term in lower_text) for term in terms)


def _filter_topic_relevant_posts(
    posts: list[PostRecord],
    query_plan: QueryPlan,
) -> list[PostRecord]:
    """Retain only posts matching normalized query tokens to avoid unrelated noise."""
    terms = _extract_query_terms(query_plan)
    if not terms:
        return []
    return [post for post in posts if _post_matches_terms(post.text, terms)]


def _extract_posts(response: Any) -> list[PostRecord]:
    """Normalize ATProto search_posts response objects into PostRecord items."""
    raw_posts = getattr(response, "posts", None) or []
    return _extract_posts_from_items(raw_posts)


def _extract_posts_from_items(
    raw_posts: list[Any],
    source: str = "search",
) -> list[PostRecord]:
    """Normalize a sequence of ATProto post objects into PostRecord items."""
    extracted: list[PostRecord] = []
    for post in raw_posts:
        record = getattr(post, "record", None)
        text = getattr(record, "text", None)
        if isinstance(text, str) and text.strip():
            extracted.append(
                PostRecord(
                    text=text.strip(),
                    uri=str(getattr(post, "uri", "") or ""),
                    created_at=str(getattr(record, "created_at", "") or ""),
                    source=source,
                )
            )
    return extracted
