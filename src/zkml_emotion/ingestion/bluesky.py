"""Resilient Bluesky API client with public AppView fallback and safe logging."""

from __future__ import annotations

import logging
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
        queries = [query_plan.primary_query, *query_plan.fallback_queries]
        per_query = max(1, fetch_budget // max(1, len(queries)))

        deduped: list[PostRecord] = []
        seen_texts: set[str] = set()

        for idx, query in enumerate(queries):
            if not query.strip():
                continue
            target = fetch_budget if idx == 0 else per_query
            try:
                batch = self._search_single_query(client, query, min(target, 100))
            except ExternalServiceError:
                if idx == 0 or not deduped:
                    raise
                logger.warning("Fallback Bluesky query failed; preserving collected posts.")
                continue
            for item in batch:
                if item.text not in seen_texts:
                    seen_texts.add(item.text)
                    deduped.append(item)
                    if len(deduped) >= fetch_budget:
                        return deduped
            if idx == 0 and len(deduped) >= limit:
                break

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


def _extract_posts(response: Any) -> list[PostRecord]:
    """Normalize ATProto search_posts response objects into PostRecord items."""
    raw_posts = getattr(response, "posts", None) or []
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
                )
            )
    return extracted
