"""Unit tests for BlueskyClient search, retry, credential hygiene, and fallback paths."""

import logging
from types import SimpleNamespace

import pytest

from zkml_emotion.domain.exceptions import AuthenticationError, ExternalServiceError
from zkml_emotion.domain.models import QueryPlan
from zkml_emotion.ingestion.bluesky import BlueskyClient
from zkml_emotion.logging_config import configure_logging


class _FakeFeed:
    """Fake Bluesky feed endpoint supporting configurable transient failures."""

    def __init__(
        self,
        fail_times: int = 0,
        fail_query: str | None = None,
        feed_posts: list[SimpleNamespace] | None = None,
        fail_feed: bool = False,
    ) -> None:
        """Initialize failure counter and recorded search/feed parameters."""
        self.fail_times = fail_times
        self.fail_query = fail_query
        self.feed_posts = feed_posts
        self.fail_feed = fail_feed
        self.calls: list[dict] = []
        self.feed_calls: list[dict] = []

    def search_posts(self, params: dict, timeout: float = 10.0) -> SimpleNamespace:
        """Return deterministic posts or raise TimeoutError on configured failures."""
        del timeout
        self.calls.append(params)
        q = params["q"]
        if self.fail_query is not None and q == self.fail_query:
            raise TimeoutError("fallback outage")
        if self.fail_times > 0:
            self.fail_times -= 1
            raise TimeoutError("transient timeout")
        return SimpleNamespace(
            posts=[
                SimpleNamespace(
                    uri=f"at://post/{q}/1",
                    record=SimpleNamespace(text="First post", created_at="2026-01-01T00:00:00Z"),
                ),
                SimpleNamespace(
                    uri=f"at://post/{q}/2",
                    record=SimpleNamespace(text=f"Topic {q}", created_at="2026-01-01T00:01:00Z"),
                ),
            ]
        )


class _FakeATProtoClient:
    """Fake ATProto client exposing a mocked ``app.bsky.feed`` and ``login``."""

    def __init__(self, base_url: str | None = None, fail_times: int = 0, login_ok: bool = True):
        """Initialize fake client settings and nested feed double."""
        self.base_url = base_url
        self.login_ok = login_ok
        self.app = SimpleNamespace(bsky=SimpleNamespace(feed=_FakeFeed(fail_times=fail_times)))

    def login(self, username: str, password: str) -> None:
        """Simulate credential verification against ATProto."""
        del username, password
        if not self.login_ok:
            raise RuntimeError("invalid login")


def test_unauthenticated_search_uses_public_appview_and_dedups_deterministically() -> None:
    """Use the public AppView without login and deduplicate repeated post URIs."""
    created: list[_FakeATProtoClient] = []

    def factory(**kwargs):
        """Create and record a fake ATProto client instance."""
        c = _FakeATProtoClient(**kwargs)
        created.append(c)
        return c

    client = BlueskyClient(
        public_appview="https://public.api.bsky.app",
        client_factory=factory,
    )
    plan = QueryPlan(
        original_question="zkml",
        primary_query="zkml",
        fallback_queries=("zk", "ml", "fhe", "privacy"),
        keywords=("zkml", "zk", "ml", "fhe", "privacy"),
    )
    posts = client.search(plan, limit=3)
    assert created[0].base_url == "https://public.api.bsky.app"
    assert all(call["limit"] >= 1 for call in created[0].app.bsky.feed.calls)
    texts = [p.text for p in posts]
    assert texts == [
        "First post",
        "Topic zkml",
        "Topic zk",
        "Topic ml",
        "Topic fhe",
        "Topic privacy",
    ]


def test_retries_transient_timeout_then_succeeds() -> None:
    """Retry transient timeouts within ``max_retries`` and return fetched posts."""
    fake = _FakeATProtoClient(fail_times=1)
    client = BlueskyClient(client_factory=lambda **_: fake, max_retries=2)
    plan = QueryPlan(original_question="zkml", primary_query="zkml")
    posts = client.search(plan, limit=5)
    assert len(posts) == 2


def test_exhausted_retries_raise_external_service_error() -> None:
    """Raise ExternalServiceError once retry attempts are exhausted."""
    fake = _FakeATProtoClient(fail_times=5)
    client = BlueskyClient(client_factory=lambda **_: fake, max_retries=1)
    with pytest.raises(ExternalServiceError):
        client.search(QueryPlan(original_question="zkml", primary_query="zkml"), limit=5)


def test_auth_failure_never_logs_credentials(caplog: pytest.LogCaptureFixture) -> None:
    """Ensure authentication failures never emit usernames or passwords into logs."""
    configure_logging()
    secret_input = "very-secret-test-value-9988"
    client = BlueskyClient(client_factory=lambda **_: _FakeATProtoClient(login_ok=False))
    with caplog.at_level(logging.INFO):
        assert client.verify_credentials("alice.bsky.social", secret_input) is False
        with pytest.raises(AuthenticationError):
            client.search(
                QueryPlan(original_question="zk", primary_query="zk"),
                credentials=("alice.bsky.social", secret_input),
            )
    assert secret_input not in caplog.text
    assert "alice.bsky.social" not in caplog.text


def test_fallback_query_failure_preserves_primary_posts() -> None:
    """Preserve primary posts when a fallback query raises a transient service error."""
    partial_feed = _FakeFeed(fail_query="secondary")
    fake_client = SimpleNamespace(app=SimpleNamespace(bsky=SimpleNamespace(feed=partial_feed)))
    client = BlueskyClient(client_factory=lambda **_: fake_client, max_retries=0)
    plan = QueryPlan(
        original_question="primary topic",
        primary_query="primary",
        fallback_queries=("secondary",),
    )
    posts = client.search(plan, limit=5)
    assert [post.text for post in posts] == ["First post", "Topic primary"]


def test_unauthenticated_search_outage_falls_back_to_public_whats_hot_feed() -> None:
    """Fall back to topic-filtered get_feed when unauthenticated search_posts fails."""
    fake_feed = _FakeFeed(
        fail_times=5,
        feed_posts=[
            SimpleNamespace(
                post=SimpleNamespace(
                    uri="at://feed/unrelated",
                    record=SimpleNamespace(
                        text="Unrelated trending gardening tips",
                        created_at="2026-01-01T00:00:00Z",
                    ),
                )
            ),
            SimpleNamespace(
                post=SimpleNamespace(
                    uri="at://feed/1",
                    record=SimpleNamespace(
                        text="Live zkml feed post",
                        created_at="2026-01-01T00:00:00Z",
                    ),
                )
            ),
            SimpleNamespace(
                post=SimpleNamespace(
                    uri="at://feed/dup",
                    record=SimpleNamespace(
                        text="Live zkml feed post",
                        created_at="2026-01-01T00:00:01Z",
                    ),
                )
            ),
        ],
    )

    def _get_feed(params: dict, timeout: float = 10.0) -> SimpleNamespace:
        del timeout
        fake_feed.feed_calls.append(params)
        return SimpleNamespace(feed=fake_feed.feed_posts)

    fake_feed.get_feed = _get_feed  # type: ignore[attr-defined]
    fake_client = SimpleNamespace(app=SimpleNamespace(bsky=SimpleNamespace(feed=fake_feed)))
    client = BlueskyClient(client_factory=lambda **_: fake_client, max_retries=0)

    plan = QueryPlan(original_question="zkml privacy", primary_query="zkml", keywords=("zkml",))
    posts = client.search(plan, limit=5)
    assert [p.text for p in posts] == ["Live zkml feed post"]
    assert fake_feed.feed_calls and fake_feed.feed_calls[0]["limit"] == 100

    with pytest.raises(ExternalServiceError):
        client.search(
            QueryPlan(
                original_question="quantum entanglement",
                primary_query="quantum",
                keywords=("quantum",),
            ),
            limit=5,
        )


def test_authenticated_search_outage_does_not_use_public_feed_fallback() -> None:
    """Do not substitute public feed posts when an authenticated search fails."""
    fake_client = _FakeATProtoClient(fail_times=5)
    fake_client.app.bsky.feed.get_feed = lambda **_kw: SimpleNamespace(
        feed=[
            SimpleNamespace(
                post=SimpleNamespace(
                    uri="at://feed/1",
                    record=SimpleNamespace(text="Should not use", created_at=""),
                )
            )
        ]
    )
    client = BlueskyClient(client_factory=lambda **_: fake_client, max_retries=0)
    with pytest.raises(ExternalServiceError):
        client.search(
            QueryPlan(original_question="zk", primary_query="zk"),
            limit=3,
            credentials=("alice.bsky.social", "app-pw"),
        )


def test_empty_or_failing_public_feed_fallback_reraises_original_error() -> None:
    """Re-raise ExternalServiceError if public get_feed raises or yields no valid posts."""
    empty_feed = _FakeFeed(fail_times=5)
    empty_feed.get_feed = lambda **_kw: SimpleNamespace(feed=[])  # type: ignore[attr-defined]
    c_empty = SimpleNamespace(app=SimpleNamespace(bsky=SimpleNamespace(feed=empty_feed)))
    client_empty = BlueskyClient(client_factory=lambda **_: c_empty, max_retries=0)
    with pytest.raises(ExternalServiceError):
        client_empty.search(QueryPlan(original_question="zk", primary_query="zk"), limit=3)

    failing_feed = _FakeFeed(fail_times=5)

    def _boom(**_kw):
        raise RuntimeError("feed unavailable")

    failing_feed.get_feed = _boom  # type: ignore[attr-defined]
    c_boom = SimpleNamespace(app=SimpleNamespace(bsky=SimpleNamespace(feed=failing_feed)))
    client_boom = BlueskyClient(client_factory=lambda **_: c_boom, max_retries=0)
    with pytest.raises(ExternalServiceError):
        client_boom.search(QueryPlan(original_question="zk", primary_query="zk"), limit=3)
