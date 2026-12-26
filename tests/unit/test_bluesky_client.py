import logging
from types import SimpleNamespace

import pytest

from zkml_emotion.domain.exceptions import AuthenticationError, ExternalServiceError
from zkml_emotion.domain.models import QueryPlan
from zkml_emotion.ingestion.bluesky import BlueskyClient
from zkml_emotion.logging_config import configure_logging


class _FakeFeed:
    def __init__(self, fail_times: int = 0) -> None:
        self.fail_times = fail_times
        self.calls: list[dict] = []

    def search_posts(self, params: dict, timeout: float = 10.0):
        self.calls.append(params)
        if self.fail_times > 0:
            self.fail_times -= 1
            raise TimeoutError("transient timeout")
        q = params["q"]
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
    def __init__(self, base_url: str | None = None, fail_times: int = 0, login_ok: bool = True):
        self.base_url = base_url
        self.login_ok = login_ok
        self.app = SimpleNamespace(bsky=SimpleNamespace(feed=_FakeFeed(fail_times=fail_times)))

    def login(self, username: str, password: str) -> None:
        if not self.login_ok:
            raise RuntimeError("invalid login")


def test_unauthenticated_search_uses_public_appview_and_dedups_deterministically() -> None:
    created: list[_FakeATProtoClient] = []

    def factory(**kwargs):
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
    fake = _FakeATProtoClient(fail_times=1)
    client = BlueskyClient(client_factory=lambda **_: fake, max_retries=2)
    plan = QueryPlan(original_question="zkml", primary_query="zkml")
    posts = client.search(plan, limit=5)
    assert len(posts) == 2


def test_exhausted_retries_raise_external_service_error() -> None:
    fake = _FakeATProtoClient(fail_times=5)
    client = BlueskyClient(client_factory=lambda **_: fake, max_retries=1)
    with pytest.raises(ExternalServiceError):
        client.search(QueryPlan(original_question="zkml", primary_query="zkml"), limit=5)


def test_auth_failure_never_logs_credentials(caplog: pytest.LogCaptureFixture) -> None:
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
    class _PartialFeed:
        def search_posts(self, params: dict, timeout: float = 10.0):
            if params["q"] == "primary":
                return SimpleNamespace(
                    posts=[
                        SimpleNamespace(
                            uri="at://post/primary/1",
                            record=SimpleNamespace(text="Primary post", created_at="2026-01-01"),
                        )
                    ]
                )
            raise TimeoutError("fallback outage")

    fake_client = SimpleNamespace(app=SimpleNamespace(bsky=SimpleNamespace(feed=_PartialFeed())))
    client = BlueskyClient(client_factory=lambda **_: fake_client, max_retries=0)
    plan = QueryPlan(
        original_question="primary topic",
        primary_query="primary",
        fallback_queries=("secondary",),
    )
    posts = client.search(plan, limit=5)
    assert [post.text for post in posts] == ["Primary post"]
