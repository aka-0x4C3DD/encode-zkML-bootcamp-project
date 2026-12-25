"""Backward-compatible web entrypoint delegating to zkml_emotion.web:create_app."""

from __future__ import annotations

from zkml_emotion.config import Settings
from zkml_emotion.web import create_app

settings = Settings()
app = create_app(settings=settings)

if __name__ == "__main__":
    app.run(
        host=settings.flask_host,
        port=settings.flask_port,
        debug=settings.flask_debug,
    )
