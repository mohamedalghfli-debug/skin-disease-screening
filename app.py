"""Flask entry point. Run with `python app.py` (or `flask --app app:create_app run`)."""
import io
import logging
import sqlite3
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path

from flask import Flask, Request, request

import config
from routes import register_blueprints
from services.chat_service import ChatService
from services.image_cache import ResultImageCache
from services.image_relevance_service import ImageRelevanceService
from services.log_service import LogService
from services.model_service import ModelManager
from services.openai_service import OpenAIService
from services.result_explanation_service import ResultExplanationService
from services.screening_service import ScreeningService


class InMemoryRequest(Request):
    """Keep multipart uploads in memory; Werkzeug would otherwise spool large files to disk."""

    def _get_file_stream(self, total_content_length, content_type, filename=None, content_length=None):
        return io.BytesIO()


def configure_logging(log_path):
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    if not any(isinstance(h, RotatingFileHandler) and h.baseFilename == str(log_path.resolve())
               for h in root.handlers):
        handler = RotatingFileHandler(log_path, maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        root.addHandler(handler)
    root.setLevel(logging.INFO)


def create_app(test_config=None, model_manager=None, openai_client=None):
    app = Flask(__name__)
    app.config.from_object(config)
    if test_config:
        app.config.update(test_config)
    app.request_class = InMemoryRequest
    configure_logging(app.config["LOG_PATH"])
    app.logger.info("Starting %s", config.APP_NAME)

    logs = LogService(app.config["DATABASE_PATH"])
    try:
        logs.initialize()
    except (sqlite3.Error, OSError):
        app.logger.exception("Database initialization failed")

    manager = model_manager if model_manager is not None else ModelManager(app.config["DEPLOYMENT_BUNDLE_DIR"])
    manager.initialize()
    cache = ResultImageCache(app.config["IMAGE_CACHE_TTL"], app.config["IMAGE_CACHE_MAX_ITEMS"])
    # Optional AI features: one shared OpenAI gateway; all of them are inactive without an API key.
    ai = OpenAIService(app.config, client=openai_client)
    relevance = ImageRelevanceService(ai, app.config)
    app.extensions.update(model_manager=manager, screening_logs=logs, image_cache=cache,
                          screening_service=ScreeningService(manager, logs, cache, suitability=relevance),
                          openai_service=ai, image_relevance_service=relevance,
                          result_explanation_service=ResultExplanationService(ai, logs, manager, app.config),
                          chat_service=ChatService(ai, logs, manager, app.config))
    register_blueprints(app)

    @app.context_processor
    def template_globals():
        runtime = manager.get_model_status()
        return dict(app_name=config.APP_NAME, project_title=config.PROJECT_TITLE, runtime=runtime,
                    labels=dict(zip(runtime["supported_classes"], runtime["labels"])),
                    disclaimer=config.DISCLAIMER, history_enabled=app.config["ENABLE_HISTORY_PAGE"],
                    allowed_extensions=config.ALLOWED_EXTENSIONS, max_image_bytes=config.MAX_IMAGE_BYTES,
                    image_cache_minutes=app.config["IMAGE_CACHE_TTL"] // 60)

    @app.template_filter("pct")
    def pct(value):
        return "Not available" if value is None else f"{value * 100:.2f}%"

    @app.template_filter("timestamp")
    def timestamp(value):
        return datetime.fromisoformat(value).strftime("%d %b %Y, %H:%M:%S UTC")

    @app.template_filter("mode_label")
    def mode_label(value):
        return {"flat": "Flat", "two_stage": "Two-Stage"}.get(value, "Unavailable")

    @app.after_request
    def security_headers(response):
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "SAMEORIGIN"
        response.headers["Referrer-Policy"] = "no-referrer"
        if request.endpoint not in ("static", "main.research_figure"):
            response.headers["Cache-Control"] = "no-store"
        return response

    app.logger.info("Application ready: model=%s metadata=%s database=%s ai_features=%s",
                    manager.status, manager.metadata_status, logs.health(), ai.status())
    return app


if __name__ == "__main__":
    import os
    # Hide TensorFlow's informational C++ start-up messages (warnings and errors still show).
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "1")
    # Mirror log messages (including the "Running on http://..." line) to the console.
    console = logging.StreamHandler()
    console.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
    logging.getLogger().addHandler(console)
    # .env is already read by config.py, so Flask's own (python-dotenv) loader is not needed.
    create_app().run(host=config.HOST, port=config.PORT, debug=False, load_dotenv=False)
