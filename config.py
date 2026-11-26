"""Central application configuration.

Values can be overridden with environment variables. Model facts (mode, classes, input
size, architectures, metrics) deliberately do not live here: deployment_bundle/metadata.json
is the single runtime authority for those.
"""
import os
import secrets
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


def _load_dotenv(path):
    """Read KEY=VALUE lines from an optional .env file without overriding real environment variables."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv(BASE_DIR / ".env")


def _flag(name, default):
    return os.getenv(name, default).strip().lower() in {"1", "true", "yes", "on"}


APP_NAME = "AI Visual Screening Assistant"
PROJECT_TITLE = ("Deep Learning-Powered Health Assistant for Rapid Diagnosis of Wounds, "
                 "Burns, and Skin Infections")

# Uploads: 8 MB request limit (Flask returns 413 above it) and the same per-file limit.
MAX_IMAGE_BYTES = MAX_CONTENT_LENGTH = 8 * 1024 * 1024
MAX_IMAGE_PIXELS = 50_000_000
MIN_IMAGE_SIDE = 16
ALLOWED_EXTENSIONS = ("jpg", "jpeg", "png", "webp")
ALLOWED_IMAGE_FORMATS = frozenset({"JPEG", "PNG", "WEBP"})
UPLOAD_FIELD_NAME = "image"

# Paths
DEPLOYMENT_BUNDLE_DIR = Path(os.getenv("DEPLOYMENT_BUNDLE_DIR", BASE_DIR / "deployment_bundle"))
DATABASE_PATH = Path(os.getenv("DATABASE_PATH", BASE_DIR / "data" / "screening_logs.db"))
LOG_PATH = Path(os.getenv("LOG_PATH", BASE_DIR / "logs" / "app.log"))

# Short-lived, process-memory-only copy of the uploaded image for the result page and PDF.
IMAGE_CACHE_TTL = int(os.getenv("IMAGE_CACHE_TTL", "1200"))  # seconds (20 minutes)
IMAGE_CACHE_MAX_ITEMS = int(os.getenv("IMAGE_CACHE_MAX_ITEMS", "32"))

# Shared screening history. Disable (or protect) it for any public deployment.
ENABLE_HISTORY_PAGE = _flag("ENABLE_HISTORY_PAGE", "true")
HISTORY_PAGE_SIZE = 20

SECRET_KEY = os.getenv("SECRET_KEY") or secrets.token_hex(32)
SESSION_COOKIE_SAMESITE = "Lax"

# ------------------------------------------------------------------ optional OpenAI features
# All three features are optional enhancements around the trained models. Without an API key
# (or with OPENAI_FEATURES_ENABLED=false) the application behaves exactly as the local-only system.
# The key is read from the environment (or a local, git-ignored .env file) and never sent to the browser.
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_VISION_MODEL = os.getenv("OPENAI_VISION_MODEL", "gpt-6.1-terra").strip()
OPENAI_TEXT_MODEL = os.getenv("OPENAI_TEXT_MODEL", "gpt-6.1-terra").strip()
OPENAI_REASONING_EFFORT = os.getenv("OPENAI_REASONING_EFFORT", "low").strip()  # blank = model default
OPENAI_VISION_DETAIL = os.getenv("OPENAI_VISION_DETAIL", "auto").strip()
OPENAI_FEATURES_ENABLED = _flag("OPENAI_FEATURES_ENABLED", "true")
OPENAI_VISION_ENABLED = _flag("OPENAI_VISION_ENABLED", "true")
OPENAI_EXPLANATIONS_ENABLED = _flag("OPENAI_EXPLANATIONS_ENABLED", "true")
OPENAI_CHAT_ENABLED = _flag("OPENAI_CHAT_ENABLED", "true")
OPENAI_TIMEOUT_SECONDS = float(os.getenv("OPENAI_TIMEOUT_SECONDS", "30"))
OPENAI_MAX_RETRIES = int(os.getenv("OPENAI_MAX_RETRIES", "2"))  # SDK retries transient errors with backoff
OPENAI_MAX_OUTPUT_TOKENS = int(os.getenv("OPENAI_MAX_OUTPUT_TOKENS", "1600"))

# Educational assistant limits (conversation is held in server memory only, never in the database).
AI_CHAT_MAX_MESSAGE_CHARS = int(os.getenv("AI_CHAT_MAX_MESSAGE_CHARS", "800"))
AI_CHAT_HISTORY_TURNS = int(os.getenv("AI_CHAT_HISTORY_TURNS", "6"))
AI_CHAT_TTL_SECONDS = int(os.getenv("AI_CHAT_TTL_SECONDS", "1800"))
# Cost control: per-client and whole-server ceilings for calls to the external service.
# Each screening uses two calls (automatic image check + automatic explanation).
AI_RATE_LIMIT_PER_MINUTE = int(os.getenv("AI_RATE_LIMIT_PER_MINUTE", "20"))
AI_RATE_LIMIT_PER_HOUR = int(os.getenv("AI_RATE_LIMIT_PER_HOUR", "150"))
AI_GLOBAL_LIMIT_PER_HOUR = int(os.getenv("AI_GLOBAL_LIMIT_PER_HOUR", "1000"))
HOST = os.getenv("HOST", "127.0.0.1")
PORT = int(os.getenv("PORT", "5000"))
DEBUG = False

DISCLAIMER = ("This system is intended for research and preliminary visual screening. "
              "Results should not be interpreted as a confirmed medical diagnosis. "
              "Image-based classification can be influenced by image quality, lighting, camera angle, "
              "skin tone, and conditions outside the supported classes.")
