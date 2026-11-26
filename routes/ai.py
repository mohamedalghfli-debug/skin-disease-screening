"""JSON API for the optional AI features: result explanation and the educational assistant.

* Every POST requires a per-session CSRF token (X-CSRF-Token header) and a JSON body.
* Result-specific calls use the same access rule as the result page: with shared history
  disabled, only the browser session that created a screening may use it.
* Results are always read from SQLite; class, confidence or model values sent by the browser
  are ignored.
* Errors are short, user-safe JSON messages; technical detail stays in the server log.
"""
import hmac
import logging
import secrets
import sqlite3
import uuid

from flask import Blueprint, current_app, jsonify, request, session
from werkzeug.exceptions import HTTPException

from services.openai_service import AIServiceError
from services.result_explanation_service import is_normal_skin

bp = Blueprint("ai", __name__, url_prefix="/api")
logger = logging.getLogger(__name__)

STATUS_FOR_CATEGORY = {"disabled": 503, "not_configured": 503, "rate_limited": 429, "timeout": 504,
                       "quota": 503, "connection": 503, "auth": 503, "refused": 422,
                       "invalid_response": 502, "api_error": 502}
MESSAGES = {
    "bad_request": "The request could not be read. Please refresh the page and try again.",
    "csrf": "Your session has expired. Please refresh the page and try again.",
    "invalid_request_id": "That screening reference is not valid.",
    "result_not_found": "That screening result could not be found.",
    "no_result": "This screening has no completed classification to explain.",
    "empty_message": "Please type a question first.",
    "message_too_long": "Please shorten your question to {limit} characters or fewer.",
    "server_error": "Something went wrong. Please try again in a moment.",
    "database_error": "Records are temporarily unavailable. Please try again later.",
}


def ai_extensions():
    return current_app.extensions


def error(code, status, **fmt):
    return jsonify(ok=False, error=code, message=MESSAGES[code].format(**fmt)), status


def ai_error(exc: AIServiceError):
    return jsonify(ok=False, error=exc.category, message=exc.message), STATUS_FOR_CATEGORY.get(exc.category, 502)


# ------------------------------------------------------------------ CSRF and identity
def csrf_token():
    if "ai_csrf" not in session:
        session["ai_csrf"] = secrets.token_urlsafe(32)
    return session["ai_csrf"]


def chat_id():
    if "ai_chat_id" not in session:
        session["ai_chat_id"] = secrets.token_urlsafe(18)
    return session["ai_chat_id"]


def client_key():
    # Rate-limit key: the client address (kept in memory only, never stored).
    return request.remote_addr or "unknown"


@bp.before_request
def protect():
    if request.method == "POST":
        expected = session.get("ai_csrf")
        sent = request.headers.get("X-CSRF-Token", "")
        if not expected or not hmac.compare_digest(str(expected), sent):
            return error("csrf", 403)
        if not request.is_json:
            return error("bad_request", 400)
    return None


@bp.app_context_processor
def ai_template_globals():
    ai = current_app.extensions.get("openai_service")
    features = ai.status() if ai else {"vision": False, "explanations": False, "chat": False}
    return dict(ai_features=features, csrf_token=csrf_token)


# ------------------------------------------------------------------ helpers
def payload():
    data = request.get_json(silent=True)
    return data if isinstance(data, dict) else None


def accessible_record(raw_id, allow_normal_skin=False):
    """Return (record, None) or (None, error response). Mirrors routes.screening.stored_record.

    `allow_normal_skin` also accepts the "Skin Appears Normal" outcome (no model result)."""
    if raw_id is None:
        return None, None
    if not isinstance(raw_id, str):
        return None, error("invalid_request_id", 400)
    try:
        request_id = str(uuid.UUID(raw_id))
    except ValueError:
        return None, error("invalid_request_id", 400)
    if not current_app.config["ENABLE_HISTORY_PAGE"] and request_id not in session.get("screening_ids", []):
        return None, error("result_not_found", 404)
    record = current_app.extensions["screening_logs"].get(request_id)
    if record is None:
        return None, error("result_not_found", 404)
    if record["status"] != "success" or not record["result"]:
        if not (allow_normal_skin and is_normal_skin(record)):
            return None, error("no_result", 409)
    return record, None


# ------------------------------------------------------------------ result explanation
@bp.post("/explain-result")
def explain_result():
    data = payload()
    if data is None or "request_id" not in data:
        return error("bad_request", 400)
    record, failure = accessible_record(data["request_id"], allow_normal_skin=True)
    if failure:
        return failure
    service = current_app.extensions["result_explanation_service"]
    try:
        explanation, cached = service.explain(record, client_key())
    except AIServiceError as exc:
        current_app.extensions["screening_logs"].log_ai_event("explanation", exc.category, None,
                                                              record["request_id"])
        return ai_error(exc)
    return jsonify(ok=True, cached=cached, explanation=explanation)


# ------------------------------------------------------------------ educational assistant
@bp.post("/chat")
def chat():
    data = payload()
    if data is None or not isinstance(data.get("message"), str):
        return error("bad_request", 400)
    message = data["message"].strip()
    limit = current_app.config["AI_CHAT_MAX_MESSAGE_CHARS"]
    if not message:
        return error("empty_message", 400)
    if len(message) > limit:
        return error("message_too_long", 413, limit=limit)
    record, failure = accessible_record(data.get("request_id") or None)
    if failure:
        return failure
    try:
        answer = current_app.extensions["chat_service"].reply(chat_id(), message, record, client_key())
    except AIServiceError as exc:
        return ai_error(exc)
    return jsonify(ok=True, reply=answer)


@bp.get("/chat/history")
def chat_history():
    record, failure = accessible_record(request.args.get("request_id") or None)
    if failure:
        return failure
    if "ai_chat_id" not in session:
        return jsonify(ok=True, messages=[])
    return jsonify(ok=True, messages=current_app.extensions["chat_service"].history(
        session["ai_chat_id"], record["request_id"] if record else None))


@bp.post("/chat/clear")
def chat_clear():
    data = payload()
    if data is None:
        return error("bad_request", 400)
    record, failure = accessible_record(data.get("request_id") or None)
    if failure:
        return failure
    if "ai_chat_id" in session:
        current_app.extensions["chat_service"].clear(session["ai_chat_id"], record["request_id"] if record else None)
    return jsonify(ok=True)


# ------------------------------------------------------------------ JSON errors for this API only
@bp.errorhandler(sqlite3.Error)
def api_database_error(exc):
    logger.exception("AI API database operation failed")
    return error("database_error", 503)


@bp.errorhandler(HTTPException)
def api_http_error(exc):
    return jsonify(ok=False, error="http_error", message=MESSAGES["bad_request"]), exc.code


@bp.errorhandler(Exception)
def api_unexpected_error(exc):
    logger.exception("AI API request failed")
    return error("server_error", 500)
