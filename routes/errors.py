import logging
import sqlite3
from flask import Blueprint, current_app, render_template, request
from werkzeug.exceptions import HTTPException
from utils.errors import ERRORS, ScreeningError
bp = Blueprint("errors", __name__)
logger = logging.getLogger(__name__)

def render_error(code, detail=""):
    info = ERRORS[code]
    return render_template("errors/error.html", title=info.title, error=info, detail=detail), info.status

@bp.app_errorhandler(ScreeningError)
def screening_error(exc):
    return render_error(exc.code, getattr(exc, "detail", ""))

@bp.app_errorhandler(sqlite3.Error)
def database_error(exc):
    logger.exception("Database operation failed")
    return render_error("database_error")

@bp.app_errorhandler(HTTPException)
def http_error(exc):
    if exc.code == 413 and request.method == "POST" and request.path == "/screening":
        try:
            current_app.extensions["screening_service"].error_record("too_large")
        except ScreeningError:
            logger.exception("Could not record oversized request")
    code = {404:"not_found", 405:"method_not_allowed", 413:"too_large", 503:"model_unavailable"}.get(exc.code, "server_error")
    return render_error(code)

@bp.app_errorhandler(Exception)
def unexpected_error(exc):
    logger.exception("Unhandled application error")
    return render_error("server_error")
