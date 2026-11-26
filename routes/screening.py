"""Screening, stored results, PDF export and history. Business logic lives in services."""
import logging
from datetime import date
from io import BytesIO

from flask import Blueprint, abort, current_app, redirect, render_template, request, send_file, session, url_for

from services.pdf_service import generate_report
from services.screening_service import AICheckRequest
from utils.errors import ScreeningError

bp = Blueprint("screening", __name__)
logger = logging.getLogger(__name__)


def logs():
    return current_app.extensions["screening_logs"]


def image_cache():
    return current_app.extensions["image_cache"]


def stored_record(request_id):
    # With shared history disabled, only the browser session that created a record may open it.
    if not current_app.config["ENABLE_HISTORY_PAGE"] and request_id not in session.get("screening_ids", []):
        abort(404)
    record = logs().get(request_id)
    if record is None:
        abort(404)
    return record


@bp.route("/screening", methods=["GET", "POST"])
def screening():
    if request.method == "GET":
        return render_template("pages/screening.html", title="Visual Screening")
    # The image suitability check runs automatically whenever it is configured (disclosed on the
    # screening page). "ai_override" is the user's explicit choice to continue with local-only
    # screening after an inconclusive or unavailable check.
    ai_check = AICheckRequest(requested=current_app.extensions["image_relevance_service"].available(),
                              override=request.form.get("ai_override") == "1",
                              client_key=request.remote_addr)
    request_id = current_app.extensions["screening_service"].run(
        request.files.get(current_app.config["UPLOAD_FIELD_NAME"]),
        request.form.get("strategy") or None,  # empty = active strategy from metadata
        ai_check)
    session["screening_ids"] = [*session.get("screening_ids", [])[-19:], request_id]
    return redirect(url_for("screening.result", request_id=request_id), code=303)


@bp.get("/result/<uuid:request_id>")
def result(request_id):
    record = stored_record(str(request_id))
    has_image = image_cache().get(record["request_id"]) is not None  # only screened images are cached
    return render_template("pages/result.html", title="Screening Report", record=record,
                           result=record["result"], has_image=has_image)


@bp.get("/result/<uuid:request_id>/image")
def result_image(request_id):
    record = stored_record(str(request_id))
    data = image_cache().get(record["request_id"])
    if data is None:
        abort(404)
    return send_file(BytesIO(data), mimetype="image/jpeg")


@bp.get("/result/<uuid:request_id>/pdf")
def pdf(request_id):
    record = stored_record(str(request_id))
    if record["status"] != "success" or not record["result"]:
        abort(404)
    try:
        stream = generate_report(record, image_cache().get(record["request_id"]))
    except Exception as exc:
        logger.exception("PDF generation failed for %s", record["request_id"])
        raise ScreeningError("pdf_error") from exc
    return send_file(stream, mimetype="application/pdf", as_attachment=True,
                     download_name=f"screening_report_{record['request_id']}.pdf")


@bp.get("/history")
def history():
    if not current_app.config["ENABLE_HISTORY_PAGE"]:
        abort(404)
    page = max(1, request.args.get("page", 1, type=int))
    filters = {key: request.args.get(key, "") for key in ("status", "final_class", "date", "deployment_mode")}
    if filters["status"] not in ("", "success", "error"):
        filters["status"] = ""
    if filters["deployment_mode"] not in ("", "flat", "two_stage"):
        filters["deployment_mode"] = ""
    if filters["date"]:
        try:
            date.fromisoformat(filters["date"])
        except ValueError:
            filters["date"] = ""
    size = current_app.config["HISTORY_PAGE_SIZE"]
    records, count = logs().list(page=page, page_size=size, **filters)
    return render_template("pages/history.html", title="Screening History", records=records, count=count,
                           page_number=page, pages=max(1, -(-count // size)), filters=filters)
