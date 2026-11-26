"""One screening: validate -> [optional AI suitability check] -> infer -> persist metadata -> cache a preview.

Uploaded images are never written to disk or to the database. The database stores the
SHA-256 of the uploaded bytes and the classification metadata; a downscaled preview stays
in process memory for IMAGE_CACHE_TTL seconds so the result page and PDF can show it.

The image suitability check runs automatically whenever it is configured. If it finds the image
clearly unrelated (for example a car or food), the trained classifier is NOT run and no class or
confidence is produced; the attempt is stored as a non-completed record. Every other outcome, and
any failure of the check, continues to the unchanged trained classifier; the outcome is logged.
"""
import hashlib
import logging
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone

from services.image_service import preview_jpeg, validate_image_bytes, validate_upload
from services.model_service import MODES
from services.image_relevance_service import display_reason
from services.openai_service import AIServiceError
from utils.errors import ScreeningError

logger = logging.getLogger(__name__)

# Suitability outcome -> user-facing catalog entry. "accepted" continues to the classifier.
SUITABILITY_ERRORS = {"irrelevant": "image_not_relevant", "poor_quality": "image_poor_quality",
                      "uncertain": "suitability_uncertain", "no_clear_screening_target": "no_screening_target"}
# Outcomes that stop a screening before the trained model runs: only clearly unrelated images.
BLOCKING_STATUSES = {"irrelevant"}
# Skin is visible but no affected area: the six-class model would force a class, so it is not run.
# The user gets a normal "No Condition Identified" result page (no warning, nothing to confirm).
NO_TARGET_STATUSES = {"no_clear_screening_target"}
# The model's short reason is shown only where it helps the user fix the photograph.
SHOW_REASON = {"irrelevant", "poor_quality"}


@dataclass(frozen=True)
class AICheckRequest:
    """Whether the external image check applies to this screening."""
    requested: bool = False    # True whenever the check is configured (automatic)
    override: bool = False     # explicit "continue with local screening" after a failed/inconclusive check
    client_key: str | None = None  # rate-limit key (never stored)


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class ScreeningService:
    def __init__(self, manager, logs, image_cache, suitability=None):
        self.manager, self.logs, self.image_cache = manager, logs, image_cache
        self.suitability = suitability  # ImageRelevanceService, optional

    def _new_record(self, strategy=None):
        mode = strategy if strategy in MODES else self.manager.active_strategy
        return {"request_id": str(uuid.uuid4()), "created_at": utc_now(), "deployment_mode": mode}

    def _save(self, record, result=None):
        try:
            self.logs.save(record, result)
        except (sqlite3.Error, OSError) as exc:
            logger.exception("Screening database write failed")
            raise ScreeningError("database_error") from exc

    def error_record(self, code):
        """Persist a rejected attempt that never reached validation (e.g. HTTP 413)."""
        record = self._new_record()
        record.update(status="error", error_code=code, error_message=ScreeningError(code).info.message)
        self._save(record)
        return record

    def _check_suitability(self, record, upload, ai_check):
        """Run the suitability check; raise ScreeningError for clearly unrelated images."""
        if ai_check is None:
            return  # callers that predate the AI features: original behaviour, columns stay NULL
        record["ai_check_consent"] = int(bool(ai_check.requested))
        if ai_check.override:
            record["ai_check_status"] = "user_override"
            return
        if not ai_check.requested:
            record["ai_check_status"] = "not_requested"
            return
        try:
            if self.suitability is None:
                raise AIServiceError("not_configured")
            outcome = self.suitability.check(upload.image, ai_check.client_key)
        except Exception as exc:
            # The check is a convenience filter: if it cannot run, screening continues with the
            # trained model exactly as the original local-only system would. The outcome is logged.
            category = exc.category if isinstance(exc, AIServiceError) else "api_error"
            if not isinstance(exc, AIServiceError):
                logger.exception("Image suitability check failed unexpectedly")
            record.update(ai_check_status="unavailable", ai_check_error=category)
            logger.warning("Screening %s suitability check unavailable (%s); continuing with local screening",
                           record["request_id"], category)
            return
        record.update(ai_check_status=outcome.status, ai_check_ms=outcome.duration_ms)
        logger.info("Screening %s suitability check: %s in %.0f ms", record["request_id"], outcome.status,
                    outcome.duration_ms)
        # Clearly unrelated images are stopped with a message; "no clear area" is handled by _screen.
        # Poor quality and uncertain go to the trained model without interrupting the user (logged).
        if outcome.status in BLOCKING_STATUSES:
            raise ScreeningError(SUITABILITY_ERRORS[outcome.status],
                                 detail=display_reason(outcome.reason) if outcome.status in SHOW_REASON else "")

    def _screen(self, validate, strategy=None, ai_check=None):
        record = self._new_record(strategy)
        try:
            upload = validate()
            record.update(input_width=upload.width, input_height=upload.height,
                          input_format=upload.format, file_size_bytes=upload.size_bytes,
                          image_sha256=hashlib.sha256(upload.data).hexdigest())
            self._check_suitability(record, upload, ai_check)
            if record.get("ai_check_status") in NO_TARGET_STATUSES:
                return self._no_target(record, upload), None
            result = self.manager.predict(upload.image, strategy)
        except ScreeningError as exc:
            # Sanitized catalog message only; technical detail is in the application log.
            record.update(status="error", error_code=exc.code, error_message=exc.info.message)
            self._save(record)
            logger.warning("Screening %s rejected: %s", record["request_id"], exc.code)
            raise
        record["status"] = "success"
        self._save(record, result)
        try:
            self.image_cache.put(record["request_id"], preview_jpeg(upload.image))
        except Exception:  # the preview is optional; never fail a stored screening over it
            logger.exception("Result preview could not be cached")
        logger.info("Screening %s completed [%s]: %s (%.4f) in %.2f ms", record["request_id"],
                    result["deployment_mode"], result["final"]["internal_class"], result["final"]["confidence"], result["latency_ms"])
        return record["request_id"], result

    def _no_target(self, record, upload):
        """Store a 'no condition identified' outcome: the trained model is not run, so there is no
        class and no confidence. Kept as a non-success row because the existing schema only allows
        success/error; the result page shows it as a normal outcome, not as an error."""
        record.update(status="error", error_code="no_screening_target",
                      error_message=ScreeningError("no_screening_target").info.message)
        self._save(record)
        try:
            self.image_cache.put(record["request_id"], preview_jpeg(upload.image))
        except Exception:
            logger.exception("Result preview could not be cached")
        logger.info("Screening %s: no affected area identified by the image check; model not run",
                    record["request_id"])
        return record["request_id"]

    def run(self, file, strategy=None, ai_check=None):
        """Screen a multipart upload; returns the request ID of the stored record.

        `strategy` is None for the active (metadata) strategy, or "flat" / "two_stage".
        `ai_check` is the user's AICheckRequest for the optional suitability check."""
        return self._screen(lambda: validate_upload(file), strategy, ai_check)[0]

    def screen_image(self, image_bytes, strategy=None):
        """Public entry point for raw bytes; returns the normalized result with its request ID."""
        request_id, result = self._screen(lambda: validate_image_bytes(image_bytes), strategy)
        return {"request_id": request_id, **(result or {})}
