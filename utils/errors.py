"""User-facing error catalog shared by validation, the screening route and HTTP error handlers."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ErrorInfo:
    status: int
    title: str
    message: str
    icon: str
    retry: bool = True  # offer "Try Again" (back to the uploader)
    suitability: str = ""  # set for optional AI image suitability outcomes (not medical findings)


ERRORS: dict[str, ErrorInfo] = {
    "model_unavailable": ErrorInfo(503, "Screening Temporarily Unavailable", "The trained model could not be initialized. Please try again after the service has been restored.", "alert"),
    "invalid_strategy": ErrorInfo(400, "Unknown Screening Strategy", "Please choose one of the available screening strategies and try again.", "alert"),
    "strategy_unavailable": ErrorInfo(503, "Strategy Temporarily Unavailable", "The selected screening strategy could not be loaded. Please use the active strategy or try again later.", "alert"),
    "database_error": ErrorInfo(503, "Records Temporarily Unavailable", "The screening record could not be saved or retrieved. Please try again later.", "alert"),
    "pdf_error": ErrorInfo(500, "Report Export Unavailable", "The PDF could not be generated. Your stored screening record is still available.", "alert"),
    "no_image": ErrorInfo(
        400,
        "No Image Selected",
        "Please choose an image of the affected area before starting the screening.",
        "image",
    ),
    "unsupported_format": ErrorInfo(
        415,
        "Unsupported File Format",
        "Please upload a JPG, JPEG, PNG or WEBP image.",
        "file_x",
    ),
    "too_large": ErrorInfo(
        413,
        "Image Too Large",
        "The selected image exceeds the 8 MB limit. Please choose a smaller image and try again.",
        "maximize",
    ),
    "resolution_too_large": ErrorInfo(
        413,
        "Image Too Large",
        "The image resolution is too high to process. Please use a smaller or resized image.",
        "maximize",
    ),
    "image_too_small": ErrorInfo(
        400,
        "Image Too Small",
        "The image dimensions are too small to analyze. Please choose a larger, clearer image.",
        "image",
    ),
    "corrupted_image": ErrorInfo(
        400,
        "Corrupted Image",
        "The selected file appears to be damaged or incomplete. Please choose another image.",
        "image_off",
    ),
    "invalid_image": ErrorInfo(
        400,
        "Unable to Process Image",
        "We couldn't process the selected image. Please choose a clear supported image and try again.",
        "image_off",
    ),
    "processing_error": ErrorInfo(
        500,
        "Processing Error",
        "Something went wrong while analyzing the image. Please try again in a moment.",
        "alert",
    ),
    # Optional AI image suitability check: the trained classifier was NOT run for these attempts.
    "image_not_relevant": ErrorInfo(
        422,
        "Image Not Suitable for Screening",
        "This image does not appear suitable for skin or burn screening. Please upload a clear photograph of the affected area.",
        "image_off",
        suitability="irrelevant",
    ),
    "image_poor_quality": ErrorInfo(
        422,
        "Image Quality Too Low",
        "This image is not clear enough to screen. Please upload a sharper, well-lit photograph with the affected area in frame.",
        "image",
        suitability="poor_quality",
    ),
    "suitability_uncertain": ErrorInfo(
        422,
        "Suitability Could Not Be Confirmed",
        "We could not reliably determine whether this image is suitable for the supported screening categories.",
        "image",
        suitability="uncertain",
    ),
    "no_screening_target": ErrorInfo(
        422,
        "No Clear Screening Area",
        "No burn, wound or supported skin condition was found in this photograph. No treatment appears to be needed based on this image.",
        "image",
        suitability="no_clear_screening_target",
    ),
    "suitability_unavailable": ErrorInfo(
        503,
        "Image Suitability Check Unavailable",
        "AI image suitability checking is currently unavailable. You can retry or choose to continue with the original local screening system.",
        "alert",
        suitability="unavailable",
    ),
    "not_found": ErrorInfo(
        404,
        "Page Not Found",
        "The page you are looking for does not exist or may have been moved.",
        "search_x",
        retry=False,
    ),
    "method_not_allowed": ErrorInfo(
        405,
        "Action Not Available",
        "This address can't be used that way. Please start again from the home page.",
        "alert",
        retry=False,
    ),
    "server_error": ErrorInfo(
        500,
        "Something Went Wrong",
        "An unexpected error occurred. Please try again in a moment.",
        "alert",
        retry=False,
    ),
}


class ScreeningError(Exception):
    """An error with a user-safe message from ERRORS; internals stay in the server log."""

    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(code)
        self.code = code
        self.detail = detail  # optional, already user-safe extra context (escaped when rendered)

    @property
    def info(self) -> ErrorInfo:
        return ERRORS[self.code]
