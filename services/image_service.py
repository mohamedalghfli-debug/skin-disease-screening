"""Image validation and model-input preparation. Everything happens in memory.

Pipeline: bytes -> Pillow verify -> decode -> EXIF orientation -> RGB -> resize to the
metadata input size -> float32 batch. Values stay in the raw 0-255 range because every
exported model contains its own architecture-specific `Preprocess` layer (notebook cell 53);
scaling here would preprocess twice. The resize matches the notebook's training decoder
(cell 37: tf.image.resize, bilinear).
"""
from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

import config
from utils.errors import ScreeningError

# Pillow's own decompression-bomb guard uses the same ceiling as our explicit check.
Image.MAX_IMAGE_PIXELS = config.MAX_IMAGE_PIXELS

# MIME types clients send when they do not know the type; the content is still decoded.
_GENERIC_MIME_TYPES = frozenset({"", "application/octet-stream"})


@dataclass(frozen=True)
class UploadedImage:
    data: bytes          # original bytes: hashed, never persisted
    image: Image.Image   # decoded, EXIF-corrected, RGB
    format: str          # Pillow format name, e.g. "JPEG"
    width: int
    height: int
    size_bytes: int


def file_extension(filename: str) -> str:
    return filename.rsplit(".", 1)[-1].lower() if "." in filename else ""


def validate_upload(file) -> UploadedImage:
    """Validate a multipart upload (werkzeug FileStorage) or raise ScreeningError."""
    if file is None or not (file.filename or "").strip():
        raise ScreeningError("no_image")
    if file_extension(file.filename) not in config.ALLOWED_EXTENSIONS:
        raise ScreeningError("unsupported_format")
    declared = (file.mimetype or "").lower()
    if declared not in _GENERIC_MIME_TYPES and not declared.startswith("image/"):
        raise ScreeningError("unsupported_format")
    return validate_image_bytes(file.stream.read(config.MAX_IMAGE_BYTES + 1))


def validate_image_bytes(data: bytes) -> UploadedImage:
    """Validate raw image bytes by content (size, format, structure, dimensions)."""
    if not data:
        raise ScreeningError("corrupted_image")
    if len(data) > config.MAX_IMAGE_BYTES:
        raise ScreeningError("too_large")

    # Pass 1: identify the format and verify the file structure without decoding pixels.
    try:
        with Image.open(BytesIO(data)) as probe:
            image_format = probe.format
            width, height = probe.size
            if width * height > config.MAX_IMAGE_PIXELS:
                raise ScreeningError("resolution_too_large")
            probe.verify()
    except ScreeningError:
        raise
    except Image.DecompressionBombError as exc:
        raise ScreeningError("resolution_too_large") from exc
    except UnidentifiedImageError as exc:
        raise ScreeningError("invalid_image") from exc
    except Exception as exc:  # any decoder failure means a damaged file
        raise ScreeningError("corrupted_image") from exc

    if image_format not in config.ALLOWED_IMAGE_FORMATS:
        raise ScreeningError("unsupported_format")
    if min(width, height) < config.MIN_IMAGE_SIDE:
        raise ScreeningError("image_too_small")

    # Pass 2: decode pixels (verify() leaves the probe unusable), first frame only.
    try:
        with Image.open(BytesIO(data)) as decoded:
            decoded.seek(0)
            decoded.load()
            image = to_rgb(ImageOps.exif_transpose(decoded))
    except Exception as exc:
        raise ScreeningError("corrupted_image") from exc

    return UploadedImage(data=data, image=image, format=image_format,
                         width=image.width, height=image.height, size_bytes=len(data))


def to_rgb(image: Image.Image) -> Image.Image:
    """Three-channel RGB, matching tf.io.decode_image(channels=3) used in training."""
    return image if image.mode == "RGB" else image.convert("RGB")


def prepare_image_array(image: Image.Image, target_size) -> np.ndarray:
    """Return a (1, H, W, 3) float32 batch of raw 0-255 values at the metadata input size."""
    import tensorflow as tf

    pixels = np.asarray(to_rgb(image), dtype=np.float32)
    resized = tf.image.resize(pixels, tuple(target_size), method="bilinear")
    return resized.numpy()[None, ...]


def preview_jpeg(image: Image.Image, max_side: int = 1024) -> bytes:
    """Downscaled JPEG used only by the short-lived in-memory result cache."""
    preview = to_rgb(image).copy()
    preview.thumbnail((max_side, max_side))
    stream = BytesIO()
    preview.save(stream, format="JPEG", quality=88)
    return stream.getvalue()
