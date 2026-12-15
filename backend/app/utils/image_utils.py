"""Image decoding, validation, and encoding helpers."""
import base64
import io
from typing import Tuple
import numpy as np
from PIL import Image, UnidentifiedImageError

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp", "bmp"}


def validate_image_bytes(raw_bytes: bytes) -> Image.Image:
    """Validate non-empty image bytes and return an RGB PIL Image."""
    if not raw_bytes:
        raise ValueError("Empty image payload provided.")
    try:
        img = Image.open(io.BytesIO(raw_bytes))
        img.verify()
        img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        if img.width < 16 or img.height < 16:
            raise ValueError(f"Image dimensions ({img.width}x{img.height}) are too small.")
        return img
    except UnidentifiedImageError as exc:
        raise ValueError("Unsupported or corrupted image file.") from exc


def decode_base64_image(data_url: str) -> Image.Image:
    """Decode base64 data URL or raw base64 string into an RGB PIL Image."""
    if not data_url or not isinstance(data_url, str):
        raise ValueError("Invalid base64 image string.")
    payload = data_url.split(",", 1)[1] if "," in data_url else data_url
    try:
        raw = base64.b64decode(payload, validate=True)
    except Exception as exc:
        raise ValueError("Malformed base64 image payload.") from exc
    return validate_image_bytes(raw)


def encode_rgb_to_base64(rgb_array: np.ndarray, fmt: str = "PNG") -> str:
    """Convert an HxWx3 uint8 RGB array into a data URL."""
    img = Image.fromarray(rgb_array.astype(np.uint8))
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/{fmt.lower()};base64,{b64}"


def allowed_filename(filename: str) -> bool:
    """Check whether filename has an allowed image extension."""
    if not filename or "." not in filename:
        return True  # allow blob uploads without extension
    ext = filename.rsplit(".", 1)[-1].lower()
    return ext in ALLOWED_EXTENSIONS


def image_to_size_tuple(img: Image.Image) -> Tuple[int, int]:
    return (img.width, img.height)
