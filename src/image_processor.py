"""Validation and preprocessing for uploaded chest X-ray images (FR-1)."""
import io
from pathlib import Path

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError

MAX_SIZE_MB = 10
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
SUPPORTED_FORMATS = {"JPEG", "PNG"}
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class ImageValidationError(ValueError):
    """An upload was rejected; `status_code` is the matching HTTP status (400, 413 or 415)."""

    def __init__(self, message, status_code):
        super().__init__(message)
        self.status_code = status_code


class ImageProcessor:
    """Checks uploads and turns them into the tensor all three models expect."""

    def __init__(self, target_size=(224, 224), max_size_mb=MAX_SIZE_MB):
        self.target_size = target_size
        self.max_bytes = max_size_mb * 1024 * 1024

    def load_image(self, data: bytes, filename: str) -> Image.Image:
        """Validate raw upload bytes and decode them. Raises ImageValidationError on bad input."""
        if Path(filename or "").suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ImageValidationError("Unsupported file type.", 415)
        if len(data) > self.max_bytes:
            raise ImageValidationError(f"File too large. Max {self.max_bytes // (1024 * 1024)} MB.", 413)
        try:
            image = Image.open(io.BytesIO(data))
            image.load()
        except (UnidentifiedImageError, OSError):
            raise ImageValidationError("Image could not be read.", 400)
        # The extension can lie; check what the bytes actually are.
        if image.format not in SUPPORTED_FORMATS:
            raise ImageValidationError("Unsupported file type.", 415)
        # Through grayscale first to match training; some X-rays are saved as colour JPEGs.
        return image.convert("L").convert("RGB")

    def preprocess(self, image: Image.Image) -> torch.Tensor:
        """Resize and normalise to a [1, 3, H, W] float32 tensor."""
        resized = image.resize(self.target_size, Image.BILINEAR)
        array = (np.asarray(resized, dtype=np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        return torch.from_numpy(array.transpose(2, 0, 1)).unsqueeze(0)

    @staticmethod
    def get_thumbnail(image: Image.Image, max_px: int = 400) -> Image.Image:
        """Copy scaled down so its longer side is at most `max_px`, keeping the aspect ratio."""
        thumb = image.copy()
        thumb.thumbnail((max_px, max_px))
        return thumb
