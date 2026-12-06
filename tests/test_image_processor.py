import pytest
import torch

from src.image_processor import IMAGENET_MEAN, IMAGENET_STD, ImageProcessor, ImageValidationError
from tests.conftest import encode


@pytest.fixture
def processor():
    return ImageProcessor()


def test_loads_png_as_rgb(processor, png_bytes):
    image = processor.load_image(png_bytes, "scan.png")
    assert image.mode == "RGB"
    assert image.size == (260, 300)


def test_loads_jpeg(processor, xray_image):
    image = processor.load_image(encode(xray_image, "JPEG"), "scan.JPEG")
    assert image.mode == "RGB"


@pytest.mark.parametrize("filename", ["scan.bmp", "scan.gif", "scan", None])
def test_rejects_unsupported_extension(processor, png_bytes, filename):
    with pytest.raises(ImageValidationError, match="Unsupported file type") as exc:
        processor.load_image(png_bytes, filename)
    assert exc.value.status_code == 415


def test_rejects_disguised_format(processor, xray_image):
    with pytest.raises(ImageValidationError, match="Unsupported file type"):
        processor.load_image(encode(xray_image, "BMP"), "scan.png")


def test_rejects_large_file(png_bytes):
    processor = ImageProcessor(max_size_mb=0)
    with pytest.raises(ImageValidationError, match="File too large") as exc:
        processor.load_image(png_bytes, "scan.png")
    assert exc.value.status_code == 413


def test_rejects_corrupted_file(processor, png_bytes):
    with pytest.raises(ImageValidationError, match="could not be read"):
        processor.load_image(png_bytes[:100], "scan.png")


def test_preprocess_shape_and_normalisation(processor):
    from PIL import Image

    white = Image.new("RGB", (500, 400), (255, 255, 255))
    tensor = processor.preprocess(white)
    assert tensor.shape == (1, 3, 224, 224)
    assert tensor.dtype == torch.float32
    expected = torch.tensor((1 - IMAGENET_MEAN) / IMAGENET_STD)
    assert torch.allclose(tensor[0, :, 0, 0], expected, atol=1e-5)


def test_thumbnail_keeps_aspect_ratio(processor, png_bytes):
    image = processor.load_image(png_bytes, "scan.png")
    thumb = processor.get_thumbnail(image, max_px=100)
    assert max(thumb.size) == 100
    assert image.size == (260, 300)
