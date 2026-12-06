import io

import numpy as np
import pytest
import torch
from PIL import Image

from src.model_wrapper import build_model


def encode(image, fmt):
    buffer = io.BytesIO()
    image.save(buffer, format=fmt)
    return buffer.getvalue()


@pytest.fixture(scope="session")
def xray_image():
    rng = np.random.default_rng(0)
    return Image.fromarray(rng.integers(0, 255, (300, 260), dtype=np.uint8), mode="L")


@pytest.fixture(scope="session")
def png_bytes(xray_image):
    return encode(xray_image, "PNG")


@pytest.fixture(scope="session")
def weights_dir(tmp_path_factory):
    """Random-init ResNet50 weights only, so the other two models exercise the missing-weights path."""
    directory = tmp_path_factory.mktemp("models")
    torch.manual_seed(0)
    torch.save(build_model("ResNet50").state_dict(), directory / "resnet50.pth")
    return directory
