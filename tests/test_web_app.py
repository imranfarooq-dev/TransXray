from types import SimpleNamespace

from src.web_app import WebApp


def fake_upload(data, name):
    return SimpleNamespace(getvalue=lambda: data, name=name)


def test_read_upload_accepts_valid_png(png_bytes):
    image, error = WebApp.read_upload(fake_upload(png_bytes, "scan.png"))
    assert error is None
    assert image.mode == "RGB"


def test_read_upload_reports_corrupted_file_instead_of_raising():
    image, error = WebApp.read_upload(fake_upload(b"\x89PNG broken", "scan.png"))
    assert image is None
    assert error == "Image could not be read."


def test_read_upload_rejects_wrong_extension(png_bytes):
    image, error = WebApp.read_upload(fake_upload(png_bytes, "scan.bmp"))
    assert image is None
    assert error == "Unsupported file type."
