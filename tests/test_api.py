import io
import tempfile

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from imagesearch.api import create_app
from imagesearch.data import load_gallery
from imagesearch.index import Index


@pytest.fixture
def client(coco, embedder):
    items = load_gallery(coco)
    vectors = embedder.encode([Image.open(i.path) for i in items])
    index = Index(vectors, [i.image_id for i in items], "m", "w")
    return TestClient(create_app(embedder, index, {i.image_id: i.path for i in items}, max_bytes=5_000_000))


def png(size=(8, 8), colour=(250, 0, 0)):
    buffer = io.BytesIO()
    Image.new("RGB", size, colour).save(buffer, "PNG", compress_level=0)
    return buffer.getvalue()


def post(client, content, query=""):
    return client.post("/search" + query, files={"file": ("q.png", content, "image/png")})


def test_search_returns_k_sorted(client):
    results = post(client, png(), "?k=2").json()["results"]
    assert len(results) == 2 and results[0]["score"] >= results[1]["score"]
    assert results[0]["image_id"] in (1, 3)


def test_non_image_rejected_415(client):
    assert post(client, b"not an image").status_code == 415


def test_truncated_image_rejected_415(client):
    assert post(client, png((64, 64))[:200]).status_code == 415


def test_oversize_rejected_413(client):
    assert post(client, b"0" * 5_100_000).status_code == 413


def test_k_out_of_range_422(client):
    assert post(client, png(), "?k=0").status_code == 422
    assert post(client, png(), "?k=51").status_code == 422


def test_unknown_id_404(client):
    assert client.get("/images/999").status_code == 404
    assert client.get("/images/1").status_code == 200


def test_upload_not_written_to_disk(client, monkeypatch):
    def forbidden(self):
        raise AssertionError("upload spilled to disk")

    monkeypatch.setattr(tempfile.SpooledTemporaryFile, "rollover", forbidden)
    content = png((1000, 1000))
    assert len(content) > 2_000_000
    assert post(client, content).status_code == 200
