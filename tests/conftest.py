import json

import numpy as np
import pytest
from PIL import Image

from imagesearch.embed import normalise


class ColourEmbedder:
    def encode(self, images):
        return normalise(np.array([np.asarray(i.convert("RGB").resize((4, 4)), dtype=np.float32).ravel() + 1 for i in images]))


@pytest.fixture
def embedder():
    return ColourEmbedder()


@pytest.fixture
def coco(tmp_path):
    colours = {3: (250, 0, 0), 1: (240, 10, 0), 2: (0, 0, 250)}
    (tmp_path / "val2017").mkdir()
    (tmp_path / "annotations").mkdir()
    images = []
    for image_id, colour in colours.items():
        Image.new("RGB", (8, 8), colour).save(tmp_path / "val2017" / f"{image_id}.jpg")
        images.append({"id": image_id, "file_name": f"{image_id}.jpg"})
    content = {
        "images": images,
        "annotations": [{"image_id": 1, "category_id": 7}, {"image_id": 1, "category_id": 8}, {"image_id": 1, "category_id": 7}, {"image_id": 3, "category_id": 7}],
        "categories": [{"id": 7, "name": "person"}, {"id": 8, "name": "dog"}],
    }
    (tmp_path / "annotations" / "instances_val2017.json").write_text(json.dumps(content), encoding="utf-8")
    return tmp_path
