import numpy as np
import pytest

from imagesearch.embed import normalise
from imagesearch.index import Index, ManifestMismatch


@pytest.fixture
def index():
    return Index(normalise(np.random.default_rng(1).normal(size=(20, 8))), list(range(100, 120)), "m", "w")


def test_self_is_top_hit(index):
    assert index.search(index.vectors[4], 3)[0][0] == 104


def test_save_load_same_results(index, tmp_path):
    index.save(tmp_path)
    assert Index.load(tmp_path, "m", "w").search(index.vectors[2], 5) == index.search(index.vectors[2], 5)


def test_manifest_mismatch_refuses_to_load(index, tmp_path):
    index.save(tmp_path)
    with pytest.raises(ManifestMismatch):
        Index.load(tmp_path, "m", "other")


def test_k_above_gallery_size_returns_all(index):
    assert len(index.search(index.vectors[0], 50)) == 20
