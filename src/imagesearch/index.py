import json
from pathlib import Path

import faiss
import numpy as np


class ManifestMismatch(Exception):
    pass


class Index:
    def __init__(self, vectors: np.ndarray, image_ids: list[int], model: str, weights: str):
        if len(vectors) != len(image_ids):
            raise ValueError("vectors and image_ids differ in length")
        self.vectors = np.asarray(vectors, dtype=np.float32)
        self.image_ids = [int(i) for i in image_ids]
        self.model = model
        self.weights = weights
        self.flat = faiss.IndexFlatIP(self.vectors.shape[1])
        self.flat.add(self.vectors)

    def search(self, vector: np.ndarray, k: int) -> list[tuple[int, float]]:
        scores, positions = self.flat.search(np.asarray(vector, dtype=np.float32).reshape(1, -1), min(k, len(self.image_ids)))
        return [(self.image_ids[p], float(s)) for p, s in zip(positions[0], scores[0])]

    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "vectors.npy", self.vectors)
        manifest = {"model": self.model, "weights": self.weights, "image_ids": self.image_ids}
        (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    @classmethod
    def load(cls, directory: str | Path, model: str, weights: str) -> "Index":
        directory = Path(directory)
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        if (manifest["model"], manifest["weights"]) != (model, weights):
            raise ManifestMismatch(f"index built with {manifest['model']}/{manifest['weights']}, requested {model}/{weights}")
        vectors = np.load(directory / "vectors.npy")
        if len(vectors) != len(manifest["image_ids"]):
            raise ManifestMismatch("vector count differs from manifest")
        return cls(vectors, manifest["image_ids"], model, weights)
