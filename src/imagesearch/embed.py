import numpy as np
from PIL import Image


def normalise(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    return vectors / np.clip(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12, None)


class ClipEmbedder:
    def __init__(self, model: str, weights: str, device: str | None = None):
        import open_clip
        import torch

        self.torch = torch
        self.model_name = model
        self.weights = weights
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        network, _, self.transform = open_clip.create_model_and_transforms(model, pretrained=weights)
        self.network = network.to(self.device).eval()

    def encode(self, images: list[Image.Image]) -> np.ndarray:
        batch = self.torch.stack([self.transform(image.convert("RGB")) for image in images]).to(self.device)
        with self.torch.inference_mode():
            features = self.network.encode_image(batch)
        return normalise(features.float().cpu().numpy())
