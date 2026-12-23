import argparse

import numpy as np
from PIL import Image

from imagesearch.config import load
from imagesearch.data import load_gallery
from imagesearch.embed import ClipEmbedder
from imagesearch.index import Index


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    config = load(args.config)
    items = load_gallery(config["root"])
    embedder = ClipEmbedder(config["model"], config["weights"])
    vectors = []
    for start in range(0, len(items), config["batch_size"]):
        images = [Image.open(item.path) for item in items[start : start + config["batch_size"]]]
        vectors.append(embedder.encode(images))
    Index(np.concatenate(vectors), [i.image_id for i in items], config["model"], config["weights"]).save(config["index_dir"])
    print("indexed", len(items))


if __name__ == "__main__":
    main()
