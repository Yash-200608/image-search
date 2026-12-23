import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Item:
    image_id: int
    path: Path
    categories: frozenset[int]


def annotations(root: str | Path) -> dict:
    return json.loads((Path(root) / "annotations" / "instances_val2017.json").read_text(encoding="utf-8"))


def load_gallery(root: str | Path) -> list[Item]:
    root = Path(root)
    content = annotations(root)
    categories: dict[int, set[int]] = {image["id"]: set() for image in content["images"]}
    for annotation in content["annotations"]:
        categories[annotation["image_id"]].add(annotation["category_id"])
    return [
        Item(image["id"], root / "val2017" / image["file_name"], frozenset(categories[image["id"]]))
        for image in sorted(content["images"], key=lambda image: image["id"])
    ]


def category_names(root: str | Path) -> dict[int, str]:
    return {category["id"]: category["name"] for category in annotations(root)["categories"]}
