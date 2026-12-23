import argparse

import numpy as np

from imagesearch.config import load
from imagesearch.data import category_names, load_gallery
from imagesearch.index import Index


def jaccard(a: frozenset, b: frozenset) -> float:
    union = len(a | b)
    return len(a & b) / union if union else 0.0


def dcg(gains: list[float]) -> float:
    return sum(gain / np.log2(rank + 2) for rank, gain in enumerate(gains))


def evaluate(vectors, categories: list[frozenset], ks=(1, 5, 10), ranking: str = "model", seed: int = 13) -> dict:
    vectors = np.asarray(vectors, dtype=np.float32)
    rng = np.random.default_rng(seed)
    precision = {k: [] for k in ks}
    ndcg = {k: [] for k in ks}
    per_category: dict[int, dict[int, list[float]]] = {}
    skipped = 0
    for query, labels in enumerate(categories):
        if not labels:
            skipped += 1
            continue
        if ranking == "random":
            order = rng.permutation(len(categories))
        else:
            order = np.argsort(-(vectors @ vectors[query]), kind="stable")
        results = [int(i) for i in order if i != query][: max(ks)]
        gains = [jaccard(labels, categories[i]) for i in results]
        ideal = sorted((jaccard(labels, other) for i, other in enumerate(categories) if i != query), reverse=True)
        for k in ks:
            precision[k].append(sum(bool(labels & categories[i]) for i in results[:k]) / k)
            best = dcg(ideal[:k])
            ndcg[k].append(dcg(gains[:k]) / best if best else 0.0)
            for category in labels:
                share = sum(category in categories[i] for i in results[:k]) / k
                per_category.setdefault(category, {k: [] for k in ks})[k].append(share)
    mean = lambda values: float(np.mean(values)) if values else 0.0
    return {
        "queries": len(categories) - skipped,
        "skipped_unlabelled": skipped,
        "precision": {k: mean(v) for k, v in precision.items()},
        "ndcg": {k: mean(v) for k, v in ndcg.items()},
        "per_category": {c: {k: mean(v) for k, v in by_k.items()} for c, by_k in per_category.items()},
    }


def report(vectors, categories: list[frozenset], names: dict[int, str], ks, seed: int) -> str:
    person = {i for i, name in names.items() if name == "person"}
    lines = ["# Retrieval results", "", "Leave-one-out over labelled images. Precision counts a result sharing any category; nDCG uses Jaccard gain.", ""]
    lines += ["| setting | ranking | queries | skipped | " + " | ".join(f"P@{k}" for k in ks) + " | " + " | ".join(f"nDCG@{k}" for k in ks) + " |"]
    lines += ["|---" * (4 + 2 * len(ks)) + "|"]
    detail = {}
    for setting, labels in (("all categories", categories), ("without person", [c - person for c in categories])):
        for ranking in ("model", "random"):
            r = evaluate(vectors, labels, ks, ranking, seed)
            cells = [f"{r['precision'][k]:.3f}" for k in ks] + [f"{r['ndcg'][k]:.3f}" for k in ks]
            lines.append(f"| {setting} | {ranking} | {r['queries']} | {r['skipped_unlabelled']} | " + " | ".join(cells) + " |")
            if setting == "all categories" and ranking == "model":
                detail = r["per_category"]
    top = max(ks)
    lines += ["", f"## Precision@{top} per category", "", "| category | precision |", "|---|---|"]
    lines += [f"| {names[c]} | {v[top]:.3f} |" for c, v in sorted(detail.items(), key=lambda item: -item[1][top])]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--out", default="reports/results.md")
    args = parser.parse_args()
    config = load(args.config)
    index = Index.load(config["index_dir"], config["model"], config["weights"])
    labels = {item.image_id: item.categories for item in load_gallery(config["root"])}
    text = report(index.vectors, [labels[i] for i in index.image_ids], category_names(config["root"]), config["ks"], config["seed"])
    with open(args.out, "w", encoding="utf-8") as handle:
        handle.write(text)
    print(text)


if __name__ == "__main__":
    main()
