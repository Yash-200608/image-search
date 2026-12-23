# Image Search

Find pictures that look like your picture: CLIP embeddings and a FAISS index behind a small local API.

![Python](https://img.shields.io/badge/python-3.12-blue) ![Tests](https://img.shields.io/badge/tests-20%20passing-brightgreen) ![License](https://img.shields.io/badge/license-TBD-lightgrey)

This is visual similarity, not identification. People in results look similar as scenes or objects. No face detection or recognition is used.

## See it

Each row is a query picture and its four closest matches, with the cosine score.

![Query pictures and their closest matches](docs/matches.jpg)

![More queries](docs/matches.gif)

The samples are limited to openly licensed pictures without people, so a few closer matches may be skipped. Credits: [`docs/CREDITS.md`](docs/CREDITS.md).

## Features

- Search by image over COCO val2017 (5,000 images)
- Exact cosine search (FAISS inner product on normalised vectors)
- Local HTTP API with upload size limits
- Evaluation with precision@k and nDCG@k against a random baseline
- The index records which model built it and refuses to load under another

## Pipeline

```mermaid
flowchart LR
    A[Your image] --> B[CLIP ViT-B-32]
    B --> C[Unit vector]
    C --> D[(FAISS index<br/>5,000 vectors)]
    D --> E[Top-k image ids]
```

## Quickstart

Needs [uv](https://docs.astral.sh/uv/) and Python 3.12. PyTorch comes from the CUDA 12.6 index; without a GPU the embedder runs on the CPU.

Run every command from the project root.

```bash
uv sync
uv run python scripts/download_coco.py
uv run python scripts/build_index.py
uv run python -m imagesearch.evaluate
uv run python -m imagesearch.api
```

The API listens on `127.0.0.1:8000` (change the port with `--port`).

## Usage

```bash
curl http://127.0.0.1:8000/health
curl -F "file=@photo.jpg" "http://127.0.0.1:8000/search?k=5"
curl -o result.jpg http://127.0.0.1:8000/images/<image_id>
```

| Endpoint | Returns |
|---|---|
| `GET /health` | status and number of indexed images |
| `POST /search?k=10` | `{"results": [{"image_id", "score"}]}`, `k` from 1 to 50 |
| `GET /images/{image_id}` | the JPEG |

## Configuration

`configs/default.yaml`; pass another with `--config`.

| Key | Default |
|---|---|
| `root` | `data/coco` |
| `index_dir` | `data/index` |
| `model`, `weights` | `ViT-B-32`, `laion2b_s34b_b79k` |
| `batch_size` | 64 |
| `ks`, `seed` | `[1, 5, 10]`, 13 |
| `max_upload_bytes` | 10000000 |

## Tests

```bash
uv run pytest
```

## Results

Leave-one-out over labelled images. A result counts as relevant if it shares any object category with the query. Full table: `reports/results.md`.

| Setting | Model P@10 | Random P@10 |
|---|---|---|
| All categories | 0.909 | 0.346 |
| Without "person" | 0.806 | 0.087 |

Sharing a category is a loose measure of similarity, which is why the random baseline matters. Small or incidental objects do worst.

## Project structure

```
configs/     default.yaml
scripts/     download_coco.py, build_index.py
src/imagesearch/
  data.py  embed.py  index.py  evaluate.py  api.py  config.py
tests/
reports/     results.md
```

## Roadmap

- [x] Data loading, embeddings, index, evaluation, API
- [ ] Show which region of an image drove a match
- [ ] A small hand-picked set for checking results by eye

## License

Code licence: to be decided. COCO images keep their own Flickr licences. The samples in `docs/` are openly licensed and credited in `docs/CREDITS.md`; the dataset itself is not included.
