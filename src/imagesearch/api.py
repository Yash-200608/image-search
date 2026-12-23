import argparse
import io

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from PIL import Image, UnidentifiedImageError
from starlette.formparsers import MultiPartParser

from imagesearch.config import load
from imagesearch.data import load_gallery
from imagesearch.embed import ClipEmbedder
from imagesearch.index import Index

ENVELOPE = 4096


def create_app(embedder, index: Index, paths: dict, max_bytes: int = 10_000_000) -> FastAPI:
    app = FastAPI()
    MultiPartParser.spool_max_size = max_bytes + ENVELOPE

    @app.middleware("http")
    async def limit_body(request: Request, call_next):
        if request.method == "POST":
            length = request.headers.get("content-length")
            if length is None or not length.isdigit():
                return JSONResponse({"detail": "content-length required"}, status_code=411)
            if int(length) > max_bytes + ENVELOPE:
                return JSONResponse({"detail": "upload too large"}, status_code=413)
        return await call_next(request)

    @app.get("/health")
    def health():
        return {"status": "ok", "images": len(index.image_ids)}

    @app.post("/search")
    def search(file: UploadFile = File(...), k: int = Query(10, ge=1, le=50)):
        content = file.file.read(max_bytes + 1)
        if len(content) > max_bytes:
            raise HTTPException(413, "upload too large")
        try:
            image = Image.open(io.BytesIO(content))
            image.load()
        except Image.DecompressionBombError:
            raise HTTPException(413, "image has too many pixels")
        except (UnidentifiedImageError, OSError, SyntaxError, ValueError):
            raise HTTPException(415, "not a readable image")
        hits = index.search(embedder.encode([image])[0], k)
        return {"results": [{"image_id": i, "score": s} for i, s in hits]}

    @app.get("/images/{image_id}")
    def image(image_id: int):
        path = paths.get(image_id)
        if path is None:
            raise HTTPException(404, "unknown image id")
        return FileResponse(path, media_type="image/jpeg")

    return app


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    config = load(args.config)
    index = Index.load(config["index_dir"], config["model"], config["weights"])
    paths = {item.image_id: item.path for item in load_gallery(config["root"])}
    embedder = ClipEmbedder(config["model"], config["weights"])
    uvicorn.run(create_app(embedder, index, paths, config["max_upload_bytes"]), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
