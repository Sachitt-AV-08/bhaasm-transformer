from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from bhaasm.media.capabilities import probe_capabilities
from bhaasm.media.dispatcher import MediaDispatcher


class MediaGenerateRequest(BaseModel):
    kind: str
    prompt: str
    caller_capabilities: dict[str, Any] | None = None
    worker_url: str | None = None
    prefer: str = "auto"
    forma_code: str | None = None
    bhaasm_url: str | None = None
    width: int = 512
    height: int = 512
    steps: int = 4
    offload_hop: int = 0


def create_app(out_dir: str | Path | None = None) -> FastAPI:
    app = FastAPI(title="Bhaasm Capability-Aware Media Worker", version="1.0.0")
    dispatcher = MediaDispatcher(out_dir=out_dir)

    @app.get("/health")
    def health() -> dict[str, Any]:
        caps = probe_capabilities()
        return {"ok": True, "tier": caps.tier, "gpu": caps.gpu_name, "vram_free_mb": caps.vram_free_mb}

    @app.get("/capabilities")
    def capabilities() -> dict[str, Any]:
        return probe_capabilities().to_dict()

    @app.post("/generate")
    def generate(req: MediaGenerateRequest) -> dict[str, Any]:
        return dispatcher.generate(
            req.kind,
            req.prompt,
            caller_capabilities=req.caller_capabilities,
            worker_url=req.worker_url,
            prefer=req.prefer,
            forma_code=req.forma_code,
            bhaasm_url=req.bhaasm_url,
            width=req.width,
            height=req.height,
            steps=req.steps,
            offload_hop=req.offload_hop,
        )

    @app.get("/artifacts/{filename}")
    def get_artifact(filename: str):
        if "/" in filename or "\\" in filename or ".." in filename:
            raise HTTPException(status_code=400, detail="invalid filename")
        target = dispatcher.out_dir / filename
        if not target.exists():
            raise HTTPException(status_code=404, detail="artifact not found")
        return FileResponse(target)

    return app


def main() -> None:
    import uvicorn

    ap = argparse.ArgumentParser(description="Run Bhaasm capability-aware media server")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()
    uvicorn.run(create_app(out_dir=args.out_dir), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
