from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from bhaasm.media.capabilities import probe_capabilities
from bhaasm.media.dispatcher import MediaDispatcher
from bhaasm.voice import GoatTtsEngine, VOICE_PROFILES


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
    goat_tts = GoatTtsEngine()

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

    @app.get("/voice/capabilities")
    def voice_capabilities() -> dict[str, Any]:
        return goat_tts.adapter.get_capabilities()

    @app.get("/voice/profiles")
    def voice_profiles() -> dict[str, Any]:
        return {
            k: {
                "profile_id": v.profile_id,
                "backend": v.backend,
                "language": v.language,
                "default_rate": v.default_rate,
                "supported_controls": sorted(v.supported_controls),
            }
            for k, v in VOICE_PROFILES.items()
            if k != "default"
        }

    @app.post("/voice/plan")
    def voice_plan(req: MediaGenerateRequest) -> dict[str, Any]:
        rep = goat_tts.build_plan(req.prompt)
        return {
            "valid": rep.valid,
            "warnings": rep.warnings,
            "applied_controls": rep.applied_controls,
            "unsupported_controls": rep.unsupported_controls,
            "plan": rep.plan.to_dict(),
        }

    @app.post("/voice/cancel/{utterance_id}")
    def voice_cancel(utterance_id: str) -> dict[str, Any]:
        return {"ok": True, "cancelled": goat_tts.cancel(utterance_id)}

    @app.post("/voice/stream")
    def voice_stream(req: MediaGenerateRequest):
        rep, chunks = goat_tts.synthesize_stream(req.prompt)

        def _pcm_stream():
            for ch in chunks:
                pcm16 = (ch.samples.clip(-1.0, 1.0) * 32767.0).astype("<i2")
                yield pcm16.tobytes()

        return StreamingResponse(
            _pcm_stream(),
            media_type="audio/L16;rate=24000;channels=1",
            headers={"X-Orvima-Utterance-Id": rep.plan.utterance_id},
        )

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
