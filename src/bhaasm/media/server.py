from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.request
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from bhaasm.media.capabilities import probe_capabilities
from bhaasm.media.dispatcher import MediaDispatcher
from bhaasm.voice import GoatTtsEngine, VOICE_PROFILES, WhisperSttEngine
from bhaasm.voice.doc_builder import build_study_doc_html, parse_doc_json
from bhaasm.voice.postprocess import finish_audio_to_mp3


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
    stt_engine = WhisperSttEngine()
    tts_lock = threading.Lock()

    @app.on_event("startup")
    def _prewarm_voice_engines() -> None:
        def _warm() -> None:
            try:
                stt_engine.load_model()
            except Exception:
                pass
            try:
                goat_tts.adapter.load_model()
                goat_tts.adapter.generate("Hi.")
            except Exception:
                pass
            try:
                ollama_base = os.getenv("BHAASM_VOICE_OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
                voice_model = os.getenv("BHAASM_VOICE_LLM_MODEL", "qwen2.5:3b")
                req_obj = urllib.request.Request(
                    f"{ollama_base}/api/chat",
                    data=json.dumps(
                        {
                            "model": voice_model,
                            "keep_alive": "30m",
                            "stream": False,
                            "options": {"num_ctx": 2048, "num_predict": 1},
                            "messages": [{"role": "user", "content": "hi"}],
                        }
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                urllib.request.urlopen(req_obj, timeout=45).read()
            except Exception:
                pass

        threading.Thread(target=_warm, daemon=True).start()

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
        sr = int(goat_tts.adapter.get_capabilities().get("sample_rate", 24000))
        tts_lock.acquire()
        try:
            rep, chunks = goat_tts.synthesize_stream(req.prompt)
        except Exception:
            tts_lock.release()
            raise

        def _pcm_stream():
            try:
                for ch in chunks:
                    pcm16 = (ch.samples.clip(-1.0, 1.0) * 32767.0).astype("<i2")
                    yield pcm16.tobytes()
            finally:
                tts_lock.release()

        return StreamingResponse(
            _pcm_stream(),
            media_type=f"audio/L16;rate={sr};channels=1",
            headers={"X-Orvima-Utterance-Id": rep.plan.utterance_id},
        )

    @app.get("/voice/stt/capabilities")
    def voice_stt_capabilities() -> dict[str, Any]:
        return stt_engine.get_capabilities()

    @app.post("/voice/transcribe")
    @app.post("/v1/audio/transcriptions")
    def voice_transcribe(
        file: UploadFile = File(...),
        language: str = Form("en"),
    ) -> dict[str, Any]:
        data = file.file.read()
        if not data:
            raise HTTPException(status_code=400, detail="empty audio upload")
        res = stt_engine.transcribe_bytes(data, filename=file.filename or "audio.webm", language=language)
        return res.to_dict()

    @app.post("/voice/speak")
    def voice_speak(
        text: str = Form(...),
        speaker_profile: str = Form("orvima_core"),
    ) -> dict[str, Any]:
        t_tts = time.perf_counter()
        out_name = f"voice_turn_{int(time.time() * 1000)}_{uuid.uuid4().hex[:6]}.mp3"
        out_path = dispatcher.out_dir / out_name
        with tts_lock:
            norm_text = goat_tts.normalizer.normalize(text.strip() or "Done.").normalized
            if len(norm_text) <= 220:
                goat_tts.adapter.set_voice(speaker_profile)
                pcm, sr = goat_tts.adapter.generate(norm_text)
                if len(pcm) > 0:
                    finish_audio_to_mp3(pcm, sr, out_path)
                else:
                    goat_tts.synthesize_to_file(text.strip() or "Done.", out_path, speaker_profile=speaker_profile)
            else:
                goat_tts.synthesize_to_file(text.strip() or "Done.", out_path, speaker_profile=speaker_profile)
        tts_ms = (time.perf_counter() - t_tts) * 1000.0
        return {
            "ok": True,
            "audio_url": f"/artifacts/{out_name}",
            "tts_ms": round(tts_ms, 1),
        }

    @app.post("/voice/converse")
    def voice_converse(
        file: UploadFile = File(...),
        language: str = Form("en"),
        bhaasm_url: str = Form(""),
        speaker_profile: str = Form("orvima_core"),
        history: str = Form("[]"),
    ) -> dict[str, Any]:
        data = file.file.read()
        if not data:
            raise HTTPException(status_code=400, detail="empty audio upload")

        stt_res = stt_engine.transcribe_bytes(data, filename=file.filename or "audio.webm", language=language)
        transcript = stt_res.text.strip()
        if not transcript:
            return {
                "ok": True,
                "transcript": "",
                "reply": "",
                "audio_url": None,
                "stt_ms": round(stt_res.latency_ms, 1),
                "llm_ms": 0.0,
                "tts_ms": 0.0,
            }

        t_llm = time.perf_counter()
        parsed_history: list[dict[str, str]] = []
        try:
            raw_hist = json.loads(history or "[]")
            if isinstance(raw_hist, list):
                for item in raw_hist[-10:]:
                    if isinstance(item, dict) and item.get("role") in {"user", "assistant"}:
                        c = str(item.get("content") or "").strip()
                        if c:
                            parsed_history.append({"role": item["role"], "content": c[:600]})
        except Exception:
            parsed_history = []

        messages: list[dict[str, str]] = [
            {
                "role": "system",
                "content": (
                    "You are Orvima, a concise, warm, capable conversational voice assistant that can generate PDFs, "
                    "flow diagrams, and study materials directly. Remember everything in the conversation history. "
                    "Reply naturally in 1 to 2 short spoken sentences without markdown or bullet points."
                ),
            },
            *parsed_history,
            {"role": "user", "content": transcript},
        ]

        has_doc_noun = bool(
            re.search(
                r"\b(pdf|flow\s*diagram|flowchart|diagram|cheat\s*sheet|study\s*guide|study\s*material)\b",
                transcript,
                re.I,
            )
        )
        has_doc_verb = bool(
            re.search(
                r"\b(prepare|create|make|generate|build|export|draw|summarize|turn\s+this\s+into|need|send)\b",
                transcript,
                re.I,
            )
        )
        last_asst = next((m["content"] for m in reversed(parsed_history) if m["role"] == "assistant"), "")
        short_confirm = bool(
            len(transcript.split()) <= 6
            and re.search(r"\b(yes|yeah|yep|proceed|do\s+it|go\s+ahead|ready|please)\b", transcript, re.I)
            and last_asst
            and re.search(
                r"\b(pdf|flow\s*diagram|flowchart|diagram|study\s*guide|study\s*material)\b",
                last_asst,
                re.I,
            )
        )
        negated_doc = bool(
            re.search(
                r"\b(don't|do\s+not|never|without|no)\s+(?:create|make|generate|build|need|want|a\s+)?(?:pdf|diagram|flowchart|study\s*guide|study\s*material)\b",
                transcript,
                re.I,
            )
        )
        wants_doc = (not negated_doc) and ((has_doc_noun and has_doc_verb) or short_confirm)

        # Prefer local GPU Ollama native /api/chat (num_ctx=2048 so it stays 100% in VRAM, ~0.4s);
        # fall back to Pi / remote Bhaasm OpenAI-compatible URL only if local Ollama is unavailable.
        ollama_base = os.getenv("BHAASM_VOICE_OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
        voice_model = os.getenv("BHAASM_VOICE_LLM_MODEL", "qwen2.5:3b")
        fallback_base = (bhaasm_url or os.getenv("BHAASM_LLM_URL", "http://192.168.31.32:8765/v1")).rstrip("/")

        reply_text = ""
        artifact_url: str | None = None
        artifact_html_url: str | None = None
        artifact_title: str | None = None
        artifact_html_content: str | None = None
        last_exc: Exception | None = None
        ollama_failed = False

        if wants_doc:
            try:
                topic_hint = transcript
                if len(transcript.split()) <= 7 and parsed_history:
                    prev_users = [m["content"] for m in parsed_history if m["role"] == "user"]
                    if prev_users:
                        topic_hint = f"{prev_users[-1]} ({transcript})"
                doc_prompt = (
                    f"Create a clear, accurate study guide and flow diagram for this request:\n\"{topic_hint}\"\n\n"
                    "Return ONLY valid JSON (no markdown fences) with this exact schema:\n"
                    '{"title":"...","subtitle":"...","summary":"2 sentence overview",'
                    '"flow_steps":[{"label":"Step Name","detail":"Short 5-8 word description"}],'
                    '"sections":[{"heading":"Section Title","bullets":["Point 1","Point 2","Point 3"]}],'
                    '"takeaway":"1 sentence key takeaway"}\n'
                    "Include 4 or 5 flow_steps and 3 sections."
                )
                payload = json.dumps(
                    {
                        "model": voice_model,
                        "think": False,
                        "keep_alive": "30m",
                        "stream": False,
                        "options": {"num_ctx": 2048, "num_predict": 700, "temperature": 0.35},
                        "messages": [{"role": "user", "content": doc_prompt}],
                    }
                ).encode("utf-8")
                req_obj = urllib.request.Request(
                    f"{ollama_base}/api/chat",
                    data=payload,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req_obj, timeout=35) as resp:
                    doc_data = json.loads(resp.read().decode("utf-8"))
                raw_json = (doc_data.get("message", {}).get("content", "") or "").strip()
                spec = parse_doc_json(raw_json, fallback_topic=topic_hint[:80])
                html_raw = build_study_doc_html(spec)

                ts_id = f"{int(time.time() * 1000)}_{uuid.uuid4().hex[:6]}"
                html_name = f"orvima_doc_{ts_id}.html"
                pdf_name = f"orvima_doc_{ts_id}.pdf"
                html_path = dispatcher.out_dir / html_name
                pdf_path = dispatcher.out_dir / pdf_name
                html_path.write_text(html_raw, encoding="utf-8")
                artifact_html_content = html_raw
                artifact_html_url = f"/artifacts/{html_name}"
                artifact_title = str(spec.get("title") or "Orvima Flow Diagram & Guide")[:64]

                edge_candidates = [
                    shutil.which("msedge"),
                    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
                    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
                ]
                edge_exe = next((Path(p) for p in edge_candidates if p and Path(p).exists()), None)
                if edge_exe is not None:
                    with tempfile.TemporaryDirectory() as edge_profile:
                        subprocess.run(
                            [
                                str(edge_exe),
                                "--headless",
                                "--disable-gpu",
                                f"--user-data-dir={edge_profile}",
                                "--no-pdf-header-footer",
                                f"--print-to-pdf={pdf_path}",
                                html_path.resolve().as_uri(),
                            ],
                            check=False,
                            timeout=20,
                        )
                if pdf_path.exists() and pdf_path.stat().st_size > 0:
                    artifact_url = f"/artifacts/{pdf_name}"
                    reply_text = "Done! I've created your PDF with the flow diagram. You can view and download it right here."
                else:
                    artifact_url = artifact_html_url
                    reply_text = "Done! I've generated your interactive flow diagram guide and opened it on the stage."
            except Exception as exc:
                last_exc = exc
                ollama_failed = True

        if not reply_text and not ollama_failed:
            try:
                payload = json.dumps(
                    {
                        "model": voice_model,
                        "think": False,
                        "keep_alive": "30m",
                        "stream": False,
                        "options": {"num_ctx": 2048, "num_predict": 72, "temperature": 0.7},
                        "messages": messages,
                    }
                ).encode("utf-8")
                req_obj = urllib.request.Request(
                    f"{ollama_base}/api/chat",
                    data=payload,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req_obj, timeout=30) as resp:
                    llm_data = json.loads(resp.read().decode("utf-8"))
                reply_text = (llm_data.get("message", {}).get("content", "") or "").strip()
            except Exception as exc:
                last_exc = exc
                ollama_failed = True

        if not reply_text and not ollama_failed:
            try:
                payload = json.dumps(
                    {
                        "model": "bhaasm",
                        "messages": messages,
                        "temperature": 0.7,
                        "max_tokens": 90,
                    }
                ).encode("utf-8")
                req_obj = urllib.request.Request(
                    f"{fallback_base}/chat/completions",
                    data=payload,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req_obj, timeout=45) as resp:
                    llm_data = json.loads(resp.read().decode("utf-8"))
                reply_text = (
                    llm_data.get("choices", [{}])[0]
                    .get("message", {})
                    .get("content", "")
                    .strip()
                )
            except Exception as exc:
                last_exc = exc

        if not reply_text and last_exc is not None:
            raise HTTPException(status_code=502, detail=f"voice LLM failed: {last_exc}") from last_exc
        llm_ms = (time.perf_counter() - t_llm) * 1000.0

        t_tts = time.perf_counter()
        out_name = f"voice_turn_{int(time.time() * 1000)}_{uuid.uuid4().hex[:6]}.mp3"
        out_path = dispatcher.out_dir / out_name
        with tts_lock:
            spoken = reply_text or "I didn't catch that."
            norm_spoken = goat_tts.normalizer.normalize(spoken).normalized
            if len(norm_spoken) <= 220:
                goat_tts.adapter.set_voice(speaker_profile)
                pcm, sr = goat_tts.adapter.generate(norm_spoken)
                if len(pcm) > 0:
                    finish_audio_to_mp3(pcm, sr, out_path)
                else:
                    goat_tts.synthesize_to_file(spoken, out_path, speaker_profile=speaker_profile)
            else:
                goat_tts.synthesize_to_file(spoken, out_path, speaker_profile=speaker_profile)
        tts_ms = (time.perf_counter() - t_tts) * 1000.0

        return {
            "ok": True,
            "transcript": transcript,
            "reply": reply_text,
            "audio_url": f"/artifacts/{out_name}",
            "artifact_url": artifact_url,
            "artifact_html_url": artifact_html_url,
            "artifact_html": artifact_html_content,
            "artifact_title": artifact_title,
            "stt_ms": round(stt_res.latency_ms, 1),
            "llm_ms": round(llm_ms, 1),
            "tts_ms": round(tts_ms, 1),
        }

    @app.post("/voice/converse/stream")
    def voice_converse_stream(
        file: UploadFile = File(...),
        language: str = Form("en"),
        bhaasm_url: str = Form(""),
        speaker_profile: str = Form("orvima_core"),
        history: str = Form("[]"),
    ):
        data = file.file.read()
        if not data:
            raise HTTPException(status_code=400, detail="empty audio upload")

        stt_res = stt_engine.transcribe_bytes(data, filename=file.filename or "audio.webm", language=language)
        transcript = stt_res.text.strip()

        def _ndjson():
            if not transcript:
                yield json.dumps(
                    {
                        "type": "text",
                        "transcript": "",
                        "reply": "",
                        "stt_ms": round(stt_res.latency_ms, 1),
                        "llm_ms": 0.0,
                    }
                ) + "\n"
                yield json.dumps({"type": "done", "tts_ms": 0.0}) + "\n"
                return

            parsed_history: list[dict[str, str]] = []
            try:
                raw_hist = json.loads(history or "[]")
                if isinstance(raw_hist, list):
                    for item in raw_hist[-10:]:
                        if isinstance(item, dict) and item.get("role") in {"user", "assistant"}:
                            c = str(item.get("content") or "").strip()
                            if c:
                                parsed_history.append({"role": item["role"], "content": c[:600]})
            except Exception:
                parsed_history = []

            messages: list[dict[str, str]] = [
                {
                    "role": "system",
                    "content": (
                        "You are Orvima, a concise, warm, capable conversational voice assistant that can generate PDFs, "
                        "flow diagrams, and study materials directly. Remember everything in the conversation history. "
                        "Reply naturally in 1 to 2 short spoken sentences without markdown or bullet points."
                    ),
                },
                *parsed_history,
                {"role": "user", "content": transcript},
            ]

            t_llm = time.perf_counter()
            ollama_base = os.getenv("BHAASM_VOICE_OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
            voice_model = os.getenv("BHAASM_VOICE_LLM_MODEL", "qwen2.5:3b")
            fallback_base = (bhaasm_url or os.getenv("BHAASM_LLM_URL", "http://192.168.31.32:8765/v1")).rstrip("/")

            reply_text = ""
            try:
                payload = json.dumps(
                    {
                        "model": voice_model,
                        "think": False,
                        "keep_alive": "30m",
                        "stream": False,
                        "options": {"num_ctx": 2048, "num_predict": 72, "temperature": 0.7},
                        "messages": messages,
                    }
                ).encode("utf-8")
                req_obj = urllib.request.Request(
                    f"{ollama_base}/api/chat",
                    data=payload,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req_obj, timeout=30) as resp:
                    llm_data = json.loads(resp.read().decode("utf-8"))
                reply_text = (llm_data.get("message", {}).get("content", "") or "").strip()
            except Exception:
                pass

            if not reply_text:
                try:
                    payload = json.dumps(
                        {"model": "bhaasm", "messages": messages, "temperature": 0.7, "max_tokens": 90}
                    ).encode("utf-8")
                    req_obj = urllib.request.Request(
                        f"{fallback_base}/chat/completions",
                        data=payload,
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req_obj, timeout=45) as resp:
                        llm_data = json.loads(resp.read().decode("utf-8"))
                    reply_text = (
                        llm_data.get("choices", [{}])[0].get("message", {}).get("content", "").strip()
                    )
                except Exception as exc:
                    yield json.dumps({"type": "error", "detail": f"voice LLM failed: {exc}"}) + "\n"
                    return

            llm_ms = (time.perf_counter() - t_llm) * 1000.0
            yield json.dumps(
                {
                    "type": "text",
                    "transcript": transcript,
                    "reply": reply_text,
                    "stt_ms": round(stt_res.latency_ms, 1),
                    "llm_ms": round(llm_ms, 1),
                }
            ) + "\n"

            spoken = reply_text or "I didn't catch that."
            sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", spoken) if s.strip()]
            if not sentences:
                sentences = [spoken]

            total_tts_ms = 0.0
            for idx, sent in enumerate(sentences):
                t_s = time.perf_counter()
                out_name = f"voice_turn_{int(time.time() * 1000)}_{uuid.uuid4().hex[:6]}.mp3"
                out_path = dispatcher.out_dir / out_name
                with tts_lock:
                    norm_s = goat_tts.normalizer.normalize(sent).normalized
                    goat_tts.adapter.set_voice(speaker_profile)
                    pcm, sr = goat_tts.adapter.generate(norm_s)
                    if len(pcm) > 0:
                        finish_audio_to_mp3(pcm, sr, out_path)
                    else:
                        goat_tts.synthesize_to_file(sent, out_path, speaker_profile=speaker_profile)
                s_ms = (time.perf_counter() - t_s) * 1000.0
                total_tts_ms += s_ms
                yield json.dumps(
                    {
                        "type": "audio",
                        "index": idx,
                        "audio_url": f"/artifacts/{out_name}",
                        "tts_ms": round(s_ms, 1),
                    }
                ) + "\n"

            yield json.dumps({"type": "done", "tts_ms": round(total_tts_ms, 1)}) + "\n"

        return StreamingResponse(_ndjson(), media_type="application/x-ndjson")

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
