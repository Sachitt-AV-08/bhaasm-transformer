from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path
from typing import Any

import httpx

from bhaasm.forma.bridge import FormaBridge, FormaResult
from bhaasm.inference.llama_runtime import BhaasmLlamaClient
from bhaasm.media.capabilities import HostCapabilities, probe_capabilities

_PIPELINE_CACHE: dict[str, Any] = {}


def _default_out_dir() -> Path:
    root = Path(os.environ.get("BHAASM_MEDIA_DIR") or (Path.home() / ".bhaasm" / "media"))
    root.mkdir(parents=True, exist_ok=True)
    return root


def _resolve_worker_url(
    caps: HostCapabilities,
    worker_url: str | None = None,
    caller_capabilities: dict[str, Any] | None = None,
) -> str:
    candidates = [
        worker_url,
        (caller_capabilities or {}).get("worker_url"),
        caps.worker_url,
    ]
    for c in candidates:
        if isinstance(c, str) and c.strip():
            return c.strip().rstrip("/")
    return ""


def _caller_prefers_local_offload(
    caps: HostCapabilities,
    caller_capabilities: dict[str, Any] | None,
    prefer: str,
) -> bool:
    if prefer == "offload":
        return True
    if prefer == "local":
        return False
    # Auto: offload only when local host lacks diffusion/GPU capability
    return False


def _load_sdxl_pipe(model_id: str) -> Any:
    if model_id in _PIPELINE_CACHE:
        return _PIPELINE_CACHE[model_id]
    import torch
    from diffusers import AutoPipelineForText2Image

    kwargs: dict[str, Any] = {"torch_dtype": torch.float16}
    if "turbo" in model_id.lower():
        kwargs["variant"] = "fp16"
    try:
        pipe = AutoPipelineForText2Image.from_pretrained(model_id, **kwargs)
    except Exception:
        pipe = AutoPipelineForText2Image.from_pretrained(model_id, torch_dtype=torch.float16)
    pipe = pipe.to("cuda")
    if hasattr(pipe, "enable_attention_slicing"):
        pipe.enable_attention_slicing()
    if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_slicing"):
        pipe.vae.enable_slicing()
    _PIPELINE_CACHE[model_id] = pipe
    return pipe


class MediaDispatcher:
    """Capability-aware media & 3D CAD router across workstation GPU and edge CPU hosts."""

    def __init__(self, out_dir: str | Path | None = None) -> None:
        self.out_dir = Path(out_dir) if out_dir else _default_out_dir()
        self.out_dir.mkdir(parents=True, exist_ok=True)

    def _run_remote(
        self,
        worker_url: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        req = {**payload, "offload_hop": int(payload.get("offload_hop", 0)) + 1}
        r = httpx.post(f"{worker_url}/generate", json=req, timeout=300.0)
        r.raise_for_status()
        data = r.json()
        if isinstance(data, dict):
            data.setdefault("executed_on", f"remote_worker:{worker_url}")
        return data

    def _generate_3d(
        self,
        prompt: str,
        *,
        forma_code: str | None = None,
        bhaasm_url: str | None = None,
        stem: str,
    ) -> dict[str, Any]:
        bridge = FormaBridge()
        glb_path = self.out_dir / f"{stem}.glb"
        png_path = self.out_dir / f"{stem}.png"

        if forma_code:
            code = forma_code
            res = bridge.eval_strict(code, out_path=glb_path, render_path=png_path)
        else:
            client = BhaasmLlamaClient(base_url=bhaasm_url)
            code, res = client.generate_forma_3d(
                prompt,
                out_path=str(glb_path),
                render_path=str(png_path),
                max_repairs=2,
            )

        return {
            "ok": bool(res.ok and res.watertight),
            "kind": "3d",
            "mode": "forma_3d",
            "executed_on": "local_host",
            "code": code,
            "watertight": res.watertight,
            "non_manifold": res.non_manifold,
            "boundary_edges": res.boundary_edges,
            "file": str(glb_path) if res.ok and glb_path.exists() else None,
            "preview_image": str(png_path) if res.ok and png_path.exists() else None,
            "error": None if res.ok else (res.stderr or res.stdout or "Forma evaluation failed"),
        }

    def _generate_cad_video(
        self,
        prompt: str,
        *,
        forma_code: str | None = None,
        bhaasm_url: str | None = None,
        stem: str,
        duration_s: float = 4.0,
    ) -> dict[str, Any]:
        """Render a smooth zoom/pan showcase MP4 from a verified Forma 3D render using ffmpeg."""
        cad = self._generate_3d(prompt, forma_code=forma_code, bhaasm_url=bhaasm_url, stem=f"{stem}_cad")
        if not cad["ok"] or not cad.get("preview_image"):
            return {
                "ok": False,
                "kind": "video",
                "mode": "forma_turntable_ffmpeg",
                "executed_on": "local_host",
                "error": cad.get("error") or "Failed to render Forma preview image for video",
                "cad": cad,
            }

        mp4_path = self.out_dir / f"{stem}.mp4"
        frames = max(24, int(round(duration_s * 12)))
        proc = subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loop",
                "1",
                "-i",
                str(cad["preview_image"]),
                "-vf",
                f"zoompan=z='min(zoom+0.002,1.25)':d={frames}:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s=768x768,format=yuv420p",
                "-t",
                f"{duration_s:.2f}",
                "-c:v",
                "libx264",
                "-r",
                "24",
                str(mp4_path),
            ],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if proc.returncode != 0 or not mp4_path.exists():
            return {
                "ok": False,
                "kind": "video",
                "mode": "forma_turntable_ffmpeg",
                "executed_on": "local_host",
                "error": (proc.stderr or proc.stdout)[-400:],
            }
        return {
            "ok": True,
            "kind": "video",
            "mode": "forma_turntable_ffmpeg",
            "executed_on": "local_host",
            "file": str(mp4_path),
            "preview_image": cad["preview_image"],
            "model_3d": cad["file"],
            "code": cad["code"],
        }

    def _generate_diffusion_image(
        self,
        prompt: str,
        *,
        stem: str,
        width: int = 512,
        height: int = 512,
        steps: int = 4,
        seed: int | None = None,
    ) -> dict[str, Any]:
        import torch

        model_id = os.environ.get("BHAASM_IMAGE_MODEL", "stabilityai/sdxl-turbo")
        pipe = _load_sdxl_pipe(model_id)
        gen = torch.Generator(device="cuda").manual_seed(seed if seed is not None else 42)
        result = pipe(
            prompt=prompt,
            num_inference_steps=steps,
            guidance_scale=0.0 if "turbo" in model_id.lower() else 5.0,
            width=width,
            height=height,
            generator=gen,
        )
        out_path = self.out_dir / f"{stem}.png"
        result.images[0].save(out_path)
        return {
            "ok": True,
            "kind": "image",
            "mode": "diffusion_cuda",
            "model": model_id,
            "executed_on": "local_host",
            "file": str(out_path),
            "width": width,
            "height": height,
        }

    def _generate_diffusion_video(
        self,
        prompt: str,
        *,
        stem: str,
        width: int = 512,
        height: int = 512,
        num_keyframes: int = 4,
        steps: int = 3,
    ) -> dict[str, Any]:
        """Generate latent-walk keyframes on CUDA and interpolate into MP4 via ffmpeg."""
        import torch

        model_id = os.environ.get("BHAASM_IMAGE_MODEL", "stabilityai/sdxl-turbo")
        pipe = _load_sdxl_pipe(model_id)
        mp4_path = self.out_dir / f"{stem}.mp4"

        latents_a = torch.randn((1, 4, height // 8, width // 8), device="cuda", dtype=torch.float16, generator=torch.Generator("cuda").manual_seed(11))
        latents_b = torch.randn((1, 4, height // 8, width // 8), device="cuda", dtype=torch.float16, generator=torch.Generator("cuda").manual_seed(29))

        with tempfile.TemporaryDirectory(prefix="bhaasm_vid_") as tmp:
            tmp_dir = Path(tmp)
            total_frames = max(8, num_keyframes * 2)
            for idx in range(total_frames):
                alpha = idx / max(1, total_frames - 1)
                blended = (1.0 - alpha) * latents_a + alpha * latents_b
                img = pipe(
                    prompt=prompt,
                    num_inference_steps=steps,
                    guidance_scale=0.0 if "turbo" in model_id.lower() else 5.0,
                    latents=blended,
                ).images[0]
                img.save(tmp_dir / f"frame_{idx:03d}.png")

            proc = subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-framerate",
                    "4",
                    "-i",
                    str(tmp_dir / "frame_%03d.png"),
                    "-vf",
                    "minterpolate=fps=24:mi_mode=blend,format=yuv420p",
                    "-c:v",
                    "libx264",
                    str(mp4_path),
                ],
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
            if proc.returncode != 0 or not mp4_path.exists():
                return {
                    "ok": False,
                    "kind": "video",
                    "mode": "diffusion_frames_ffmpeg",
                    "executed_on": "local_host",
                    "error": (proc.stderr or proc.stdout)[-400:],
                }

        return {
            "ok": True,
            "kind": "video",
            "mode": "diffusion_frames_ffmpeg",
            "model": model_id,
            "executed_on": "local_host",
            "file": str(mp4_path),
            "width": width,
            "height": height,
        }

    def _generate_voice(self, prompt: str, *, stem: str, voice: str = "orvima_core") -> dict[str, Any]:
        out_path = self.out_dir / f"{stem}.mp3"
        try:
            from bhaasm.voice import GoatTtsEngine

            if not hasattr(self, "_goat_tts"):
                self._goat_tts = GoatTtsEngine()
            result, _telemetry = self._goat_tts.synthesize_to_file(
                prompt,
                out_path,
                speaker_profile=voice,
            )
            return result
        except Exception:
            import edge_tts

            fallback_voice = "en-US-AvaMultilingualNeural" if voice.startswith("orvima") else voice

            async def _run() -> None:
                comm = edge_tts.Communicate(prompt, voice=fallback_voice)
                await comm.save(str(out_path))

            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None

            if loop and loop.is_running():
                import concurrent.futures

                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                    pool.submit(lambda: asyncio.run(_run())).result(timeout=60)
            else:
                asyncio.run(_run())

            return {
                "ok": out_path.exists(),
                "kind": "voice",
                "mode": "edge_tts",
                "executed_on": "local_host",
                "file": str(out_path),
                "voice": fallback_voice,
            }

    def generate(
        self,
        kind: str,
        prompt: str,
        *,
        caller_capabilities: dict[str, Any] | None = None,
        worker_url: str | None = None,
        prefer: str = "auto",
        forma_code: str | None = None,
        bhaasm_url: str | None = None,
        width: int = 512,
        height: int = 512,
        steps: int = 4,
        offload_hop: int = 0,
    ) -> dict[str, Any]:
        """Route image, video, 3D CAD, or voice generation based on host & caller capabilities."""
        caps = probe_capabilities()
        norm_kind = kind.strip().lower()
        stem = f"{norm_kind}_{uuid.uuid4().hex[:10]}"
        target_worker = _resolve_worker_url(caps, worker_url, caller_capabilities)

        if norm_kind in ("3d", "cad", "forma"):
            if caps.has_forma:
                out = self._generate_3d(prompt, forma_code=forma_code, bhaasm_url=bhaasm_url, stem=stem)
                out["host_capabilities"] = caps.to_dict()
                return out
            if target_worker and offload_hop < 1:
                return self._run_remote(target_worker, {
                    "kind": "3d", "prompt": prompt, "forma_code": forma_code,
                    "bhaasm_url": bhaasm_url, "offload_hop": offload_hop,
                })
            return {"ok": False, "kind": "3d", "reason": "forma_not_installed", "host_capabilities": caps.to_dict()}

        if norm_kind == "voice":
            if caps.has_edge_tts:
                out = self._generate_voice(prompt, stem=stem)
                out["host_capabilities"] = caps.to_dict()
                return out
            if target_worker and offload_hop < 1:
                return self._run_remote(target_worker, {"kind": "voice", "prompt": prompt, "offload_hop": offload_hop})
            return {"ok": False, "kind": "voice", "reason": "edge_tts_not_installed", "host_capabilities": caps.to_dict()}

        if norm_kind == "image":
            can_cuda = caps.cuda_available and caps.vram_total_mb >= 6000 and caps.has_diffusers
            if forma_code and caps.has_forma:
                out = self._generate_3d(prompt, forma_code=forma_code, bhaasm_url=bhaasm_url, stem=stem)
                out["kind"] = "image"
                out["mode"] = "forma_render"
                out["file"] = out.get("preview_image")
                out["host_capabilities"] = caps.to_dict()
                return out
            if can_cuda and not _caller_prefers_local_offload(caps, caller_capabilities, prefer):
                out = self._generate_diffusion_image(prompt, stem=stem, width=width, height=height, steps=steps)
                out["host_capabilities"] = caps.to_dict()
                return out
            if target_worker and offload_hop < 1:
                return self._run_remote(target_worker, {
                    "kind": "image", "prompt": prompt, "width": width, "height": height,
                    "steps": steps, "offload_hop": offload_hop,
                })
            return {
                "ok": False,
                "kind": "image",
                "reason": "host_lacks_gpu_diffusion",
                "hint": "Set BHAASM_MEDIA_WORKER_URL to a CUDA GPU host (e.g. RTX 5070 PC) or pass forma_code for 3D CAD rendering.",
                "host_capabilities": caps.to_dict(),
            }

        if norm_kind == "video":
            can_cuda_video = caps.cuda_available and caps.vram_total_mb >= 6000 and caps.has_diffusers and caps.has_ffmpeg
            if forma_code and caps.has_forma and caps.has_ffmpeg:
                out = self._generate_cad_video(prompt, forma_code=forma_code, bhaasm_url=bhaasm_url, stem=stem)
                out["host_capabilities"] = caps.to_dict()
                return out
            if can_cuda_video and not _caller_prefers_local_offload(caps, caller_capabilities, prefer):
                out = self._generate_diffusion_video(prompt, stem=stem, width=width, height=height, steps=max(2, min(steps, 4)))
                out["host_capabilities"] = caps.to_dict()
                return out
            if target_worker and offload_hop < 1:
                return self._run_remote(target_worker, {
                    "kind": "video", "prompt": prompt, "forma_code": forma_code,
                    "width": width, "height": height, "steps": steps, "offload_hop": offload_hop,
                })
            if caps.has_forma and caps.has_ffmpeg:
                # Edge CPU host can still render verified CAD showcase videos locally
                out = self._generate_cad_video(prompt, bhaasm_url=bhaasm_url, stem=stem)
                out["host_capabilities"] = caps.to_dict()
                return out
            return {
                "ok": False,
                "kind": "video",
                "reason": "host_lacks_gpu_video_or_ffmpeg",
                "hint": "Set BHAASM_MEDIA_WORKER_URL to a CUDA GPU host or install ffmpeg + forma-3d.",
                "host_capabilities": caps.to_dict(),
            }

        return {"ok": False, "kind": norm_kind, "reason": f"unsupported media kind {kind!r}", "host_capabilities": caps.to_dict()}


def generate_media(kind: str, prompt: str, **kwargs: Any) -> dict[str, Any]:
    return MediaDispatcher().generate(kind, prompt, **kwargs)
