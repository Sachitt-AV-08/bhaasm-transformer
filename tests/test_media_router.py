from __future__ import annotations

from pathlib import Path

from bhaasm.media.capabilities import HostCapabilities, probe_capabilities
from bhaasm.media.dispatcher import MediaDispatcher


def _fake_edge_caps(*, has_forma: bool = True, has_ffmpeg: bool = True, worker_url: str = "") -> HostCapabilities:
    return HostCapabilities(
        hostname="pi4",
        os="Linux",
        arch="aarch64",
        cpu_count=4,
        ram_gb=7.6,
        cuda_available=False,
        gpu_name="",
        vram_total_mb=0,
        vram_free_mb=0,
        has_forma=has_forma,
        has_ffmpeg=has_ffmpeg,
        has_diffusers=False,
        has_pillow=False,
        has_edge_tts=False,
        tier="edge_cpu",
        worker_url=worker_url,
        modalities={
            "text": {"ready": True, "mode": "local_llm"},
            "3d": {"ready": has_forma, "mode": "forma_3d" if has_forma else "unavailable"},
            "voice": {"ready": False, "mode": "unavailable"},
            "image": {"ready": has_forma, "mode": "forma_render_only" if has_forma else "unavailable", "diffusion_local": False},
            "video": {"ready": has_forma and has_ffmpeg, "mode": "forma_turntable_ffmpeg" if (has_forma and has_ffmpeg) else "unavailable", "diffusion_local": False},
        },
    )


def test_probe_capabilities_structure() -> None:
    caps = probe_capabilities(include_torch=False)
    data = caps.to_dict()
    assert data["tier"] in {"gpu_workstation", "gpu_light", "edge_cpu"}
    assert "3d" in data["modalities"]
    assert "image" in data["modalities"]
    assert "video" in data["modalities"]


def test_dispatcher_3d_and_cad_video(tmp_path: Path) -> None:
    disp = MediaDispatcher(out_dir=tmp_path)
    res_3d = disp.generate("3d", "40mm flange", forma_code="flange = pipe(20, 6, 8)")
    assert res_3d["ok"] is True
    assert res_3d["watertight"] is True
    assert res_3d["file"] and Path(res_3d["file"]).exists()
    assert res_3d["preview_image"] and Path(res_3d["preview_image"]).exists()

    res_vid = disp.generate("video", "flange showcase", forma_code="flange = pipe(20, 6, 8)")
    assert res_vid["ok"] is True
    assert res_vid["mode"] == "forma_turntable_ffmpeg"
    assert res_vid["file"] and Path(res_vid["file"]).exists()


def test_dispatcher_edge_cpu_offload_and_honest_refusal(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr("bhaasm.media.dispatcher.probe_capabilities", lambda: _fake_edge_caps())
    disp = MediaDispatcher(out_dir=tmp_path)

    # Without a worker GPU, image diffusion fails honestly rather than crashing
    no_gpu = disp.generate("image", "cyberpunk skyline")
    assert no_gpu["ok"] is False
    assert no_gpu["reason"] == "host_lacks_gpu_diffusion"

    # With a worker URL provided by caller_capabilities, request is offloaded cleanly
    called: list[tuple[str, dict]] = []

    class _FakeResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {"ok": True, "kind": "image", "mode": "diffusion_cuda", "file": "/tmp/out.png"}

    def _fake_post(url: str, json: dict, timeout: float):
        called.append((url, json))
        return _FakeResp()

    monkeypatch.setattr("bhaasm.media.dispatcher.httpx.post", _fake_post)
    offloaded = disp.generate(
        "image",
        "cyberpunk skyline",
        caller_capabilities={"worker_url": "http://192.168.31.100:8766"},
    )
    assert offloaded["ok"] is True
    assert called[0][0] == "http://192.168.31.100:8766/generate"
    assert called[0][1]["offload_hop"] == 1
