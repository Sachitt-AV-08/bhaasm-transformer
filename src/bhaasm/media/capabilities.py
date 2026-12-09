from __future__ import annotations

import importlib.util
import os
import platform
import shutil
import socket
import subprocess
from dataclasses import asdict, dataclass


def _probe_nvidia_smi() -> tuple[bool, str, int, int]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return False, "", 0, 0
    try:
        proc = subprocess.run(
            [exe, "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return False, "", 0, 0
        line = proc.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3:
            return True, parts[0], int(float(parts[1])), int(float(parts[2]))
    except Exception:
        pass
    return False, "", 0, 0


def _probe_ram_gb() -> float:
    try:
        meminfo = "/proc/meminfo"
        if os.path.exists(meminfo):
            with open(meminfo, encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("MemTotal:"):
                        kb = int(line.split()[1])
                        return round(kb / (1024 * 1024), 2)
        if os.name == "nt":
            import ctypes

            class _MemStatus(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MemStatus()
            stat.dwLength = ctypes.sizeof(_MemStatus)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return round(stat.ullTotalPhys / (1024**3), 2)
    except Exception:
        pass
    return 0.0


@dataclass
class HostCapabilities:
    hostname: str
    os: str
    arch: str
    cpu_count: int
    ram_gb: float
    cuda_available: bool
    gpu_name: str
    vram_total_mb: int
    vram_free_mb: int
    has_forma: bool
    has_ffmpeg: bool
    has_diffusers: bool
    has_pillow: bool
    has_edge_tts: bool
    tier: str
    worker_url: str
    modalities: dict[str, dict[str, object]]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def probe_capabilities(*, include_torch: bool = True) -> HostCapabilities:
    """Inspect current host hardware and installed media/CAD engines."""
    cuda_ok = False
    gpu_name = ""
    vram_total = 0
    vram_free = 0

    if include_torch and importlib.util.find_spec("torch") is not None:
        try:
            import torch

            if torch.cuda.is_available():
                cuda_ok = True
                gpu_name = torch.cuda.get_device_name(0)
                free_b, total_b = torch.cuda.mem_get_info(0)
                vram_free = int(free_b // (1024 * 1024))
                vram_total = int(total_b // (1024 * 1024))
        except Exception:
            pass

    if not cuda_ok:
        cuda_ok, gpu_name, vram_total, vram_free = _probe_nvidia_smi()

    has_forma = bool(shutil.which("forma-3d") or shutil.which("forma"))
    has_ffmpeg = bool(shutil.which("ffmpeg"))
    has_diffusers = importlib.util.find_spec("diffusers") is not None
    has_pillow = importlib.util.find_spec("PIL") is not None
    has_edge_tts = importlib.util.find_spec("edge_tts") is not None
    worker_url = (
        os.environ.get("BHAASM_MEDIA_WORKER_URL")
        or os.environ.get("ORVIMA_MEDIA_WORKER_URL")
        or ""
    ).strip().rstrip("/")

    if cuda_ok and vram_total >= 6000:
        tier = "gpu_workstation"
    elif cuda_ok and vram_total > 0:
        tier = "gpu_light"
    else:
        tier = "edge_cpu"

    can_local_diffusion = cuda_ok and vram_total >= 6000 and has_diffusers
    can_offload = bool(worker_url)

    modalities: dict[str, dict[str, object]] = {
        "text": {"ready": True, "mode": "local_llm"},
        "3d": {
            "ready": has_forma,
            "mode": "forma_3d" if has_forma else "unavailable",
        },
        "voice": {
            "ready": has_edge_tts,
            "mode": "edge_tts" if has_edge_tts else ("remote_worker" if can_offload else "unavailable"),
        },
        "image": {
            "ready": can_local_diffusion or has_forma or can_offload,
            "mode": (
                "diffusion_cuda"
                if can_local_diffusion
                else ("remote_worker" if can_offload else ("forma_render_only" if has_forma else "unavailable"))
            ),
            "diffusion_local": can_local_diffusion,
        },
        "video": {
            "ready": (can_local_diffusion and has_ffmpeg) or (has_forma and has_ffmpeg) or can_offload,
            "mode": (
                "diffusion_frames_ffmpeg"
                if (can_local_diffusion and has_ffmpeg)
                else ("remote_worker" if can_offload else ("forma_turntable_ffmpeg" if (has_forma and has_ffmpeg) else "unavailable"))
            ),
            "diffusion_local": can_local_diffusion and has_ffmpeg,
        },
    }

    return HostCapabilities(
        hostname=socket.gethostname(),
        os=platform.system(),
        arch=platform.machine(),
        cpu_count=os.cpu_count() or 1,
        ram_gb=_probe_ram_gb(),
        cuda_available=cuda_ok,
        gpu_name=gpu_name,
        vram_total_mb=vram_total,
        vram_free_mb=vram_free,
        has_forma=has_forma,
        has_ffmpeg=has_ffmpeg,
        has_diffusers=has_diffusers,
        has_pillow=has_pillow,
        has_edge_tts=has_edge_tts,
        tier=tier,
        worker_url=worker_url,
        modalities=modalities,
    )
