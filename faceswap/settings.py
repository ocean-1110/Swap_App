"""User settings (persisted to settings.json)."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from typing import List

from .paths import SETTINGS_FILE


@dataclass
class Settings:
    # backend
    backend: str = "local"                 # "local" (free, your PC) | "remote" (paid rented cloud GPU)
    device: str = "auto"                   # auto | cuda | tensorrt | directml | cpu
    gpu_id: int = 0
    remote_url: str = "ws://127.0.0.1:8765"
    remote_token: str = ""
    remote_jpeg_quality: int = 85
    parallel_frames: int = 0               # 0 = auto (2 on GPU, 1 on CPU); frames rendered at the same time

    # camera
    camera: str = "0"                      # device index or a video file path
    camera_width: int = 1280
    camera_height: int = 720
    camera_fps: int = 30
    mirror: bool = True

    # source faces
    source_images: List[str] = field(default_factory=list)

    # detection
    detector: str = "scrfd_2.5g"
    detector_size: int = 320
    detector_score: float = 0.5
    face_mode: str = "largest"             # largest | all
    smoothing: float = 0.5                 # 0 = off, 1 = very smooth

    # swap
    swapper: str = "inswapper_128_fp16"
    pixel_boost: int = 128
    swap_weight: float = 0.5
    color_match: bool = True

    # masks
    mask_blur: float = 0.3
    mask_padding_top: int = 0
    mask_padding_bottom: int = 0
    occlusion: bool = False
    occluder: str = "xseg_1"
    region_mask: bool = False
    parser: str = "bisenet_resnet_18"
    regions: List[str] = field(default_factory=lambda: ["skin", "left-eyebrow", "right-eyebrow", "left-eye", "right-eye",
                                                         "glasses", "nose", "mouth", "upper-lip", "lower-lip"])

    # eyes & lips
    landmarker: str = "fan_68_5"           # fan_68_5 (fast) | 2dfan4 (accurate)
    mouth_mask: bool = False               # keep your real mouth/teeth from the camera
    mouth_mask_size: float = 0.1
    expression_restore: bool = False       # LivePortrait: re-apply real eye + lip movement
    expression_factor: float = 0.8
    expression_eyes: bool = True
    expression_lips: bool = True

    # enhancement
    enhance: bool = False
    enhancer: str = "gpen_bfr_256"
    enhance_blend: float = 0.8
    sharpen: float = 0.0

    # output
    virtual_cam: bool = False
    vcam_backend: str = "obs"              # obs | unitycapture
    output_width: int = 1280
    output_height: int = 720
    show_label: bool = True                # small "AI face swap" label on the output
    label_text: str = "AI face swap"

    @classmethod
    def load(cls) -> "Settings":
        try:
            data = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
            names = {f.name for f in fields(cls)}
            return cls(**{k: v for k, v in data.items() if k in names})
        except Exception:
            return cls()

    def save(self) -> None:
        SETTINGS_FILE.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    def to_dict(self) -> dict:
        return asdict(self)
