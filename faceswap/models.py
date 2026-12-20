"""Model registry and downloader.

All ONNX files are fetched from the public FaceFusion asset mirrors (GitHub
releases first, Hugging Face as fallback). Licenses are listed per model:
most face-swap weights are research / non-commercial only.
"""
from __future__ import annotations

import os
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from .paths import MODELS_DIR

GITHUB_URL = "https://github.com/facefusion/facefusion-assets/releases/download/{tag}/{file}"
HF_URL = "https://huggingface.co/facefusion/{tag}/resolve/main/{file}"


@dataclass(frozen=True)
class ModelFile:
    tag: str
    file: str
    size_mb: int
    vendor: str
    license: str

    @property
    def path(self) -> Path:
        return MODELS_DIR / self.file

    @property
    def urls(self) -> List[str]:
        return [GITHUB_URL.format(tag=self.tag, file=self.file), HF_URL.format(tag=self.tag, file=self.file)]

    def exists(self) -> bool:
        return self.path.is_file() and self.path.stat().st_size > 0


FILES: Dict[str, ModelFile] = {
    # detection / landmarks / recognition
    "scrfd_2.5g": ModelFile("models-3.0.0", "scrfd_2.5g.onnx", 3, "InsightFace", "Non-Commercial"),
    "yoloface_8n": ModelFile("models-3.0.0", "yoloface_8n.onnx", 12, "derronqi", "GPL-3.0"),
    "arcface_w600k_r50": ModelFile("models-3.0.0", "arcface_w600k_r50.onnx", 166, "InsightFace", "Non-Commercial"),
    "2dfan4": ModelFile("models-3.0.0", "2dfan4.onnx", 93, "breadbread1984", "MIT"),
    "fan_68_5": ModelFile("models-3.0.0", "fan_68_5.onnx", 1, "FaceFusion", "OpenRAIL-M"),
    # masks
    "xseg_1": ModelFile("models-3.1.0", "xseg_1.onnx", 67, "DeepFaceLab", "GPL-3.0"),
    "xseg_2": ModelFile("models-3.1.0", "xseg_2.onnx", 67, "DeepFaceLab", "GPL-3.0"),
    "xseg_3": ModelFile("models-3.2.0", "xseg_3.onnx", 67, "DeepFaceLab", "GPL-3.0"),
    "bisenet_resnet_18": ModelFile("models-3.1.0", "bisenet_resnet_18.onnx", 50, "yakhyo", "MIT"),
    "bisenet_resnet_34": ModelFile("models-3.0.0", "bisenet_resnet_34.onnx", 89, "yakhyo", "MIT"),
    # swappers
    "inswapper_128": ModelFile("models-3.0.0", "inswapper_128.onnx", 529, "InsightFace", "Non-Commercial"),
    "inswapper_128_fp16": ModelFile("models-3.0.0", "inswapper_128_fp16.onnx", 265, "InsightFace", "Non-Commercial"),
    "hyperswap_1a_256": ModelFile("models-3.3.0", "hyperswap_1a_256.onnx", 384, "FaceFusion", "ResearchRAIL"),
    "hyperswap_1b_256": ModelFile("models-3.3.0", "hyperswap_1b_256.onnx", 384, "FaceFusion", "ResearchRAIL"),
    "hyperswap_1c_256": ModelFile("models-3.3.0", "hyperswap_1c_256.onnx", 384, "FaceFusion", "ResearchRAIL"),
    "alphaface_256": ModelFile("models-3.9.0", "alphaface_256.onnx", 530, "AlphaFace", "Non-Commercial"),
    "ghost_1_256": ModelFile("models-3.0.0", "ghost_1_256.onnx", 491, "ai-forever", "Apache-2.0"),
    "ghost_2_256": ModelFile("models-3.0.0", "ghost_2_256.onnx", 704, "ai-forever", "Apache-2.0"),
    "ghost_3_256": ModelFile("models-3.0.0", "ghost_3_256.onnx", 815, "ai-forever", "Apache-2.0"),
    "crossface_ghost": ModelFile("models-3.4.0", "crossface_ghost.onnx", 21, "FaceFusion", "OpenRAIL-M"),
    "simswap_256": ModelFile("models-3.0.0", "simswap_256.onnx", 210, "neuralchen", "Non-Commercial"),
    "crossface_simswap": ModelFile("models-3.4.0", "crossface_simswap.onnx", 21, "FaceFusion", "OpenRAIL-M"),
    # enhancers
    "gpen_bfr_256": ModelFile("models-3.0.0", "gpen_bfr_256.onnx", 72, "yangxy", "Non-Commercial"),
    "gpen_bfr_512": ModelFile("models-3.0.0", "gpen_bfr_512.onnx", 271, "yangxy", "Non-Commercial"),
    "gfpgan_1.4": ModelFile("models-3.0.0", "gfpgan_1.4.onnx", 324, "TencentARC", "Apache-2.0"),
    "codeformer": ModelFile("models-3.0.0", "codeformer.onnx", 359, "sczhou", "S-Lab-1.0"),
    "restoreformer_plus_plus": ModelFile("models-3.0.0", "restoreformer_plus_plus.onnx", 280, "wzhouxiff", "Apache-2.0"),
    # LivePortrait (expression restore: eyes + lips)
    "live_portrait_feature_extractor": ModelFile("models-3.0.0", "live_portrait_feature_extractor.onnx", 3, "KwaiVGI", "MIT"),
    "live_portrait_motion_extractor": ModelFile("models-3.0.0", "live_portrait_motion_extractor.onnx", 107, "KwaiVGI", "MIT"),
    "live_portrait_generator": ModelFile("models-3.0.0", "live_portrait_generator.onnx", 212, "KwaiVGI", "MIT"),
}


@dataclass(frozen=True)
class SwapperSpec:
    key: str
    label: str
    type: str
    template: str
    size: int
    mean: Tuple[float, float, float]
    std: Tuple[float, float, float]
    converter: Optional[str] = None
    note: str = ""

    def files(self) -> List[str]:
        return [self.key] + ([self.converter] if self.converter else [])

    def boost_choices(self) -> List[int]:
        return [s for s in (128, 256, 384, 512, 768) if s >= self.size and s % self.size == 0]


SWAPPERS: Dict[str, SwapperSpec] = {s.key: s for s in [
    SwapperSpec("inswapper_128_fp16", "InSwapper 128 FP16  (fastest, GPU)", "inswapper", "arcface_128", 128, (0, 0, 0), (1, 1, 1),
                note="Best for live use on NVIDIA/AMD GPUs."),
    SwapperSpec("inswapper_128", "InSwapper 128 FP32  (fast, CPU-friendly)", "inswapper", "arcface_128", 128, (0, 0, 0), (1, 1, 1),
                note="Use on CPU or when FP16 gives artifacts."),
    SwapperSpec("hyperswap_1a_256", "HyperSwap 1A 256  (high quality)", "hyperswap", "arcface_128", 256, (.5, .5, .5), (.5, .5, .5),
                note="Native 256 px. Needs a mid-range GPU for 25+ fps."),
    SwapperSpec("hyperswap_1b_256", "HyperSwap 1B 256  (high quality)", "hyperswap", "arcface_128", 256, (.5, .5, .5), (.5, .5, .5)),
    SwapperSpec("hyperswap_1c_256", "HyperSwap 1C 256  (high quality)", "hyperswap", "arcface_128", 256, (.5, .5, .5), (.5, .5, .5)),
    SwapperSpec("alphaface_256", "AlphaFace 256  (newest, heavy)", "alphaface", "arcface_128", 256, (0, 0, 0), (1, 1, 1)),
    SwapperSpec("ghost_2_256", "Ghost 2 256  (Apache-2.0 license)", "ghost", "arcface_112_v1", 256, (.5, .5, .5), (.5, .5, .5),
                converter="crossface_ghost"),
    SwapperSpec("ghost_1_256", "Ghost 1 256", "ghost", "arcface_112_v1", 256, (.5, .5, .5), (.5, .5, .5), converter="crossface_ghost"),
    SwapperSpec("ghost_3_256", "Ghost 3 256", "ghost", "arcface_112_v1", 256, (.5, .5, .5), (.5, .5, .5), converter="crossface_ghost"),
    SwapperSpec("simswap_256", "SimSwap 256", "simswap", "arcface_112_v1", 256, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225),
                converter="crossface_simswap"),
]}


@dataclass(frozen=True)
class EnhancerSpec:
    key: str
    label: str
    template: str
    size: int


ENHANCERS: Dict[str, EnhancerSpec] = {e.key: e for e in [
    EnhancerSpec("gpen_bfr_256", "GPEN-BFR 256  (fastest)", "arcface_128", 256),
    EnhancerSpec("gpen_bfr_512", "GPEN-BFR 512  (sharp)", "ffhq_512", 512),
    EnhancerSpec("gfpgan_1.4", "GFPGAN 1.4  (natural)", "ffhq_512", 512),
    EnhancerSpec("codeformer", "CodeFormer  (strong restore)", "ffhq_512", 512),
    EnhancerSpec("restoreformer_plus_plus", "RestoreFormer++", "ffhq_512", 512),
]}

LIVE_PORTRAIT_FILES = ["live_portrait_feature_extractor", "live_portrait_motion_extractor", "live_portrait_generator"]

ProgressFn = Callable[[str, int, int], None]


def download(key: str, progress: Optional[ProgressFn] = None, cancel: Optional[Callable[[], bool]] = None) -> Path:
    """Download a model file if missing. Tries GitHub, then Hugging Face."""
    mf = FILES[key]
    if mf.exists():
        return mf.path
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    part = mf.path.with_suffix(mf.path.suffix + ".part")
    last_error: Optional[Exception] = None
    for url in mf.urls:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "live-faceswap/1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp, open(part, "wb") as out:
                total = int(resp.headers.get("Content-Length") or 0)
                done = 0
                while True:
                    if cancel and cancel():
                        raise InterruptedError("download cancelled")
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    out.write(chunk)
                    done += len(chunk)
                    if progress:
                        progress(key, done, total)
            if total and part.stat().st_size != total:
                raise IOError(f"incomplete download ({part.stat().st_size} of {total} bytes)")
            os.replace(part, mf.path)
            return mf.path
        except InterruptedError:
            part.unlink(missing_ok=True)
            raise
        except Exception as exc:  # try next mirror
            last_error = exc
            part.unlink(missing_ok=True)
    raise RuntimeError(f"Could not download {mf.file}: {last_error}")


def ensure(keys: List[str], progress: Optional[ProgressFn] = None) -> None:
    for key in keys:
        download(key, progress)


def missing(keys: List[str]) -> List[str]:
    return [k for k in dict.fromkeys(keys) if not FILES[k].exists()]
