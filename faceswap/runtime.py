"""ONNX Runtime session factory with CUDA / TensorRT / DirectML / CPU support."""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Dict, List, Tuple

import onnxruntime as ort

from .paths import MODELS_DIR

_preloaded = False


def _preload_cuda_dlls() -> None:
    """onnxruntime-gpu >= 1.21 can load CUDA/cuDNN from the nvidia-* pip wheels."""
    global _preloaded
    if _preloaded:
        return
    _preloaded = True
    preload = getattr(ort, "preload_dlls", None)
    if preload and "CUDAExecutionProvider" in ort.get_available_providers():
        try:
            preload()
        except Exception:
            pass


DEVICE_LABELS = {
    "cuda": "NVIDIA CUDA",
    "tensorrt": "NVIDIA TensorRT (fastest, slow first start)",
    "directml": "DirectML (AMD / Intel / any DX12 GPU)",
    "cpu": "CPU",
}
_DEVICE_TO_EP = {
    "cuda": "CUDAExecutionProvider",
    "tensorrt": "TensorrtExecutionProvider",
    "directml": "DmlExecutionProvider",
    "cpu": "CPUExecutionProvider",
}


def available_devices() -> List[str]:
    eps = ort.get_available_providers()
    return [d for d, ep in _DEVICE_TO_EP.items() if ep in eps]


def best_device() -> str:
    devices = available_devices()
    for d in ("cuda", "directml", "cpu"):
        if d in devices:
            return d
    return "cpu"


def _providers(device: str, gpu_id: int) -> List:
    if device == "tensorrt":
        cache = str(MODELS_DIR / "trt_cache")
        Path(cache).mkdir(parents=True, exist_ok=True)
        return [
            ("TensorrtExecutionProvider", {"device_id": gpu_id, "trt_fp16_enable": True,
                                           "trt_engine_cache_enable": True, "trt_engine_cache_path": cache,
                                           "trt_timing_cache_enable": True, "trt_timing_cache_path": cache}),
            ("CUDAExecutionProvider", {"device_id": gpu_id}),
            "CPUExecutionProvider",
        ]
    if device == "cuda":
        # All input shapes in this app are fixed, so an exhaustive cuDNN search (done once during
        # warm-up) picks the fastest convolution kernels; max workspace allows the faster algorithms.
        return [("CUDAExecutionProvider", {"device_id": gpu_id, "cudnn_conv_algo_search": "EXHAUSTIVE",
                                           "cudnn_conv_use_max_workspace": "1",
                                           "do_copy_in_default_stream": "1",
                                           "arena_extend_strategy": "kSameAsRequested"}),
                "CPUExecutionProvider"]
    if device == "directml":
        return [("DmlExecutionProvider", {"device_id": gpu_id}), "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


class SessionPool:
    """Caches one InferenceSession per (model path, device)."""

    def __init__(self) -> None:
        self._sessions: Dict[Tuple[str, str, int], ort.InferenceSession] = {}
        self._lock = threading.Lock()
        self.device = best_device()
        self.gpu_id = 0

    def configure(self, device: str, gpu_id: int = 0) -> None:
        if device not in available_devices():
            device = best_device()
        if (device, gpu_id) != (self.device, self.gpu_id):
            self.clear()
        self.device, self.gpu_id = device, gpu_id

    def get(self, model_file: Path) -> ort.InferenceSession:
        key = (str(model_file), self.device, self.gpu_id)
        with self._lock:
            sess = self._sessions.get(key)
            if sess is None:
                if self.device in ("cuda", "tensorrt"):
                    _preload_cuda_dlls()
                opts = ort.SessionOptions()
                opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                opts.log_severity_level = 3
                if self.device == "directml":
                    opts.enable_mem_pattern = False
                    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
                sess = ort.InferenceSession(str(model_file), sess_options=opts,
                                            providers=_providers(self.device, self.gpu_id))
                self._sessions[key] = sess
            return sess

    def clear(self) -> None:
        with self._lock:
            self._sessions.clear()


POOL = SessionPool()
