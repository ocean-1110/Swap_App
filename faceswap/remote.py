"""Remote GPU backend (the "paid" option).

Run `python -m faceswap.server` on a rented cloud GPU (RunPod, Vast.ai, Lambda,
AWS g5, ...). The Windows app then streams camera frames to it and receives
swapped frames back, so a laptop without a strong GPU can still use the
heavy, high-quality models (HyperSwap + expression restore + enhancer).

Protocol (WebSocket):
  client -> server  text   {"type": "config", "token": str, "settings": {...}, "sources": [base64 jpeg, ...]}
  server -> client  text   {"type": "ready", "sources": int, "device": str} | {"type": "error", "message": str}
  client -> server  binary JPEG frame
  server -> client  binary 4-byte big-endian header length + JSON timings + JPEG frame
"""
from __future__ import annotations

import base64
import json
import struct
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .settings import Settings

LOCAL_ONLY_KEYS = {"backend", "device", "gpu_id", "remote_url", "remote_token", "remote_jpeg_quality", "camera",
                   "camera_width", "camera_height", "camera_fps", "mirror", "source_images", "virtual_cam",
                   "vcam_backend", "output_width", "output_height"}


def encode_jpeg(frame: np.ndarray, quality: int) -> bytes:
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    return buf.tobytes() if ok else b""


def decode_jpeg(data: bytes) -> Optional[np.ndarray]:
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


class RemoteClient:
    def __init__(self) -> None:
        self._ws = None
        self.device = ""
        self.sources = 0

    def connect(self, s: Settings, source_paths: List[str]) -> None:
        from websockets.sync.client import connect
        from .pipeline import read_image
        self.close()
        self._ws = connect(s.remote_url, max_size=None, compression=None, open_timeout=15)
        sources = []
        for p in source_paths:
            img = read_image(p)
            if img is not None:
                sources.append(base64.b64encode(encode_jpeg(img, 95)).decode("ascii"))
        settings = {k: v for k, v in s.to_dict().items() if k not in LOCAL_ONLY_KEYS}
        self._ws.send(json.dumps({"type": "config", "token": s.remote_token, "settings": settings, "sources": sources}))
        reply = json.loads(self._ws.recv(timeout=600))   # first run may download models on the server
        if reply.get("type") != "ready":
            self.close()
            raise RuntimeError(reply.get("message", "remote server refused the configuration"))
        self.device = reply.get("device", "")
        self.sources = int(reply.get("sources", 0))

    @property
    def connected(self) -> bool:
        return self._ws is not None

    def process(self, frame: np.ndarray, quality: int) -> Tuple[np.ndarray, Dict[str, float]]:
        t0 = time.perf_counter()
        self._ws.send(encode_jpeg(frame, quality))
        data = self._ws.recv(timeout=10)
        n = struct.unpack(">I", data[:4])[0]
        timings = json.loads(data[4:4 + n].decode("utf-8"))
        out = decode_jpeg(data[4 + n:])
        timings["network"] = (time.perf_counter() - t0) * 1000 - timings.get("total", 0)
        return (out if out is not None else frame), timings

    def close(self) -> None:
        if self._ws is not None:
            try:
                self._ws.close()
            except Exception:
                pass
        self._ws = None
