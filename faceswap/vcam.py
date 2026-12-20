"""Virtual camera output so Zoom / Discord / Teams / OBS can pick the swapped video as a webcam.

Uses pyvirtualcam with either the OBS Virtual Camera driver (installed with OBS
Studio 28+) or the Unity Capture driver.
"""
from __future__ import annotations

import threading
from typing import Optional

import cv2
import numpy as np


class VirtualCamera:
    def __init__(self) -> None:
        self._cam = None
        self.size = (0, 0)
        self.error = ""
        self.device = ""
        self._lock = threading.Lock()   # start/stop (engine thread) vs send (output thread)

    @property
    def active(self) -> bool:
        return self._cam is not None

    def start(self, width: int, height: int, fps: int, backend: str = "obs") -> bool:
        self.stop()
        with self._lock:
            return self._start(width, height, fps, backend)

    def _start(self, width: int, height: int, fps: int, backend: str) -> bool:
        try:
            import pyvirtualcam
            self._cam = pyvirtualcam.Camera(width=width, height=height, fps=fps, backend=backend,
                                            fmt=pyvirtualcam.PixelFormat.BGR)
            self.size = (width, height)
            self.device = self._cam.device
            self.error = ""
            return True
        except Exception as exc:
            self._cam = None
            self.error = (f"{exc}\n\nInstall OBS Studio (it ships the 'OBS Virtual Camera' driver) "
                          "or the Unity Capture driver, then try again.")
            return False

    def send(self, frame: np.ndarray) -> None:
        with self._lock:
            if self._cam is None:
                return
            w, h = self.size
            if frame.shape[1] != w or frame.shape[0] != h:
                frame = letterbox(frame, w, h)
            self._cam.send(frame)

    def stop(self) -> None:
        with self._lock:
            if self._cam is not None:
                try:
                    self._cam.close()
                except Exception:
                    pass
            self._cam = None


def letterbox(frame: np.ndarray, w: int, h: int) -> np.ndarray:
    fh, fw = frame.shape[:2]
    scale = min(w / fw, h / fh)
    nw, nh = int(fw * scale), int(fh * scale)
    resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    canvas = np.zeros((h, w, 3), np.uint8)
    x, y = (w - nw) // 2, (h - nh) // 2
    canvas[y:y + nh, x:x + nw] = resized
    return canvas
