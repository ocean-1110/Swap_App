"""Webcam / video capture in a background thread that always keeps only the newest frame."""
from __future__ import annotations

import sys
import threading
import time
from typing import List, Optional, Tuple

import cv2
import numpy as np


def list_cameras(max_probe: int = 6) -> List[Tuple[str, str]]:
    """Returns [(id, display name)]. Uses DirectShow names on Windows when pygrabber is installed."""
    if sys.platform == "win32":
        try:
            from pygrabber.dshow_graph import FilterGraph
            names = FilterGraph().get_input_devices()
            return [(str(i), f"{i}: {n}") for i, n in enumerate(names)]
        except Exception:
            pass
    found = []
    for i in range(max_probe):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY)
        if cap.isOpened():
            found.append((str(i), f"{i}: Camera {i}"))
        cap.release()
    return found


class Camera:
    def __init__(self, source: str, width: int, height: int, fps: int, mirror: bool = True) -> None:
        self.source, self.width, self.height, self.fps, self.mirror = source, width, height, fps, mirror
        self._cap: Optional[cv2.VideoCapture] = None
        self._frame: Optional[np.ndarray] = None
        self._seq = 0
        self._cond = threading.Condition()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self.is_file = not source.strip().isdigit()
        self.error = ""

    def start(self) -> bool:
        if self.is_file:
            cap = cv2.VideoCapture(self.source)
        else:
            idx = int(self.source)
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW) if sys.platform == "win32" else cv2.VideoCapture(idx)
            if not cap.isOpened() and sys.platform == "win32":
                cap = cv2.VideoCapture(idx, cv2.CAP_MSMF)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                cap.set(cv2.CAP_PROP_FPS, self.fps)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not cap.isOpened():
            self.error = f"Cannot open camera/video '{self.source}'"
            return False
        self._cap = cap
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="camera", daemon=True)
        self._thread.start()
        return True

    def _loop(self) -> None:
        file_fps = self._cap.get(cv2.CAP_PROP_FPS) or 30 if self.is_file else 0
        next_t = time.perf_counter()
        while self._running:
            ok, frame = self._cap.read()
            if not ok:
                if self.is_file:
                    self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                time.sleep(0.01)
                continue
            if self.mirror:
                frame = cv2.flip(frame, 1)
            with self._cond:
                self._frame = frame
                self._seq += 1
                self._cond.notify_all()
            if self.is_file:   # play video files in real time
                next_t += 1.0 / file_fps
                delay = next_t - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
                else:
                    next_t = time.perf_counter()

    def read(self, last_seq: int, timeout: float = 1.0) -> Tuple[Optional[np.ndarray], int]:
        """Block until a frame newer than last_seq is available."""
        with self._cond:
            if self._seq == last_seq:
                self._cond.wait(timeout)
            return self._frame, self._seq

    def stop(self) -> None:
        self._running = False
        if self._thread:
            self._thread.join(timeout=2)
        if self._cap:
            self._cap.release()
        self._cap = None
