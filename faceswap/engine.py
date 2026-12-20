"""Background engine thread: camera -> pipeline (local or remote) -> virtual camera + preview."""
from __future__ import annotations

import queue
import threading
import time
import traceback
import copy
from typing import Callable, Dict, List, Optional

import numpy as np

from .camera import Camera
from .pipeline import Pipeline
from .remote import RemoteClient
from .settings import Settings
from .vcam import VirtualCamera

CAMERA_KEYS = ("camera", "camera_width", "camera_height", "camera_fps", "mirror")
VCAM_KEYS = ("virtual_cam", "vcam_backend", "output_width", "output_height", "camera_fps")


class Engine:
    """All heavy work happens on this thread; the GUI only posts commands and receives callbacks."""

    def __init__(self, on_frame: Callable[[np.ndarray, np.ndarray, Dict], None],
                 on_status: Callable[[str], None], on_error: Callable[[str], None],
                 on_sources: Callable[[int], None], on_running: Callable[[bool], None]) -> None:
        self.on_frame, self.on_status, self.on_error = on_frame, on_status, on_error
        self.on_sources, self.on_running = on_sources, on_running
        self._cmds: "queue.Queue[Callable[[], None]]" = queue.Queue()
        self._alive = True
        self.settings = Settings()
        self.pipeline: Optional[Pipeline] = None
        self.remote = RemoteClient()
        self.camera: Optional[Camera] = None
        self.vcam = VirtualCamera()
        self.streaming = False
        self.preview_busy = threading.Event()   # set by GUI while it is still drawing the last preview
        self._thread = threading.Thread(target=self._run, name="engine", daemon=True)
        self._thread.start()

    # ------------------------------------------------------------- commands
    def post(self, fn: Callable[[], None]) -> None:
        self._cmds.put(fn)

    def apply_settings(self, s: Settings) -> None:
        s = copy.deepcopy(s)
        self.post(lambda: self._apply(s))

    def set_sources(self, paths: List[str]) -> None:
        paths = list(paths)
        self.post(lambda: self._set_sources(paths))

    def start(self) -> None:
        self.post(self._start)

    def stop(self) -> None:
        self.post(self._stop)

    def shutdown(self) -> None:
        self.post(self._stop)
        self._alive = False
        self._thread.join(timeout=5)

    # ------------------------------------------------------------- internals
    def _ensure_pipeline(self) -> Pipeline:
        if self.pipeline is None:
            self.pipeline = Pipeline(self.settings)
        return self.pipeline

    def _apply(self, s: Settings) -> None:
        old = self.settings
        self.settings = s
        try:
            if s.backend == "local":
                if self.remote.connected:
                    self.remote.close()
                self._ensure_pipeline().apply(s)
                if s.source_images != old.source_images or self.pipeline.source_face is None and s.source_images:
                    self._set_sources(s.source_images)
            elif self.streaming:
                self._connect_remote()
            if self.streaming and any(getattr(s, k) != getattr(old, k) for k in CAMERA_KEYS):
                self._open_camera()
            if self.streaming and any(getattr(s, k) != getattr(old, k) for k in VCAM_KEYS):
                self._update_vcam()
        except Exception as exc:
            self.on_error(f"Could not apply settings:\n{exc}")

    def _set_sources(self, paths: List[str]) -> None:
        self.settings.source_images = list(paths)
        if self.settings.backend == "remote":
            if self.streaming:
                self._connect_remote()
            self.on_sources(len(paths))
            return
        self.on_status("Analysing source photos...")
        try:
            n = self._ensure_pipeline().set_sources(paths)
            self.on_sources(n)
            self.on_status(f"Source identity ready ({n} photo{'s' if n != 1 else ''} with a face)" if n else
                           "No face found in the source photos")
        except Exception as exc:
            self.on_error(f"Could not load source photos:\n{exc}")

    def _connect_remote(self) -> None:
        self.on_status(f"Connecting to remote GPU {self.settings.remote_url} ...")
        self.remote.connect(self.settings, self.settings.source_images)
        self.on_sources(self.remote.sources)
        self.on_status(f"Remote GPU ready ({self.remote.device}), {self.remote.sources} source photo(s)")

    def _open_camera(self) -> None:
        if self.camera:
            self.camera.stop()
        s = self.settings
        self.camera = Camera(s.camera, s.camera_width, s.camera_height, s.camera_fps, s.mirror)
        if not self.camera.start():
            err = self.camera.error
            self.camera = None
            raise RuntimeError(err)

    def _update_vcam(self) -> None:
        s = self.settings
        if s.virtual_cam:
            if not self.vcam.active or self.vcam.size != (s.output_width, s.output_height):
                if self.vcam.start(s.output_width, s.output_height, s.camera_fps, s.vcam_backend):
                    self.on_status(f"Virtual camera on: {self.vcam.device}")
                else:
                    self.on_error("Virtual camera failed:\n" + self.vcam.error)
        else:
            self.vcam.stop()

    def _start(self) -> None:
        if self.streaming:
            return
        try:
            if self.settings.backend == "remote":
                self._connect_remote()
            else:
                self._ensure_pipeline().apply(self.settings)
                if self.pipeline.source_face is None and self.settings.source_images:
                    self._set_sources(self.settings.source_images)
            self._open_camera()
            self.streaming = True
            self._update_vcam()
            self.on_running(True)
            self.on_status("Running")
        except Exception as exc:
            self._stop()
            self.on_error(str(exc))

    def _stop(self) -> None:
        self.streaming = False
        if self.camera:
            self.camera.stop()
            self.camera = None
        self.vcam.stop()
        self.remote.close()
        self.on_running(False)

    def _run(self) -> None:
        seq = 0
        fps = 0.0
        last = time.perf_counter()
        while self._alive:
            try:
                while True:
                    cmd = self._cmds.get_nowait() if self.streaming else self._cmds.get(timeout=0.1)
                    cmd()
            except queue.Empty:
                pass
            except Exception:
                self.on_error(traceback.format_exc(limit=3))
            if not self.streaming or self.camera is None:
                continue
            frame, new_seq = self.camera.read(seq, timeout=0.5)
            if frame is None or new_seq == seq:
                continue
            seq = new_seq
            try:
                s = self.settings
                if s.backend == "remote":
                    out, timings = self.remote.process(frame, s.remote_jpeg_quality)
                else:
                    out, timings = self.pipeline.process(frame)
            except Exception as exc:
                self.on_error(f"Processing error:\n{exc}")
                self._stop()
                continue
            if self.vcam.active:
                try:
                    self.vcam.send(out)
                except Exception as exc:
                    self.vcam.stop()
                    self.on_error(f"Virtual camera error: {exc}")
            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - last, 1e-6)) if fps else 1.0 / max(now - last, 1e-6)
            last = now
            timings["fps"] = fps
            if not self.preview_busy.is_set():
                self.preview_busy.set()
                self.on_frame(frame, out, timings)
