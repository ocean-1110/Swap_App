"""Background engine: camera -> analyse -> parallel render workers -> output (virtual camera + preview).

Threads:
  camera   Camera._loop          grabs frames, keeps only the newest
  engine   Engine._run           commands + detection/tracking in frame order, hands frames to workers
  render-N ThreadPoolExecutor    swap / masks / expression / enhance, N frames at the same time
  output   Engine._output_loop   re-orders results, drops stale ones, sends to the virtual camera + preview

With N >= 2 the GPU runs one frame's models while the CPU prepares/blends another, which raises fps
substantially on GPUs. A frame is only taken from the camera when a worker is free, so latency stays low
(old frames are skipped instead of queued).
"""
from __future__ import annotations

import copy
import queue
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Dict, List, Optional

import numpy as np

from .camera import Camera
from .pipeline import Pipeline
from .remote import RemoteClient
from .runtime import POOL
from .settings import Settings
from .vcam import VirtualCamera

CAMERA_KEYS = ("camera", "camera_width", "camera_height", "camera_fps", "mirror")
VCAM_KEYS = ("virtual_cam", "vcam_backend", "output_width", "output_height", "camera_fps")
MODEL_KEYS = ("swapper", "pixel_boost", "detector", "detector_size", "enhance", "enhancer", "expression_restore",
              "mouth_mask", "landmarker", "occlusion", "occluder", "region_mask", "parser", "device", "gpu_id")


def resolve_workers(s: Settings) -> int:
    if s.backend == "remote":
        return 1
    if s.parallel_frames > 0:
        return max(1, min(int(s.parallel_frames), 4))
    return 1 if POOL.device == "cpu" else 2     # auto: CPU already uses all cores per frame


class Engine:
    """The GUI only posts commands and receives callbacks; all heavy work happens on background threads."""

    def __init__(self, on_frame: Callable[[np.ndarray, np.ndarray, Dict], None],
                 on_status: Callable[[str], None], on_error: Callable[[str], None],
                 on_sources: Callable[[int], None], on_running: Callable[[bool], None]) -> None:
        self.on_frame, self.on_status, self.on_error = on_frame, on_status, on_error
        self.on_sources, self.on_running = on_sources, on_running
        self._cmds: "queue.Queue[Callable[[], None]]" = queue.Queue()
        self._out: "queue.Queue[tuple]" = queue.Queue()
        self._alive = True
        self.settings = Settings()
        self.pipeline: Optional[Pipeline] = None
        self.remote = RemoteClient()
        self.camera: Optional[Camera] = None
        self.vcam = VirtualCamera()
        self.streaming = False
        self.preview_busy = threading.Event()   # set while the GUI is still drawing the last preview
        self.workers = 0
        self._executor: Optional[ThreadPoolExecutor] = None
        self._slots = threading.Semaphore(1)
        self._generation = 0                    # bumped on stop: results of an old run are discarded
        self._thread = threading.Thread(target=self._run, name="engine", daemon=True)
        self._out_thread = threading.Thread(target=self._output_loop, name="output", daemon=True)
        self._thread.start()
        self._out_thread.start()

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
        self._out_thread.join(timeout=2)

    # ------------------------------------------------------------- internals
    def _ensure_pipeline(self) -> Pipeline:
        if self.pipeline is None:
            self.pipeline = Pipeline(self.settings)
        return self.pipeline

    def _set_workers(self, n: int) -> None:
        if n == self.workers and self._executor is not None:
            return
        self._drain()
        self._executor = ThreadPoolExecutor(max_workers=n, thread_name_prefix="render")
        self._slots = threading.Semaphore(n)
        self.workers = n

    def _drain(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None

    def _warmup(self) -> None:
        if self.settings.backend != "local" or self.pipeline is None:
            return
        self.on_status("Preparing models for your GPU (first time with a model can take a while)...")
        t = time.perf_counter()
        self.pipeline.warmup(self.settings)
        self.on_status(f"Models ready ({time.perf_counter() - t:.1f} s)")

    def _apply(self, s: Settings) -> None:
        old = self.settings
        self.settings = s
        try:
            if s.backend == "local":
                if self.remote.connected:
                    self._drain()
                    self.remote.close()
                self._ensure_pipeline().apply(s)
                if s.source_images != old.source_images or (self.pipeline.source_face is None and s.source_images):
                    self._set_sources(s.source_images)
                if self.streaming and any(getattr(s, k) != getattr(old, k) for k in MODEL_KEYS):
                    self._warmup()
            elif self.streaming:
                self._drain()
                self._connect_remote()
            if self.streaming:
                self._set_workers(resolve_workers(s))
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
                self._drain()
                self._connect_remote()
                self._set_workers(1)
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
                self._warmup()
            self._open_camera()
            self._set_workers(resolve_workers(self.settings))
            self.streaming = True
            self._update_vcam()
            self.on_running(True)
            self.on_status(f"Running ({self.workers} parallel frame{'s' if self.workers > 1 else ''}, {POOL.device})")
        except Exception as exc:
            self._stop()
            self.on_error(str(exc))

    def _stop(self) -> None:
        self.streaming = False
        self._generation += 1
        if self.camera:
            self.camera.stop()
            self.camera = None
        self._drain()
        self.workers = 0
        self.vcam.stop()
        self.remote.close()
        self.on_running(False)

    def _run_commands(self, block: bool) -> None:
        try:
            while True:
                cmd = self._cmds.get(timeout=0.1) if block else self._cmds.get_nowait()
                block = False
                cmd()
        except queue.Empty:
            pass
        except Exception:
            self.on_error(traceback.format_exc(limit=3))

    def _run(self) -> None:
        seq = 0
        while self._alive:
            self._run_commands(block=not self.streaming)
            if not self.streaming or self.camera is None or self._executor is None:
                continue
            # take a frame only when a worker is free -> old frames are skipped, never queued
            if not self._slots.acquire(timeout=0.05):
                continue
            submitted = False
            try:
                frame, new_seq = self.camera.read(seq, timeout=0.5)
                if frame is None or new_seq == seq:
                    continue
                seq = new_seq
                captured = time.perf_counter()
                s = self.settings
                if s.backend == "remote":
                    faces, detect_ms = None, 0.0
                else:
                    faces, detect_ms = self.pipeline.analyse(frame)
                self._executor.submit(self._render_job, self._generation, seq, captured, frame, faces, detect_ms)
                submitted = True
            except Exception as exc:
                self.on_error(f"Processing error:\n{exc}")
                self._stop()
            finally:
                if not submitted:
                    self._slots.release()

    def _render_job(self, generation: int, seq: int, captured: float, frame: np.ndarray, faces, detect_ms: float) -> None:
        try:
            s = self.settings
            if s.backend == "remote":
                out, timings = self.remote.process(frame, s.remote_jpeg_quality)
            else:
                out, timings = self.pipeline.render(frame, faces)
                timings["detect"] = detect_ms
                timings["total"] = detect_ms + timings.get("render", 0.0)
            self._out.put((generation, seq, captured, frame, out, timings, None))
        except Exception as exc:
            self._out.put((generation, seq, captured, frame, None, None, exc))
        finally:
            self._slots.release()

    def _output_loop(self) -> None:
        last_seq = 0
        last_gen = -1
        fps = 0.0
        last_t = 0.0
        while self._alive:
            try:
                generation, seq, captured, frame, out, timings, exc = self._out.get(timeout=0.2)
            except queue.Empty:
                continue
            if generation != self._generation:
                continue                      # result from a stopped run
            if generation != last_gen:
                last_gen, last_seq, fps, last_t = generation, 0, 0.0, 0.0
            if exc is not None:
                self.on_error(f"Processing error:\n{exc}")
                self.post(self._stop)
                continue
            if seq <= last_seq:
                continue                      # a newer frame was already shown
            last_seq = seq
            try:
                self.vcam.send(out)
            except Exception as e:
                self.vcam.stop()
                self.on_error(f"Virtual camera error: {e}")
            now = time.perf_counter()
            if last_t:
                inst = 1.0 / max(now - last_t, 1e-6)
                fps = inst if not fps else 0.9 * fps + 0.1 * inst
            last_t = now
            timings["fps"] = fps
            timings["latency"] = (now - captured) * 1000
            timings["workers"] = self.workers
            if not self.preview_busy.is_set():
                self.preview_busy.set()
                self.on_frame(frame, out, timings)
