"""The live processing pipeline: detect -> track -> swap -> masks -> expression -> enhance -> mouth.

Split in two halves so the engine can run frames in parallel:
  analyse(frame)        detection + tracking. Stateful, must be called in frame order (one thread).
  render(frame, faces)  everything else. Thread-safe: several frames can render at the same time,
                        which keeps the GPU busy while the CPU does pre/post-processing of other frames.
"""
from __future__ import annotations

import copy
import threading
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from . import masker, models
from .analyser import FaceDetector, Landmarker, Recognizer
from .enhancer import FaceEnhancer
from .expression import ExpressionRestorer
from .face_utils import Face, box_mask, paste_into, soften
from .runtime import POOL, best_device
from .settings import Settings
from .smoothing import FaceTracker
from .swapper import FaceSwapper

_STATS = (64, 64)   # colour statistics are computed on a thumbnail: same result, a fraction of the cost


def read_image(path: str) -> Optional[np.ndarray]:
    """cv2.imread that also works with non-ASCII Windows paths."""
    try:
        data = np.fromfile(path, dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None


def _lab_stats(img: np.ndarray, weight: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    lab = cv2.cvtColor(cv2.resize(img, _STATS, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2LAB)
    lab = lab.reshape(-1, 3).astype(np.float32)
    w = cv2.resize(weight.astype(np.float32), _STATS, interpolation=cv2.INTER_AREA).reshape(-1, 1)
    total = float(w.sum())
    if total < 1e-3:
        return np.zeros(3, np.float32), np.ones(3, np.float32), 0.0
    mean = (lab * w).sum(0) / total
    std = np.sqrt((((lab - mean) ** 2) * w).sum(0) / total) + 1e-6
    return mean, std, total


def match_color(src: np.ndarray, ref: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Transfer LAB mean/std of `ref` onto `src` inside the weighted area (fixes skin tone / lighting).

    Statistics come from 64x64 thumbnails; the correction is one cv2.transform pass on uint8 LAB.
    """
    s_mean, s_std, total = _lab_stats(src, weight)
    if total == 0.0:
        return src
    r_mean, r_std, _ = _lab_stats(ref, weight)
    ratio = np.clip(r_std / s_std, 0.6, 1.6)
    m = np.zeros((3, 4), np.float32)
    m[[0, 1, 2], [0, 1, 2]] = ratio
    m[:, 3] = r_mean - s_mean * ratio
    lab = cv2.transform(cv2.cvtColor(src, cv2.COLOR_BGR2LAB), m)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def sharpen(img: np.ndarray, amount: float) -> np.ndarray:
    if amount <= 0:
        return img
    blur = cv2.GaussianBlur(img, (0, 0), 1.2)
    return cv2.addWeighted(img, 1 + amount, blur, -amount, 0)


def draw_label(frame: np.ndarray, text: str) -> None:
    if not text:
        return
    h, w = frame.shape[:2]
    scale = max(h / 1080.0, 0.4)
    thick = max(int(2 * scale), 1)
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8 * scale, thick)
    x, y = w - tw - int(16 * scale), h - int(16 * scale)
    overlay = frame[max(y - th - base - 6, 0):y + base + 2, max(x - 8, 0):x + tw + 8]
    if overlay.size:
        cv2.convertScaleAbs(overlay, overlay, 0.45)
    cv2.putText(frame, text, (x, y - base // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.8 * scale, (255, 255, 255), thick, cv2.LINE_AA)


def required_files(s: Settings) -> List[str]:
    """Model files needed for the given settings."""
    keys = [s.detector, "arcface_w600k_r50"] + models.SWAPPERS[s.swapper].files()
    if s.mouth_mask:
        keys.append(s.landmarker)
    if s.occlusion:
        keys.append(s.occluder)
    if s.region_mask:
        keys.append(s.parser)
    if s.expression_restore:
        keys += models.LIVE_PORTRAIT_FILES
    if s.enhance:
        keys.append(s.enhancer)
    return list(dict.fromkeys(keys))


@dataclass
class _State:
    """Immutable-per-frame snapshot of the configured components (swapped atomically on apply)."""
    settings: Settings
    detector: FaceDetector
    landmarker: Landmarker
    swapper: FaceSwapper
    enhancer: FaceEnhancer
    restorer: ExpressionRestorer
    source_vec: Optional[np.ndarray] = None


class Pipeline:
    def __init__(self, settings: Optional[Settings] = None) -> None:
        self._lock = threading.RLock()
        self.tracker = FaceTracker()
        self.recognizer = Recognizer()
        self.source_face: Optional[Face] = None
        self.source_count = 0
        self._state: Optional[_State] = None
        self.apply(settings or Settings())

    @property
    def settings(self) -> Settings:
        return self._state.settings

    @property
    def detector(self) -> FaceDetector:
        return self._state.detector

    # ------------------------------------------------------------------ setup
    def apply(self, s: Settings) -> None:
        with self._lock:
            s = copy.deepcopy(s)
            POOL.configure(best_device() if s.device == "auto" else s.device, s.gpu_id)
            old = self._state
            state = _State(
                settings=s,
                detector=FaceDetector(s.detector, s.detector_size, s.detector_score),
                landmarker=Landmarker(s.landmarker),
                swapper=FaceSwapper(s.swapper, s.pixel_boost, s.swap_weight),
                enhancer=FaceEnhancer(s.enhancer),
                restorer=ExpressionRestorer(s.expression_factor, s.expression_eyes, s.expression_lips),
            )
            if old is not None and old.settings.swapper == s.swapper:
                state.source_vec = old.source_vec
            self.tracker.strength = s.smoothing
            self._state = state

    def required_files(self, s: Optional[Settings] = None) -> List[str]:
        return required_files(s or self.settings)

    def set_sources(self, paths: List[str]) -> int:
        """Load one or more photos of the same person and average their identity."""
        images = [img for img in (read_image(p) for p in paths) if img is not None]
        return self.set_source_array(images)

    def set_source_array(self, images: List[np.ndarray]) -> int:
        """Same as set_sources but with decoded images (used by the remote server)."""
        with self._lock:
            det = FaceDetector(self.settings.detector, 640, 0.4)
            embs, norms, first = [], [], None
            for img in images:
                faces = det.detect(img)
                if not faces:
                    continue
                face = max(faces, key=lambda f: f.area)
                face.embedding, face.embedding_norm = self.recognizer.embed(img, face.kps)
                embs.append(face.embedding)
                norms.append(face.embedding_norm)
                first = first or face
            self._state.source_vec = None
            if not embs:
                self.source_face, self.source_count = None, 0
                return 0
            first.embedding = np.mean(embs, axis=0)
            first.embedding_norm = np.mean(norms, axis=0)
            self.source_face, self.source_count = first, len(embs)
            return len(embs)

    def warmup(self, s: Optional[Settings] = None) -> None:
        """Load every needed model and run it once on dummy data.

        Avoids a multi-second stall on the first live frames (session creation, cuDNN algorithm
        search, TensorRT engine build) and after changing models.
        """
        s = s or self.settings
        dtypes = {"tensor(float)": np.float32, "tensor(float16)": np.float16,
                  "tensor(double)": np.float64, "tensor(int64)": np.int64}
        for key in required_files(s):
            try:
                sess = POOL.get(models.FILES[key].path)
                feeds = {}
                for inp in sess.get_inputs():
                    shape = [d if isinstance(d, int) and d > 0 else 1 for d in inp.shape]
                    if key == s.detector and len(shape) == 4:
                        shape[2] = shape[3] = s.detector_size
                    feeds[inp.name] = np.zeros(shape, dtypes.get(inp.type, np.float32))
                for _ in range(2):
                    sess.run(None, feeds)
            except Exception:
                pass   # warm-up is best effort; real errors surface on the first real frame
        st = self._state
        if self.source_face is not None and st.source_vec is None:
            st.source_vec = st.swapper.source_embedding(self.source_face)

    # ---------------------------------------------------------------- process
    def analyse(self, frame: np.ndarray) -> Tuple[List[Face], float]:
        """Detect + track faces. Call in frame order from a single thread."""
        t0 = time.perf_counter()
        st = self._state
        faces = st.detector.detect(frame)
        if faces and st.settings.face_mode == "largest":
            faces = [max(faces, key=lambda f: f.area)]
        faces = self.tracker.update(faces, time.perf_counter())
        return faces, (time.perf_counter() - t0) * 1000

    def render(self, frame: np.ndarray, faces: List[Face]) -> Tuple[np.ndarray, Dict[str, float]]:
        """Swap + post-process the given faces. Thread-safe."""
        t0 = time.perf_counter()
        st = self._state
        s = st.settings
        timings: Dict[str, float] = {"faces": len(faces)}
        result = frame.copy()                 # the only full-frame copy; every stage pastes into it
        source_face = self.source_face
        if source_face is not None and faces:
            vec = st.source_vec
            if vec is None:
                with self._lock:
                    if st.source_vec is None:
                        st.source_vec = st.swapper.source_embedding(source_face)
                    vec = st.source_vec
            for face in faces:
                self._render_face(st, frame, result, face, vec, timings)
        if s.show_label and source_face is not None:
            draw_label(result, s.label_text)
        timings["render"] = (time.perf_counter() - t0) * 1000
        return result, timings

    def process(self, frame: np.ndarray) -> Tuple[np.ndarray, Dict[str, float]]:
        """analyse + render in one call (used by the remote server and tests)."""
        faces, detect_ms = self.analyse(frame)
        out, timings = self.render(frame, faces)
        timings["detect"] = detect_ms
        timings["total"] = detect_ms + timings["render"]
        return out, timings

    @staticmethod
    def _tick(timings: Dict[str, float], key: str, start: float) -> float:
        now = time.perf_counter()
        timings[key] = timings.get(key, 0.0) + (now - start) * 1000
        return now

    def _render_face(self, st: _State, original: np.ndarray, result: np.ndarray, face: Face,
                     source_vec: np.ndarray, timings: Dict[str, float]) -> None:
        s = st.settings
        t = time.perf_counter()
        landmarks = None
        if s.mouth_mask:
            landmarks = st.landmarker.run(original, face)
            t = self._tick(timings, "landmarks", t)
        if st.swapper.needs_target_embedding():
            face = copy.copy(face)
            face.embedding, face.embedding_norm = self.recognizer.embed(original, face.kps)
            t = self._tick(timings, "embed", t)

        # 1. identity swap
        swapped, matrix = st.swapper.swap(original, face, source_vec)
        size = swapped.shape[0]
        t = self._tick(timings, "swap", t)
        base = box_mask(size, s.mask_blur, (s.mask_padding_top, 0, s.mask_padding_bottom, 0))
        need_original_crop = s.color_match or s.occlusion
        original_crop = cv2.warpAffine(original, matrix, (size, size), borderMode=cv2.BORDER_REPLICATE,
                                       flags=cv2.INTER_AREA) if need_original_crop else None
        if s.color_match:
            swapped = match_color(swapped, original_crop, base)
        if s.sharpen > 0:
            swapped = sharpen(swapped, s.sharpen)
        mask = base
        occlusion = None
        if s.occlusion:
            occlusion = masker.occlusion_mask(original_crop, s.occluder)
            mask = np.minimum(mask, occlusion)
        if s.region_mask:
            mask = np.minimum(mask, masker.region_mask(swapped, s.regions, s.parser))
        paste_into(result, swapped, mask, matrix)
        t = self._tick(timings, "blend", t)

        # 2. eyes & lips: re-apply the real expression (LivePortrait)
        if s.expression_restore:
            crop, m2 = st.restorer.restore(original, result, face)
            m = box_mask(crop.shape[0], s.mask_blur)
            if occlusion is not None:
                original_lp = cv2.warpAffine(original, m2, crop.shape[1::-1], borderMode=cv2.BORDER_REPLICATE,
                                             flags=cv2.INTER_AREA)
                m = np.minimum(m, masker.occlusion_mask(original_lp, s.occluder))
            paste_into(result, crop, m, m2)
            t = self._tick(timings, "expression", t)

        # 3. face restoration (blend folded into the paste weight: no full-frame blend)
        if s.enhance and s.enhance_blend > 0:
            crop, m3 = st.enhancer.enhance(result, face)
            paste_into(result, crop, box_mask(crop.shape[0], s.mask_blur), m3, alpha=s.enhance_blend)
            t = self._tick(timings, "enhance", t)

        # 4. mouth pass-through: keep your real lips/teeth/tongue for perfect lip sync
        if s.mouth_mask and landmarks is not None:
            self._paste_mouth(original, result, landmarks, s)
            self._tick(timings, "mouth", t)

    @staticmethod
    def _paste_mouth(original: np.ndarray, result: np.ndarray, landmarks: np.ndarray, s: Settings) -> None:
        """Blend the camera's real mouth into `result`, working only inside the mouth's bounding box."""
        h, w = result.shape[:2]
        pts = landmarks[masker.AREAS["mouth"]].astype(np.float32)
        center = pts.mean(axis=0)
        mouth_w = float(np.ptp(pts[:, 0])) + 1.0
        inner = (pts - center) * (1 + s.mouth_mask_size) + center
        outer = (pts - center) * (1 + s.mouth_mask_size + 0.5) + center
        sigma = max(mouth_w * 0.06, 1.0)
        pad = int(sigma * 3) + 2
        x1, y1 = np.floor(outer.min(axis=0)).astype(int) - pad
        x2, y2 = np.ceil(outer.max(axis=0)).astype(int) + pad
        x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, w), min(y2, h)
        if x2 - x1 < 4 or y2 - y1 < 4:
            return
        offset = np.array([x1, y1], np.float32)
        rw, rh = x2 - x1, y2 - y1
        mouth = np.zeros((rh, rw), np.float32)
        cv2.fillConvexPoly(mouth, cv2.convexHull((inner - offset).astype(np.int32)), 1.0)
        mouth = soften(mouth, sigma)
        orig_roi = original[y1:y2, x1:x2]
        res_roi = result[y1:y2, x1:x2]
        if s.color_match:
            # match the real mouth to the swapped skin around it
            ring = np.zeros((rh, rw), np.float32)
            cv2.fillConvexPoly(ring, cv2.convexHull((outer - offset).astype(np.int32)), 1.0)
            ring = np.clip(ring - mouth, 0, 1)
            orig_roi = match_color(orig_roi, res_roi, ring)
        result[y1:y2, x1:x2] = cv2.blendLinear(orig_roi, res_roi, mouth, 1.0 - mouth)
