"""The live processing pipeline: detect -> track -> swap -> masks -> expression -> enhance -> mouth."""
from __future__ import annotations

import threading
import time
from dataclasses import replace
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from . import masker, models
from .analyser import FaceDetector, Landmarker, Recognizer
from .enhancer import FaceEnhancer
from .expression import ExpressionRestorer
from .face_utils import Face, box_mask, paste_back, transform_points
from .runtime import POOL, best_device
from .settings import Settings
from .smoothing import FaceTracker
from .swapper import FaceSwapper


def read_image(path: str) -> Optional[np.ndarray]:
    """cv2.imread that also works with non-ASCII Windows paths."""
    try:
        data = np.fromfile(path, dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None


def match_color(src: np.ndarray, ref: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Transfer LAB mean/std of `ref` onto `src` inside the weighted face area (fixes skin tone / lighting)."""
    w = weight.astype(np.float32)
    total = w.sum()
    if total < 1:
        return src
    src_lab = cv2.cvtColor(src, cv2.COLOR_BGR2LAB).astype(np.float32)
    ref_lab = cv2.cvtColor(ref, cv2.COLOR_BGR2LAB).astype(np.float32)
    w3 = w[:, :, None]
    s_mean = (src_lab * w3).sum((0, 1)) / total
    r_mean = (ref_lab * w3).sum((0, 1)) / total
    s_std = np.sqrt((((src_lab - s_mean) ** 2) * w3).sum((0, 1)) / total) + 1e-6
    r_std = np.sqrt((((ref_lab - r_mean) ** 2) * w3).sum((0, 1)) / total) + 1e-6
    ratio = np.clip(r_std / s_std, 0.6, 1.6)
    out = (src_lab - s_mean) * ratio + r_mean
    return cv2.cvtColor(out.clip(0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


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
    overlay = frame[y - th - base - 6:y + base + 2, x - 8:x + tw + 8]
    if overlay.size:
        overlay[:] = (overlay * 0.45).astype(np.uint8)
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


class Pipeline:
    def __init__(self, settings: Optional[Settings] = None) -> None:
        self._lock = threading.RLock()
        self.settings = Settings()
        self.tracker = FaceTracker()
        self.recognizer = Recognizer()
        self.source_face: Optional[Face] = None
        self.source_count = 0
        self._source_vec: Optional[np.ndarray] = None
        self._source_vec_model = ""
        self.apply(settings or Settings())

    # ------------------------------------------------------------------ setup
    def apply(self, s: Settings) -> None:
        with self._lock:
            s = replace(s)
            POOL.configure(best_device() if s.device == "auto" else s.device, s.gpu_id)
            self.detector = FaceDetector(s.detector, s.detector_size, s.detector_score)
            self.landmarker = Landmarker(s.landmarker)
            self.swapper = FaceSwapper(s.swapper, s.pixel_boost, s.swap_weight)
            self.enhancer = FaceEnhancer(s.enhancer)
            self.restorer = ExpressionRestorer(s.expression_factor, s.expression_eyes, s.expression_lips)
            self.tracker.strength = s.smoothing
            if s.swapper != self._source_vec_model:
                self._source_vec = None
            self.settings = s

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
            self._source_vec = None
            if not embs:
                self.source_face, self.source_count = None, 0
                return 0
            first.embedding = np.mean(embs, axis=0)
            first.embedding_norm = np.mean(norms, axis=0)
            self.source_face, self.source_count = first, len(embs)
            return len(embs)

    # ---------------------------------------------------------------- process
    def process(self, frame: np.ndarray) -> Tuple[np.ndarray, Dict[str, float]]:
        with self._lock:
            s = self.settings
            timings: Dict[str, float] = {}
            t0 = time.perf_counter()

            faces = self.detector.detect(frame)
            if faces and s.face_mode == "largest":
                faces = [max(faces, key=lambda f: f.area)]
            faces = self.tracker.update(faces, time.perf_counter())
            timings["detect"] = (time.perf_counter() - t0) * 1000

            if self.source_face is None or not faces:
                out = frame.copy()
                if s.show_label and self.source_face is not None:
                    draw_label(out, s.label_text)
                timings["total"] = (time.perf_counter() - t0) * 1000
                timings["faces"] = len(faces)
                return out, timings

            if self._source_vec is None:
                self._source_vec = self.swapper.source_embedding(self.source_face)
                self._source_vec_model = s.swapper

            result = frame
            for face in faces:
                result = self._process_face(frame, result, face, s, timings)

            if s.show_label:
                draw_label(result, s.label_text)
            timings["total"] = (time.perf_counter() - t0) * 1000
            timings["faces"] = len(faces)
            return result, timings

    def _tick(self, timings: Dict[str, float], key: str, start: float) -> float:
        now = time.perf_counter()
        timings[key] = timings.get(key, 0.0) + (now - start) * 1000
        return now

    def _process_face(self, original: np.ndarray, result: np.ndarray, face: Face, s: Settings,
                      timings: Dict[str, float]) -> np.ndarray:
        t = time.perf_counter()
        if s.mouth_mask:
            face.landmarks68 = self.landmarker.run(original, face)
            t = self._tick(timings, "landmarks", t)
        if self.swapper.needs_target_embedding():
            face.embedding, face.embedding_norm = self.recognizer.embed(original, face.kps)
            t = self._tick(timings, "embed", t)

        # 1. identity swap
        swapped, matrix = self.swapper.swap(result, face, self._source_vec)
        size = swapped.shape[0]
        t = self._tick(timings, "swap", t)
        original_crop = cv2.warpAffine(original, matrix, (size, size), borderMode=cv2.BORDER_REPLICATE, flags=cv2.INTER_AREA)
        base = box_mask(size, s.mask_blur, (s.mask_padding_top, 0, s.mask_padding_bottom, 0))
        if s.color_match:
            swapped = match_color(swapped, original_crop, (base > 0.5).astype(np.float32))
        if s.sharpen > 0:
            swapped = sharpen(swapped, s.sharpen)
        masks = [base]
        occlusion = None
        if s.occlusion:
            occlusion = masker.occlusion_mask(original_crop, s.occluder)
            masks.append(occlusion)
        if s.region_mask:
            masks.append(masker.region_mask(swapped, s.regions, s.parser))
        t = self._tick(timings, "mask", t)
        result = paste_back(result, swapped, masker.combine(masks), matrix)

        # 2. eyes & lips: re-apply the real expression (LivePortrait)
        if s.expression_restore:
            crop, m2 = self.restorer.restore(original, result, face)
            m = [box_mask(crop.shape[0], s.mask_blur)]
            if occlusion is not None:
                original_lp = cv2.warpAffine(original, m2, crop.shape[1::-1], borderMode=cv2.BORDER_REPLICATE, flags=cv2.INTER_AREA)
                m.append(masker.occlusion_mask(original_lp, s.occluder))
            result = paste_back(result, crop, masker.combine(m), m2)
            t = self._tick(timings, "expression", t)

        # 3. face restoration
        if s.enhance:
            crop, m3 = self.enhancer.enhance(result, face)
            pasted = paste_back(result, crop, box_mask(crop.shape[0], s.mask_blur), m3)
            result = cv2.addWeighted(result, 1 - s.enhance_blend, pasted, s.enhance_blend, 0)
            t = self._tick(timings, "enhance", t)

        # 4. mouth pass-through: keep your real lips/teeth/tongue for perfect lip sync
        if s.mouth_mask and face.landmarks68 is not None:
            lm_crop = transform_points(face.landmarks68, matrix)
            mouth = masker.area_mask(size, lm_crop, "mouth", dilate=s.mouth_mask_size, blur=size / 40)
            if s.color_match:
                # keep mouth colour coherent with the swapped skin around it
                ring = np.clip(masker.area_mask(size, lm_crop, "mouth", dilate=s.mouth_mask_size + 0.5, blur=1) - mouth, 0, 1)
                current = cv2.warpAffine(result, matrix, (size, size), borderMode=cv2.BORDER_REPLICATE, flags=cv2.INTER_AREA)
                original_crop = match_color(original_crop, current, ring)
            result = paste_back(result, original_crop, mouth, matrix)
            t = self._tick(timings, "mouth", t)
        return result
