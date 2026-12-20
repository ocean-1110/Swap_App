"""Face geometry helpers: alignment templates, warping, paste-back."""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Optional, Tuple

import cv2
import numpy as np

WARP_TEMPLATES = {
    "arcface_112_v1": np.array([[0.35473214, 0.45658929], [0.64526786, 0.45658929], [0.50000000, 0.61154464],
                                [0.37913393, 0.77687500], [0.62086607, 0.77687500]]),
    "arcface_112_v2": np.array([[0.34191607, 0.46157411], [0.65653393, 0.45983393], [0.50022500, 0.64050536],
                                [0.37097589, 0.82469196], [0.63151696, 0.82325089]]),
    "arcface_128": np.array([[0.36167656, 0.40387734], [0.63696719, 0.40235469], [0.50019687, 0.56044219],
                             [0.38710391, 0.72160547], [0.61507734, 0.72034453]]),
    "ffhq_512": np.array([[0.37691676, 0.46864664], [0.62285697, 0.46912813], [0.50123859, 0.61331904],
                          [0.39308822, 0.72541100], [0.61150205, 0.72490465]]),
}


@dataclass
class Face:
    bbox: np.ndarray                    # x1, y1, x2, y2
    score: float
    kps: np.ndarray                     # 5 x 2 landmarks
    landmarks68: Optional[np.ndarray] = None
    embedding: Optional[np.ndarray] = None
    embedding_norm: Optional[np.ndarray] = None
    track_id: int = -1
    extra: dict = field(default_factory=dict)

    @property
    def area(self) -> float:
        return float((self.bbox[2] - self.bbox[0]) * (self.bbox[3] - self.bbox[1]))


def estimate_matrix(kps: np.ndarray, template: str, size: int) -> np.ndarray:
    dst = WARP_TEMPLATES[template] * size
    matrix, _ = cv2.estimateAffinePartial2D(kps.astype(np.float32), dst.astype(np.float32),
                                            method=cv2.RANSAC, ransacReprojThreshold=100)
    return matrix


def warp_face(frame: np.ndarray, kps: np.ndarray, template: str, size: int) -> Tuple[np.ndarray, np.ndarray]:
    matrix = estimate_matrix(kps, template, size)
    crop = cv2.warpAffine(frame, matrix, (size, size), borderMode=cv2.BORDER_REPLICATE, flags=cv2.INTER_AREA)
    return crop, matrix


def scale_kps(kps: np.ndarray, scale: float) -> np.ndarray:
    center = kps[2]
    return (kps - center) * scale + center


def transform_points(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    return cv2.transform(points.reshape(-1, 1, 2).astype(np.float32), matrix).reshape(-1, 2)


def paste_into(frame: np.ndarray, crop: np.ndarray, mask: np.ndarray, matrix: np.ndarray, alpha: float = 1.0) -> None:
    """Blend the processed crop back into `frame` IN PLACE using the inverse affine transform.

    Only the face's bounding region is touched, and the blend is a single OpenCV pass
    (cv2.blendLinear) on uint8 data, which is much cheaper than float numpy math.
    """
    h, w = frame.shape[:2]
    ch, cw = crop.shape[:2]
    inv = cv2.invertAffineTransform(matrix)
    corners = transform_points(np.array([[0, 0], [cw, 0], [cw, ch], [0, ch]], dtype=np.float32), inv)
    x1, y1 = np.clip(np.floor(corners.min(axis=0)).astype(int), 0, [w, h])
    x2, y2 = np.clip(np.ceil(corners.max(axis=0)).astype(int), 0, [w, h])
    pw, ph = int(x2 - x1), int(y2 - y1)
    if pw <= 0 or ph <= 0:
        return
    paste_matrix = inv.copy()
    paste_matrix[0, 2] -= x1
    paste_matrix[1, 2] -= y1
    weight = cv2.warpAffine(mask if mask.dtype == np.float32 else mask.astype(np.float32), paste_matrix, (pw, ph))
    if alpha != 1.0:
        weight *= alpha
    np.clip(weight, 0, 1, out=weight)
    inv_crop = cv2.warpAffine(crop, paste_matrix, (pw, ph), borderMode=cv2.BORDER_REPLICATE)
    region = frame[y1:y2, x1:x2]
    frame[y1:y2, x1:x2] = cv2.blendLinear(inv_crop, region, weight, 1.0 - weight)


def paste_back(frame: np.ndarray, crop: np.ndarray, mask: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Copying variant of paste_into (kept for callers that need the original frame untouched)."""
    out = frame.copy()
    paste_into(out, crop, mask, matrix)
    return out


def to_blob(img: np.ndarray, mean, std) -> np.ndarray:
    """BGR uint8 HWC -> normalised RGB float32 NCHW in one optimised pass where possible."""
    mean = np.asarray(mean, np.float32)
    std = np.asarray(std, np.float32)
    if np.all(std == std[0]):
        # (x/255 - mean) / std  ==  (x - 255*mean) * 1/(255*std)
        return cv2.dnn.blobFromImage(img, 1.0 / (255.0 * float(std[0])), None,
                                     tuple(float(m) * 255.0 for m in mean[::-1]), swapRB=True, crop=False)
    blob = cv2.dnn.blobFromImage(img, 1.0 / 255.0, None, (0, 0, 0), swapRB=True, crop=False)
    return ((blob - mean.reshape(1, 3, 1, 1)) / std.reshape(1, 3, 1, 1)).astype(np.float32)


def from_chw(out: np.ndarray, scale: float = 255.0, offset: float = 0.0) -> np.ndarray:
    """RGB float CHW -> BGR uint8 HWC, computing clip(out*scale+offset) with saturation in one pass."""
    hwc = cv2.merge([np.ascontiguousarray(out[2]), np.ascontiguousarray(out[1]), np.ascontiguousarray(out[0])])
    np.clip(hwc, -offset / scale if scale else 0, (255.0 - offset) / scale if scale else 0, out=hwc)
    return cv2.convertScaleAbs(hwc, alpha=scale, beta=offset)


def box_mask(size: int, blur: float, padding: Tuple[int, int, int, int] = (0, 0, 0, 0)) -> np.ndarray:
    """Soft rectangular mask (cached: it only depends on its parameters). padding = top, right, bottom, left in %."""
    return _box_mask(int(size), round(float(blur), 3), tuple(int(p) for p in padding))


@lru_cache(maxsize=64)
def _box_mask(size: int, blur: float, padding: Tuple[int, int, int, int]) -> np.ndarray:
    blur_amount = int(size * 0.5 * blur)
    blur_area = max(blur_amount // 2, 1)
    mask = np.ones((size, size), np.float32)
    mask[:max(blur_area, int(size * padding[0] / 100)), :] = 0
    mask[-max(blur_area, int(size * padding[2] / 100)):, :] = 0
    mask[:, :max(blur_area, int(size * padding[3] / 100))] = 0
    mask[:, -max(blur_area, int(size * padding[1] / 100)):] = 0
    if blur_amount > 0:
        mask = cv2.GaussianBlur(mask, (0, 0), blur_amount * 0.25)
    mask.setflags(write=False)
    return mask


def soften(mask: np.ndarray, sigma: float = 5) -> np.ndarray:
    return ((cv2.GaussianBlur(mask.clip(0, 1), (0, 0), sigma).clip(0.5, 1) - 0.5) * 2).astype(np.float32)


def landmarks68_to_5(lm: np.ndarray) -> np.ndarray:
    return np.array([lm[36:42].mean(axis=0), lm[42:48].mean(axis=0), lm[30], lm[48], lm[54]], dtype=np.float32)


def iou(a: np.ndarray, b: np.ndarray) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / union) if union > 0 else 0.0
