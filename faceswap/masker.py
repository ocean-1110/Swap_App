"""Masks: occlusion (XSeg), face-parsing regions (BiSeNet), landmark areas (mouth / eyes)."""
from __future__ import annotations

from typing import Iterable, List

import cv2
import numpy as np

from . import models
from .face_utils import soften
from .runtime import POOL

REGIONS = {
    "skin": 1, "left-eyebrow": 2, "right-eyebrow": 3, "left-eye": 4, "right-eye": 5, "glasses": 6,
    "nose": 10, "mouth": 11, "upper-lip": 12, "lower-lip": 13,
}
AREAS = {
    "mouth": list(range(48, 68)),
    "inner-mouth": list(range(60, 68)),
    "left-eye": list(range(36, 42)),
    "right-eye": list(range(42, 48)),
}


def occlusion_mask(crop: np.ndarray, model: str = "xseg_1") -> np.ndarray:
    """1 where the face is visible, 0 where something (hand, mic, hair) covers it."""
    sess = POOL.get(models.FILES[model].path)
    blob = cv2.resize(crop, (256, 256))[None].astype(np.float32) / 255.0  # NHWC, BGR
    mask = sess.run(None, {sess.get_inputs()[0].name: blob})[0][0]
    mask = np.squeeze(mask).clip(0, 1).astype(np.float32)
    mask = cv2.resize(mask, crop.shape[:2][::-1])
    return soften(mask, 5)


def region_mask(crop: np.ndarray, regions: Iterable[str], model: str = "bisenet_resnet_34") -> np.ndarray:
    sess = POOL.get(models.FILES[model].path)
    img = cv2.resize(crop, (512, 512))[:, :, ::-1].astype(np.float32) / 255.0
    img = (img - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
    blob = img.transpose(2, 0, 1)[None].astype(np.float32)
    parsed = sess.run(None, {sess.get_inputs()[0].name: blob})[0][0].argmax(0)
    ids = [REGIONS[r] for r in regions if r in REGIONS]
    mask = np.isin(parsed, ids).astype(np.float32)
    mask = cv2.resize(mask, crop.shape[:2][::-1])
    return soften(mask, 5)


def area_mask(size: int, landmarks68: np.ndarray, area: str, dilate: float = 0.0, blur: float = 5.0) -> np.ndarray:
    """Filled convex hull of the landmark points of an area, in crop coordinates."""
    pts = landmarks68[AREAS[area]].astype(np.float32)
    if dilate:
        center = pts.mean(axis=0)
        pts = (pts - center) * (1 + dilate) + center
    hull = cv2.convexHull(pts.astype(np.int32))
    mask = np.zeros((size, size), np.float32)
    cv2.fillConvexPoly(mask, hull, 1.0)
    return soften(mask, max(blur, 0.5))


def combine(masks: List[np.ndarray]) -> np.ndarray:
    return np.minimum.reduce(masks).clip(0, 1) if masks else None
