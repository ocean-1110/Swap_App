"""Face detection (SCRFD / YOLOFace), 68-point landmarks (2DFAN4 / FAN-68-5) and ArcFace embeddings."""
from __future__ import annotations

from functools import lru_cache
from typing import List

import cv2
import numpy as np

from . import models
from .face_utils import Face, estimate_matrix, transform_points, warp_face
from .runtime import POOL


@lru_cache(maxsize=32)
def _anchors(stride: int, num_anchors: int, h: int, w: int) -> np.ndarray:
    y, x = np.mgrid[:h, :w]
    anchors = np.stack((x, y), axis=-1).reshape(-1, 2) * stride
    return np.repeat(anchors, num_anchors, axis=0).astype(np.float32)


class FaceDetector:
    def __init__(self, model: str = "scrfd_2.5g", size: int = 320, score: float = 0.5) -> None:
        self.model, self.size, self.score = model, size, score

    def required_files(self) -> List[str]:
        return [self.model]

    def _prepare(self, frame: np.ndarray):
        h, w = frame.shape[:2]
        scale = min(self.size / h, self.size / w, 1.0)
        resized = cv2.resize(frame, (int(w * scale), int(h * scale))) if scale < 1.0 else frame
        canvas = np.zeros((self.size, self.size, 3), np.uint8)
        canvas[:resized.shape[0], :resized.shape[1]] = resized
        ratio = np.array([w / resized.shape[1], h / resized.shape[0]], np.float32)
        return canvas, ratio

    def detect(self, frame: np.ndarray) -> List[Face]:
        canvas, ratio = self._prepare(frame)
        if self.model == "yoloface_8n":
            boxes, scores, kps = self._yolo(canvas)
        else:
            boxes, scores, kps = self._scrfd(canvas)
        if len(boxes) == 0:
            return []
        boxes = boxes * np.tile(ratio, 2)
        kps = kps * ratio
        xywh = [(float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])) for b in boxes]
        keep = cv2.dnn.NMSBoxes(xywh, [float(s) for s in scores], self.score, 0.4)
        keep = np.array(keep).reshape(-1)
        return [Face(bbox=boxes[i], score=float(scores[i]), kps=kps[i].astype(np.float32)) for i in keep]

    def _scrfd(self, canvas: np.ndarray):
        sess = POOL.get(models.FILES[self.model].path)
        blob = cv2.dnn.blobFromImage(canvas, 1.0 / 128.0, None, (127.5, 127.5, 127.5), swapRB=False, crop=False)
        out = sess.run(None, {sess.get_inputs()[0].name: blob})
        boxes, scores, kps = [], [], []
        for idx, stride in enumerate((8, 16, 32)):
            s = out[idx].reshape(-1)
            keep = np.where(s >= self.score)[0]
            if keep.size == 0:
                continue
            anchors = _anchors(stride, 2, self.size // stride, self.size // stride)
            d = out[idx + 3].reshape(-1, 4) * stride
            k = out[idx + 6].reshape(-1, 10) * stride
            b = np.column_stack([anchors[:, 0] - d[:, 0], anchors[:, 1] - d[:, 1],
                                 anchors[:, 0] + d[:, 2], anchors[:, 1] + d[:, 3]])
            kp = np.stack([anchors[:, None, 0] + k[:, 0::2], anchors[:, None, 1] + k[:, 1::2]], axis=-1)
            boxes.append(b[keep]); scores.append(s[keep]); kps.append(kp[keep])
        if not boxes:
            return np.empty((0, 4)), np.empty(0), np.empty((0, 5, 2))
        return np.concatenate(boxes), np.concatenate(scores), np.concatenate(kps)

    def _yolo(self, canvas: np.ndarray):
        sess = POOL.get(models.FILES[self.model].path)
        blob = cv2.dnn.blobFromImage(canvas, 1.0 / 255.0, None, (0, 0, 0), swapRB=False, crop=False)
        det = np.squeeze(sess.run(None, {sess.get_inputs()[0].name: blob})[0]).T
        b_raw, s_raw, k_raw = det[:, :4], det[:, 4], det[:, 5:]
        keep = np.where(s_raw > self.score)[0]
        if keep.size == 0:
            return np.empty((0, 4)), np.empty(0), np.empty((0, 5, 2))
        b_raw, s_raw, k_raw = b_raw[keep], s_raw[keep], k_raw[keep]
        boxes = np.column_stack([b_raw[:, 0] - b_raw[:, 2] / 2, b_raw[:, 1] - b_raw[:, 3] / 2,
                                 b_raw[:, 0] + b_raw[:, 2] / 2, b_raw[:, 1] + b_raw[:, 3] / 2])
        kps = k_raw.reshape(-1, 5, 3)[:, :, :2]
        return boxes, s_raw, kps


class Landmarker:
    """68-point landmarks. '2dfan4' = accurate CNN, 'fan_68_5' = tiny model estimating 68 points from 5."""

    def __init__(self, model: str = "fan_68_5") -> None:
        self.model = model

    def required_files(self) -> List[str]:
        return [self.model]

    def run(self, frame: np.ndarray, face: Face) -> np.ndarray:
        if self.model == "2dfan4":
            return self._2dfan4(frame, face.bbox)
        return self._fan_68_5(face.kps)

    def _2dfan4(self, frame: np.ndarray, bbox: np.ndarray) -> np.ndarray:
        sess = POOL.get(models.FILES["2dfan4"].path)
        scale = 195 / max(float((bbox[2:] - bbox[:2]).max()), 1.0)
        translation = (256 - (bbox[2:] + bbox[:2]) * scale) * 0.5
        matrix = np.array([[scale, 0, translation[0]], [0, scale, translation[1]]], np.float32)
        crop = cv2.warpAffine(frame, matrix, (256, 256))
        lab = cv2.cvtColor(crop, cv2.COLOR_RGB2Lab)
        if lab[:, :, 0].mean() < 30:
            lab[:, :, 0] = cv2.createCLAHE(clipLimit=2).apply(lab[:, :, 0])
            crop = cv2.cvtColor(lab, cv2.COLOR_Lab2RGB)
        blob = crop.transpose(2, 0, 1).astype(np.float32)[None] / 255.0
        out = sess.run(None, {sess.get_inputs()[0].name: blob})
        lm = out[0][0, :, :2] / 64 * 256
        return transform_points(lm, cv2.invertAffineTransform(matrix))

    def _fan_68_5(self, kps: np.ndarray) -> np.ndarray:
        sess = POOL.get(models.FILES["fan_68_5"].path)
        matrix = estimate_matrix(kps, "ffhq_512", 1)
        norm = transform_points(kps, matrix)
        lm = sess.run(None, {sess.get_inputs()[0].name: norm[None].astype(np.float32)})[0][0]
        return transform_points(lm, cv2.invertAffineTransform(matrix))


class Recognizer:
    """ArcFace w600k r50 identity embedding."""

    def required_files(self) -> List[str]:
        return ["arcface_w600k_r50"]

    def embed(self, frame: np.ndarray, kps: np.ndarray):
        sess = POOL.get(models.FILES["arcface_w600k_r50"].path)
        crop, _ = warp_face(frame, kps, "arcface_112_v2", 112)
        blob = cv2.dnn.blobFromImage(crop, 1.0 / 127.5, None, (127.5, 127.5, 127.5), swapRB=True, crop=False)
        emb = sess.run(None, {sess.get_inputs()[0].name: blob})[0].ravel()
        return emb, emb / np.linalg.norm(emb)
