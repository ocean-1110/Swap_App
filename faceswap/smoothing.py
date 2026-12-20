"""One-Euro filter for landmark jitter: smooth when still, responsive when moving."""
from __future__ import annotations

import math
from typing import Dict, List, Optional

import numpy as np

from .face_utils import Face, iou


class OneEuro:
    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.05, d_cutoff: float = 1.0) -> None:
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x: Optional[np.ndarray] = None
        self.dx: Optional[np.ndarray] = None
        self.t: Optional[float] = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x: np.ndarray, t: float) -> np.ndarray:
        if self.x is None:
            self.x, self.dx, self.t = x.copy(), np.zeros_like(x), t
            return x
        dt = max(t - self.t, 1e-3)
        dx = (x - self.x) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        self.dx = a_d * dx + (1 - a_d) * self.dx
        cutoff = self.min_cutoff + self.beta * np.abs(self.dx)
        a = self._alpha(cutoff, dt)
        self.x = a * x + (1 - a) * self.x
        self.t = t
        return self.x


class FaceTracker:
    """Matches faces across frames by IoU and smooths their 5-point landmarks."""

    def __init__(self) -> None:
        self.tracks: Dict[int, dict] = {}
        self.next_id = 0
        self.strength = 0.5

    def reset(self) -> None:
        self.tracks.clear()

    def update(self, faces: List[Face], t: float) -> List[Face]:
        if self.strength <= 0:
            return faces
        # strength 0..1 -> min_cutoff 3.0 .. 0.3 Hz (lower = smoother)
        min_cutoff = float(np.interp(self.strength, [0, 1], [3.0, 0.3]))
        alive = {}
        for face in faces:
            best, best_iou = None, 0.3
            for tid, tr in self.tracks.items():
                if tid in alive:
                    continue
                v = iou(face.bbox, tr["bbox"])
                if v > best_iou:
                    best, best_iou = tid, v
            if best is None:
                best = self.next_id
                self.next_id += 1
                tr = {"filter": OneEuro(min_cutoff, beta=0.08)}
            else:
                tr = self.tracks[best]
                tr["filter"].min_cutoff = min_cutoff
            tr["bbox"] = face.bbox
            face.kps = tr["filter"](face.kps.astype(np.float64), t).astype(np.float32)
            face.track_id = best
            alive[best] = tr
        self.tracks = alive
        return faces
