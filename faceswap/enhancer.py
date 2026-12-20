"""Face restoration: GPEN-BFR, GFPGAN, CodeFormer, RestoreFormer++."""
from __future__ import annotations

from typing import List, Tuple

import numpy as np

from . import models
from .face_utils import Face, warp_face
from .runtime import POOL


class FaceEnhancer:
    def __init__(self, model: str = "gpen_bfr_256", fidelity: float = 0.5) -> None:
        self.spec = models.ENHANCERS[model]
        self.fidelity = fidelity   # only used by CodeFormer ("weight" input)

    def required_files(self) -> List[str]:
        return [self.spec.key]

    def enhance(self, frame: np.ndarray, face: Face) -> Tuple[np.ndarray, np.ndarray]:
        crop, matrix = warp_face(frame, face.kps, self.spec.template, self.spec.size)
        blob = ((crop[:, :, ::-1].astype(np.float32) / 255.0 - 0.5) / 0.5).transpose(2, 0, 1)[None].astype(np.float32)
        sess = POOL.get(models.FILES[self.spec.key].path)
        feeds = {}
        for inp in sess.get_inputs():
            if inp.name == "input":
                feeds[inp.name] = blob
            elif inp.name == "weight":
                feeds[inp.name] = np.array([self.fidelity], dtype=np.double)
        out = sess.run(None, feeds)[0][0]
        out = ((np.clip(out, -1, 1) + 1) / 2).transpose(1, 2, 0)
        out = (out * 255.0).round().astype(np.uint8)[:, :, ::-1]
        return out, matrix
