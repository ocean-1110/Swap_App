"""Face restoration: GPEN-BFR, GFPGAN, CodeFormer, RestoreFormer++."""
from __future__ import annotations

from typing import List, Tuple

import numpy as np

from . import models
from .face_utils import Face, from_chw, to_blob, warp_face
from .runtime import POOL


class FaceEnhancer:
    def __init__(self, model: str = "gpen_bfr_256", fidelity: float = 0.5) -> None:
        self.spec = models.ENHANCERS[model]
        self.fidelity = fidelity   # only used by CodeFormer ("weight" input)

    def required_files(self) -> List[str]:
        return [self.spec.key]

    def enhance(self, frame: np.ndarray, face: Face) -> Tuple[np.ndarray, np.ndarray]:
        crop, matrix = warp_face(frame, face.kps, self.spec.template, self.spec.size)
        blob = to_blob(crop, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        sess = POOL.get(models.FILES[self.spec.key].path)
        feeds = {}
        for inp in sess.get_inputs():
            if inp.name == "input":
                feeds[inp.name] = blob
            elif inp.name == "weight":
                feeds[inp.name] = np.array([self.fidelity], dtype=np.double)
        out = sess.run(None, feeds)[0][0]
        return from_chw(out, 127.5, 127.5), matrix   # [-1, 1] -> [0, 255]
