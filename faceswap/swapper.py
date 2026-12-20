"""Identity face swapper: InSwapper, HyperSwap, AlphaFace, Ghost, SimSwap."""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from . import models
from .face_utils import Face, from_chw, to_blob, warp_face
from .paths import MODELS_DIR
from .runtime import POOL


def _inswapper_emap(model_key: str) -> np.ndarray:
    """InSwapper needs the embedding projected through the 512x512 matrix stored as the graph's
    last initializer. It is identical in the FP16 and FP32 files, so it is extracted once
    (from the smaller file when available) and cached as a .npy."""
    cache = MODELS_DIR / "inswapper_emap.npy"
    if cache.is_file():
        return np.load(cache)
    import gc
    import onnx
    from onnx import numpy_helper
    candidates = [k for k in ("inswapper_128_fp16", "inswapper_128", model_key) if models.FILES[k].exists()]
    model = onnx.load(str(models.FILES[candidates[0]].path))
    emap = numpy_helper.to_array(model.graph.initializer[-1]).astype(np.float32).copy()
    del model
    gc.collect()
    if emap.shape != (512, 512):
        raise RuntimeError(f"unexpected InSwapper emap shape {emap.shape}")
    np.save(cache, emap)
    return emap


class FaceSwapper:
    def __init__(self, model: str = "inswapper_128_fp16", pixel_boost: int = 128, weight: float = 0.5) -> None:
        self.spec = models.SWAPPERS[model]
        self.pixel_boost = pixel_boost if pixel_boost in self.spec.boost_choices() else self.spec.size
        self.weight = weight
        self._emap: Optional[np.ndarray] = None
        self._input_dtype = None

    def required_files(self) -> List[str]:
        return self.spec.files()

    # ---- source identity -------------------------------------------------
    def source_embedding(self, source: Face) -> np.ndarray:
        """Model-specific identity vector for the source face (computed once per source change)."""
        t = self.spec.type
        if t == "alphaface":
            return source.embedding.reshape(1, -1).astype(np.float32)
        if t == "hyperswap":
            return source.embedding_norm.reshape(1, -1).astype(np.float32)
        if t == "inswapper":
            if self._emap is None:
                self._emap = _inswapper_emap(self.spec.key)
            emb = source.embedding.reshape(1, -1)
            return (np.dot(emb, self._emap) / np.linalg.norm(emb)).astype(np.float32)
        # ghost / simswap: convert ArcFace embedding to the model's own identity space
        conv = POOL.get(models.FILES[self.spec.converter].path)
        out = conv.run(None, {conv.get_inputs()[0].name: source.embedding.reshape(-1, 512).astype(np.float32)})[0].ravel()
        if t == "ghost":
            return out.reshape(1, -1).astype(np.float32)
        return (out / np.linalg.norm(out)).reshape(1, -1).astype(np.float32)

    def _balanced(self, source_vec: np.ndarray, target: Face) -> np.ndarray:
        """weight 0.5 = neutral; >0.5 pushes towards the source identity, <0.5 keeps more of the target."""
        w = float(np.interp(self.weight, [0, 1], [0.35, -0.35]))
        if abs(w) < 1e-6 or target.embedding is None:
            return source_vec
        tgt = target.embedding
        if self.spec.type in ("hyperswap", "inswapper", "simswap"):
            tgt = tgt / np.linalg.norm(tgt)
        return (source_vec * (1 - w) + tgt.reshape(1, -1) * w).astype(np.float32)

    def needs_target_embedding(self) -> bool:
        return abs(self.weight - 0.5) > 1e-6

    # ---- swap --------------------------------------------------------------
    def swap(self, frame: np.ndarray, target: Face, source_vec: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Returns the swapped crop (BGR uint8, pixel_boost size) and its affine matrix."""
        size, boost = self.spec.size, self.pixel_boost
        crop, matrix = warp_face(frame, target.kps, self.spec.template, boost)
        n = boost // size
        tiles = crop.reshape(size, n, size, n, 3).transpose(1, 3, 0, 2, 4).reshape(n * n, size, size, 3)
        identity = self._balanced(source_vec, target)
        sess = POOL.get(models.FILES[self.spec.key].path)
        names = [i.name for i in sess.get_inputs()]
        denorm = self.spec.type in ("ghost", "hyperswap")
        std0, mean0 = float(self.spec.std[0]), float(self.spec.mean[0])
        outs = []
        for tile in tiles:
            feeds = {}
            for name in names:
                if name == "source":
                    feeds[name] = identity
                elif name == "target":
                    feeds[name] = to_blob(np.ascontiguousarray(tile), self.spec.mean, self.spec.std)
            out = sess.run(None, feeds)[0][0]
            if denorm:   # model output is normalised: x*std+mean, then *255
                outs.append(from_chw(out, 255.0 * std0, 255.0 * mean0))
            else:
                outs.append(from_chw(out, 255.0, 0.0))
        if n == 1:
            return outs[0], matrix
        swapped = np.stack(outs).reshape(n, n, size, size, 3).transpose(2, 0, 3, 1, 4).reshape(boost, boost, 3)
        return np.ascontiguousarray(swapped), matrix
