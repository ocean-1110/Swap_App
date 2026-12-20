"""Expression restorer (LivePortrait).

Face swappers tend to "freeze" the eyes and soften the lips. This module takes
the real expression of the camera face (eye blinks, gaze, brows, mouth shape)
and re-applies it to the swapped face with the LivePortrait motion model, so
eye and lip movement follow you exactly.
"""
from __future__ import annotations

from typing import List

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from . import models
from .face_utils import Face, warp_face
from .runtime import POOL

# LivePortrait keypoint indices (21 implicit keypoints)
UPPER_FACE = [1, 2, 6, 10, 11, 12, 13, 15, 16]   # brows, eyes, gaze
LOWER_FACE = [3, 7, 14, 17, 18, 19, 20]          # lips, mouth, jaw
STABLE = [0, 4, 5, 8, 9]                         # head shape: always taken from the swapped face

EXPRESSION_MIN = np.array([[
    [-2.88067125e-02, -8.12731311e-02, -1.70541159e-03], [-4.88598682e-02, -3.32196616e-02, -1.67431499e-04],
    [-6.75425082e-02, -4.28681746e-02, -1.98950816e-04], [-7.23103955e-02, -3.28503326e-02, -7.31324719e-04],
    [-3.87073644e-02, -6.01546466e-02, -5.50269964e-04], [-6.38048723e-02, -2.23840728e-01, -7.13261834e-04],
    [-3.02710701e-02, -3.93195450e-02, -8.24086510e-06], [-2.95799859e-02, -5.39318882e-02, -1.74219604e-04],
    [-2.92359516e-02, -1.53050944e-02, -6.30460854e-05], [-5.56493877e-03, -2.34344602e-02, -1.26858242e-04],
    [-4.37593013e-02, -2.77768299e-02, -2.70503685e-02], [-1.76926646e-02, -1.91676542e-02, -1.15090821e-04],
    [-8.34268332e-03, -3.99775570e-03, -3.27481248e-05], [-3.40162888e-02, -2.81868968e-02, -1.96679524e-04],
    [-2.91855410e-02, -3.97511162e-02, -2.81230678e-05], [-1.50395725e-02, -2.49494594e-02, -9.42573533e-05],
    [-1.67938769e-02, -2.00953931e-02, -4.00750607e-04], [-1.86435618e-02, -2.48535164e-02, -2.74416432e-02],
    [-4.61211195e-03, -1.21660791e-02, -2.93173041e-04], [-4.10017073e-02, -7.43824020e-02, -4.42762971e-02],
    [-1.90370996e-02, -3.74363363e-02, -1.34740388e-02]]], dtype=np.float32)
EXPRESSION_MAX = np.array([[
    [4.46682945e-02, 7.08772913e-02, 4.08344204e-04], [2.14308221e-02, 6.15894832e-02, 4.85319615e-05],
    [3.02363783e-02, 4.45043296e-02, 1.28298725e-05], [3.05869691e-02, 3.79812494e-02, 6.57040102e-04],
    [4.45670523e-02, 3.97259220e-02, 7.10966764e-04], [9.43699256e-02, 9.85926315e-02, 2.02551950e-04],
    [1.61131397e-02, 2.92906128e-02, 3.44733417e-06], [5.23825921e-02, 1.07065082e-01, 6.61510974e-04],
    [2.85718683e-03, 8.32320191e-03, 2.39314613e-04], [2.57947259e-02, 1.60935968e-02, 2.41853559e-05],
    [4.90833223e-02, 3.43903080e-02, 3.22353356e-02], [1.44766076e-02, 3.39248963e-02, 1.42291479e-04],
    [8.75749043e-04, 6.82212645e-03, 2.76097053e-05], [1.86958015e-02, 3.84016186e-02, 7.33085908e-05],
    [2.01714113e-02, 4.90544215e-02, 2.34028921e-05], [2.46518422e-02, 3.29151377e-02, 3.48571630e-05],
    [2.22457591e-02, 1.21796541e-02, 1.56396593e-04], [1.72109623e-02, 3.01626958e-02, 1.36556877e-02],
    [1.83460284e-02, 1.61141958e-02, 2.87440169e-04], [3.57594155e-02, 1.80554688e-01, 2.75554154e-02],
    [2.17450950e-02, 8.66811201e-02, 3.34241726e-02]]], dtype=np.float32)

SIZE = 512
TEMPLATE = "arcface_128"


def _prepare(crop: np.ndarray) -> np.ndarray:
    small = cv2.resize(crop, (SIZE // 2, SIZE // 2), interpolation=cv2.INTER_AREA)
    return (small[:, :, ::-1].astype(np.float32) / 255.0).transpose(2, 0, 1)[None].astype(np.float32)


class ExpressionRestorer:
    def __init__(self, factor: float = 0.8, eyes: bool = True, lips: bool = True) -> None:
        self.factor = factor     # 0..1  (1 = follow camera expression fully)
        self.eyes = eyes
        self.lips = lips

    def required_files(self) -> List[str]:
        return list(models.LIVE_PORTRAIT_FILES)

    def _motion(self, blob: np.ndarray):
        sess = POOL.get(models.FILES["live_portrait_motion_extractor"].path)
        return sess.run(None, {"input": blob})

    def restore(self, original_frame: np.ndarray, swapped_frame: np.ndarray, face: Face):
        """Returns (crop, matrix) of the swapped face carrying the camera face's eye/lip expression."""
        target_crop, _ = warp_face(original_frame, face.kps, TEMPLATE, SIZE)
        temp_crop, matrix = warp_face(swapped_frame, face.kps, TEMPLATE, SIZE)
        target_blob, temp_blob = _prepare(target_crop), _prepare(temp_crop)

        feat = POOL.get(models.FILES["live_portrait_feature_extractor"].path)
        feature_volume = feat.run(None, {"input": temp_blob})[0]
        target_expression = self._motion(target_blob)[5]
        pitch, yaw, roll, scale, translation, temp_expression, points = self._motion(temp_blob)

        rotation = Rotation.from_euler("xyz", [float(np.ravel(pitch)[0]), float(np.ravel(yaw)[0]), float(np.ravel(roll)[0])],
                                       degrees=True).as_matrix().astype(np.float32)
        expr = target_expression.copy()
        if not self.eyes:
            expr[:, UPPER_FACE] = temp_expression[:, UPPER_FACE]
        if not self.lips:
            expr[:, LOWER_FACE] = temp_expression[:, LOWER_FACE]
        expr[:, STABLE] = temp_expression[:, STABLE]
        factor = float(np.interp(self.factor, [0, 1], [0, 1.2]))
        expr = np.clip(expr * factor + temp_expression * (1 - factor), EXPRESSION_MIN, EXPRESSION_MAX)

        source_points = scale * (points @ rotation.T + expr) + translation
        target_points = scale * (points @ rotation.T + temp_expression) + translation
        gen = POOL.get(models.FILES["live_portrait_generator"].path)
        out = gen.run(None, {"feature_volume": feature_volume, "source": source_points.astype(np.float32),
                             "target": target_points.astype(np.float32)})[0][0]
        out = (out.transpose(1, 2, 0).clip(0, 1) * 255.0).astype(np.uint8)[:, :, ::-1]
        if out.shape[0] != SIZE:
            out = cv2.resize(out, (SIZE, SIZE))
        return out, matrix
