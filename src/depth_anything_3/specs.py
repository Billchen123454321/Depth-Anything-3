# Copyright (c) 2025 ByteDance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional
import numpy as np
import torch


@dataclass
class Gaussians:
    """3DGS parameters, all in world space"""

    means: torch.Tensor  # world points, "batch gaussian dim"
    scales: torch.Tensor  # scales_std, "batch gaussian 3"
    rotations: torch.Tensor  # world_quat_wxyz, "batch gaussian 4"
    harmonics: torch.Tensor  # world SH, "batch gaussian 3 d_sh"
    opacities: torch.Tensor  # opacity | opacity SH, "batch gaussian" | "batch gaussian 1 d_sh"


@dataclass
class Prediction:
    depth: np.ndarray  # N, H, W
    is_metric: int
    sky: np.ndarray | None = None  # N, H, W
    conf: np.ndarray | None = None  # N, H, W
    extrinsics: np.ndarray | None = None  # N, 4, 4
    intrinsics: np.ndarray | None = None  # N, 3, 3
    processed_images: np.ndarray | None = None  # N, H, W, 3 - processed images for visualization
    gaussians: Gaussians | None = None  # 3D gaussians
    aux: dict[str, Any] = None  #
    scale_factor: Optional[float] = None  # metric scale

    def workspace_weights(
        self,
        *,
        metric_depth_m: np.ndarray | None = None,
        distance_m: float = 1.5,
        transition_m: float = 0.5,
        far_weight: float = 0.1,
    ) -> np.ndarray:
        """Return grasp-planning weights from calibrated optical-axis depth in meters.

        The transition is centered on distance_m. Supply metric_depth_m when the
        prediction's depth is relative and a calibrated estimate is available.
        """
        if metric_depth_m is None:
            if not self.is_metric:
                raise ValueError("Workspace weights require calibrated depth in meters")
            metric_depth_m = self.depth
        if (not np.isfinite(distance_m) or not np.isfinite(transition_m)
                or not 0 < transition_m < 2 * distance_m or not 0 <= far_weight <= 1):
            raise ValueError("Invalid workspace distance, transition, or far weight")
        depth = np.asarray(metric_depth_m, dtype=np.float32)
        if depth.shape != self.depth.shape:
            raise ValueError("Metric depth must match the prediction grid")
        valid = np.isfinite(depth) & (depth > 0)
        near = distance_m - 0.5 * transition_m
        fade = np.clip((depth - near) / transition_m, 0, 1)
        return np.where(valid, 1 - (1 - far_weight) * fade, 0)
