"""Read GR00T simulation windows for DA3 depth and ray supervision."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Collection, Sequence
from dataclasses import dataclass
import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from depth_anything_3.utils.geometry import affine_inverse
from depth_anything_3.utils.io.input_processor import InputProcessor


def first_view_extrinsics(extrinsics_w2c: torch.Tensor) -> torch.Tensor:
    """Express world-to-camera transforms in the first view's coordinate system."""
    return extrinsics_w2c @ affine_inverse(extrinsics_w2c[..., :1, :, :])


def camera_ray_map(
    intrinsics: torch.Tensor,
    extrinsics_w2c: torch.Tensor,
    image_hw: tuple[int, int],
    ray_hw: tuple[int, int] | None = None,
) -> torch.Tensor:
    """Return [..., H_ray, W_ray, 6] in DA3's direction-then-origin order.

    Intrinsics use integer pixel centers in the image grid. Rays on a coarser grid
    pass through the image-space centers of its cells. Directions are unnormalized
    so multiplying by optical-axis depth gives the displacement from the origin.
    """
    height, width = image_hw
    ray_height, ray_width = ray_hw if ray_hw is not None else image_hw
    if min(height, width, ray_height, ray_width) <= 0:
        raise ValueError("Image and ray grid dimensions must be positive")
    device = extrinsics_w2c.device
    with torch.autocast(device_type=device.type, enabled=False):
        y = (torch.arange(ray_height, device=device, dtype=torch.float32) + 0.5)
        x = (torch.arange(ray_width, device=device, dtype=torch.float32) + 0.5)
        y, x = torch.meshgrid(y * (height / ray_height) - 0.5,
                              x * (width / ray_width) - 0.5, indexing="ij")
        pixels = torch.stack((x, y, torch.ones_like(x)), dim=-1)
        c2w = affine_inverse(extrinsics_w2c.float())
        camera_to_rays = c2w[..., :3, :3] @ torch.linalg.inv(intrinsics.float())
        directions = torch.einsum("...ij,hwj->...hwi", camera_to_rays, pixels)
        origins = c2w[..., None, None, :3, 3].expand_as(directions)
        return torch.cat((directions, origins), dim=-1)


@dataclass(frozen=True)
class _Episode:
    path: Path
    frames: int


class Gr00tRGBDWindows(Dataset):
    """Read same-episode windows from the AutoDL evaluation manifests.

    Each sample has image [V,3,H,W], metric depth and masks [V,H,W],
    processed intrinsics [V,3,3], first-view extrinsics [V,4,4], and timestamps [V].
    Use depth_loss_weight for supervision. Valid depths beyond max_depth_m
    (1.5 m by default) receive far_depth_weight, and invalid depths receive zero.
    depth_loss_mask identifies the near range. max_depth_m=None assigns full
    weight to all geometrically valid depths.
    Use a scene allowlist per split. Each worker keeps one decoded episode in memory.
    Generate ray targets with camera_ray_map after obtaining the head's grid size.
    """

    def __init__(
        self,
        manifests: Sequence[str | Path],
        *,
        views: int = 3,
        frame_stride: int = 2,
        scenes: Collection[str] | None = None,
        process_res: int = 504,
        process_res_method: str = "upper_bound_resize",
        max_depth_m: float | None = 1.5,
        far_depth_weight: float = 0.1,
    ) -> None:
        if min(views, frame_stride, process_res) <= 0:
            raise ValueError("views, frame_stride, and process_res must be positive")
        if max_depth_m is not None and (not math.isfinite(max_depth_m) or max_depth_m <= 0):
            raise ValueError("max_depth_m must be a finite positive distance or None")
        if not 0 <= far_depth_weight <= 1:
            raise ValueError("far_depth_weight must be between 0 and 1")
        self.frame_offsets = np.arange(views) * frame_stride
        self.process_res = process_res
        self.process_res_method = process_res_method
        self.max_depth_m = max_depth_m
        self.far_depth_weight = far_depth_weight
        self.processor = InputProcessor()
        self.episodes: list[_Episode] = []
        self.starts = [0]
        seen = set()
        for manifest in map(Path, manifests):
            metadata = json.loads(manifest.read_text())
            rows = metadata["rounds"] if "rounds" in metadata else metadata["episodes"]
            for row in rows:
                if "archive" not in row or (scenes is not None and row.get("scene") not in scenes):
                    continue
                path = (manifest.parent / row["archive"]).resolve()
                windows = row["frames"] - int(self.frame_offsets[-1])
                if path in seen or windows <= 0:
                    continue
                seen.add(path)
                self.episodes.append(_Episode(path, row["frames"]))
                self.starts.append(self.starts[-1] + windows)
        if not self.episodes:
            raise ValueError("No RGB-D episodes can provide the requested windows")
        self._cached_episode: _Episode | None = None
        self._arrays: dict[str, np.ndarray] = {}

    def __len__(self) -> int:
        return self.starts[-1]

    def _load_episode(self, episode: _Episode) -> dict[str, np.ndarray]:
        if episode == self._cached_episode:
            return self._arrays
        fields = ("rgb", "depth_m", "valid_mask", "intrinsics", "extrinsics_w2c", "sim_time_s")
        with np.load(episode.path, allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in fields}
        rgb, depth = arrays["rgb"], arrays["depth_m"]
        count = episode.frames
        if (rgb.ndim != 4 or rgb.shape[0] != count or rgb.shape[-1] != 3
                or rgb.dtype != np.uint8 or depth.shape != rgb.shape[:-1]
                or depth.dtype != np.float32 or arrays["valid_mask"].shape != depth.shape
                or arrays["valid_mask"].dtype != bool
                or arrays["intrinsics"].shape not in ((3, 3), (count, 3, 3))
                or arrays["extrinsics_w2c"].shape != (count, 4, 4)
                or arrays["sim_time_s"].shape != (count,)):
            raise ValueError(f"Invalid RGB-D archive geometry or frame count: {episode.path}")
        self._cached_episode, self._arrays = episode, arrays
        return arrays

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        episode_index = bisect_right(self.starts, index) - 1
        arrays = self._load_episode(self.episodes[episode_index])
        frames = index - self.starts[episode_index] + self.frame_offsets
        intrinsics = np.broadcast_to(arrays["intrinsics"], (len(arrays["rgb"]), 3, 3))[frames]
        intrinsics = intrinsics.astype(np.float32, copy=False)

        # InputProcessor scales edge-origin coordinates. Convert the archive's
        # integer pixel centers into that convention and back around preprocessing.
        edge_intrinsics = intrinsics.copy()
        edge_intrinsics[:, :2, 2] += 0.5
        images, _, processed_intrinsics = self.processor(
            list(arrays["rgb"][frames]), intrinsics=edge_intrinsics,
            process_res=self.process_res, process_res_method=self.process_res_method,
            num_workers=1,
        )
        processed_intrinsics[:, :2, 2] -= 0.5
        depth, valid = _sample_depth(
            arrays["depth_m"][frames], arrays["valid_mask"][frames],
            intrinsics, processed_intrinsics.numpy(), images.shape[-2:],
        )
        depth_loss_mask = valid.copy()
        if self.max_depth_m is not None:
            depth_loss_mask &= depth <= self.max_depth_m
        depth_loss_weight = valid.astype(np.float32)
        depth_loss_weight[valid & ~depth_loss_mask] = self.far_depth_weight
        extrinsics = torch.from_numpy(arrays["extrinsics_w2c"][frames]).float()
        return {
            "image": images,
            "depth_m": torch.from_numpy(depth),
            "valid_mask": torch.from_numpy(valid),
            "depth_loss_mask": torch.from_numpy(depth_loss_mask),
            "depth_loss_weight": torch.from_numpy(depth_loss_weight),
            "intrinsics": processed_intrinsics,
            "extrinsics_w2c": first_view_extrinsics(extrinsics),
            "sim_time_s": torch.from_numpy(arrays["sim_time_s"][frames]),
        }


def _sample_depth(depth, valid, input_k, output_k, output_hw):
    """Sample depth and mask together, keeping invalid pixels and edges sharp."""
    height, width = output_hw
    x, y = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    output_pixels = np.stack((x, y, np.ones_like(x)), axis=-1)
    result_depth = []
    result_valid = []
    for source_depth, source_valid, original, processed in zip(depth, valid, input_k, output_k):
        inverse_warp = original @ np.linalg.inv(processed)
        source_pixels = output_pixels @ inverse_warp.T
        map_x = np.ascontiguousarray(source_pixels[..., 0])
        map_y = np.ascontiguousarray(source_pixels[..., 1])
        sampled_depth = cv2.remap(source_depth, map_x, map_y, cv2.INTER_NEAREST)
        sampled_mask = cv2.remap(source_valid.astype(np.uint8), map_x, map_y, cv2.INTER_NEAREST)
        mask = sampled_mask.astype(bool) & np.isfinite(sampled_depth) & (sampled_depth > 0)
        result_depth.append(np.where(mask, sampled_depth, 0))
        result_valid.append(mask)
    return np.stack(result_depth), np.stack(result_valid)
