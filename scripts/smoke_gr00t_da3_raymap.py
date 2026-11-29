"""Verify ray geometry and one joint DA3 depth/ray backward pass on a rollout."""

import argparse
import json
from pathlib import Path

import numpy as np
from safetensors.torch import load_file
import torch
from torch.nn.functional import smooth_l1_loss
from torch.utils.data import DataLoader

from depth_anything_3.cfg import create_object, load_config
from depth_anything_3.registry import MODEL_REGISTRY
from depth_anything_3.utils.io.gr00t_rgbd import Gr00tRGBDWindows, camera_ray_map


def verify_geometry(archive_path):
    with np.load(archive_path, allow_pickle=False) as archive:
        depth = archive["depth_m"]
        valid = archive["valid_mask"]
        extrinsics = archive["extrinsics_w2c"]
        intrinsics = np.broadcast_to(archive["intrinsics"], (len(depth), 3, 3)).copy()
    count, height, width = depth.shape
    y, x = np.meshgrid(np.arange(height)[::31], np.arange(width)[::37], indexing="ij")
    pixels = np.stack((x, y, np.ones_like(x)), axis=-1)
    errors = dict(origin_m=0.0, point_m=0.0, pixel=0.0)
    checked_pixels = 0
    for start in range(0, count, 4):
        frames = slice(start, start + 4)
        k = intrinsics[frames].astype(np.float64)
        w2c = extrinsics[frames].astype(np.float64)
        c2w = np.linalg.inv(w2c)
        ray = camera_ray_map(torch.from_numpy(k), torch.from_numpy(w2c), (height, width))
        ray = ray[:, y, x].numpy()
        mask = valid[frames][:, y, x]
        z = depth[frames][:, y, x, None]
        points = ray[..., 3:] + z * ray[..., :3]
        cam_points = np.einsum("bij,hwj->bhwi", np.linalg.inv(k), pixels) * z
        expected = np.einsum("bij,bhwj->bhwi", c2w[:, :3, :3], cam_points)
        expected += c2w[:, None, None, :3, 3]
        reprojected = np.einsum("bij,bhwj->bhwi", w2c[:, :3, :3], points)
        reprojected += w2c[:, None, None, :3, 3]
        reprojected = np.einsum("bij,bhwj->bhwi", k, reprojected)[mask]
        errors["origin_m"] = max(
            errors["origin_m"], float(np.abs(ray[..., 3:] - c2w[:, None, None, :3, 3]).max())
        )
        errors["point_m"] = max(
            errors["point_m"], float(np.abs(points[mask] - expected[mask]).max(initial=0))
        )
        errors["pixel"] = max(
            errors["pixel"],
            float(np.abs(
                reprojected[:, :2] / reprojected[:, 2:]
                - np.broadcast_to(pixels, (*mask.shape, 3))[mask, :2]
            ).max(initial=0)),
        )
        checked_pixels += int(mask.sum())
    if not checked_pixels or errors["origin_m"] > 1e-5 or errors["point_m"] > 1e-4:
        raise AssertionError(f"Ray origins or reconstructed 3D points disagree: {errors}")
    if not np.isfinite(list(errors.values())).all() or errors["pixel"] > 1e-3:
        raise AssertionError(f"Ray reprojection disagrees: {errors}")
    return {"frames": count, "pixels": checked_pixels, "max_error": errors}


def check_backward(manifest, checkpoint, device):
    if json.loads((checkpoint / "config.json").read_text())["model_name"] != "da3-base":
        raise ValueError("The joint backward smoke test requires a DA3-Base checkpoint")
    model = create_object(load_config(MODEL_REGISTRY["da3-base"]))
    state = load_file(checkpoint / "model.safetensors")
    loaded = model.load_state_dict(
        {key.removeprefix("model."): value for key, value in state.items()}, strict=False
    )
    del state
    # DA3-Base omits these auxiliary LayerNorm affine parameters. The repository's
    # default ones and zeros are used, as in the normal pretrained loading path.
    allowed_missing = {
        f"head.scratch.output_conv2_aux.{level}.2.{parameter}"
        for level in (1, 2, 3) for parameter in ("weight", "bias")
    }
    if set(loaded.missing_keys) - allowed_missing or loaded.unexpected_keys:
        raise RuntimeError(f"Unexpected checkpoint layout: {loaded}")
    model.to(device).eval().requires_grad_(False)
    model.head.requires_grad_(True)

    dataset = Gr00tRGBDWindows([manifest], process_res=252)
    batch = next(iter(DataLoader(dataset, batch_size=1)))
    batch = {key: value.to(device) for key, value in batch.items()}
    assert torch.allclose(batch["extrinsics_w2c"][0, 0], torch.eye(4, device=device), atol=1e-6)
    outputs = model(batch["image"], ref_view_strategy="first", return_raw_predictions=True)
    ray = outputs["ray"]
    targets = camera_ray_map(
        batch["intrinsics"], batch["extrinsics_w2c"], batch["image"].shape[-2:],
        ray.shape[-3:-1],
    )
    assert ray.shape == targets.shape and ray.shape[-1] == 6
    depth_weight = batch["depth_loss_weight"]
    depth_mask = depth_weight > 0
    assert depth_mask.any() and outputs["depth"].shape == batch["depth_m"].shape
    losses = smooth_l1_loss(
        outputs["depth"][depth_mask], batch["depth_m"][depth_mask], reduction="none"
    )
    weights = depth_weight[depth_mask]
    depth_loss = (losses * weights).sum() / weights.sum()
    ray_loss = smooth_l1_loss(ray, targets)
    (depth_loss + ray_loss).backward()

    depth_grad = model.head.scratch.output_conv2[-1].weight.grad
    ray_grad = model.head.scratch.output_conv2_aux[-1][-1].weight.grad[:6]
    values = torch.stack([depth_loss, ray_loss, depth_grad.norm(), ray_grad.norm()])
    if not torch.isfinite(values).all() or not (values[2:] > 0).all():
        raise AssertionError(f"Invalid losses or head gradients: {values.tolist()}")
    return {
        "views": batch["image"].shape[1],
        "depth_shape": list(outputs["depth"].shape),
        "supervised_depth_pixels": int(depth_mask.sum()),
        "ray_shape": list(ray.shape),
        "default_layernorm_parameters": loaded.missing_keys,
        "depth_loss": float(values[0].detach()),
        "ray_loss": float(values[1].detach()),
        "depth_grad_norm": float(values[2].detach()),
        "ray_grad_norm": float(values[3].detach()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    row = json.loads(args.manifest.read_text())["rounds"][0]
    archive = args.manifest.parent / row["archive"]
    geometry = verify_geometry(archive)
    print(f"Geometry checked on {geometry['frames']} frames", flush=True)
    backward = check_backward(args.manifest, args.checkpoint, args.device)
    print(json.dumps({"geometry": geometry, "backward": backward}, indent=2))
