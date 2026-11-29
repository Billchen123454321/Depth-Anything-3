"""Validate episode archives and index them for DA3 depth supervision."""

import argparse
import json
from pathlib import Path

import numpy as np


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_episode(directory):
    identity = json.loads((directory / "episode_identity.json").read_text())
    require(identity["source"] == "gr00t_closed_loop", "Expected a GR00T rollout")

    with np.load(directory / "rgbd.npz", allow_pickle=False) as batch:
        rgb = batch["rgb"]
        depth = batch["depth_m"]
        mask = batch["valid_mask"]
        regions = batch["regions"]
        times = batch["sim_time_s"]
        intrinsics = batch["intrinsics"]
        extrinsics = batch["extrinsics_w2c"]
        positions = batch["fruit_world_xyz_m"]
        contacts = batch["fruit_hand_contact"]

    count, height, width = depth.shape
    require(count > 1, "Expected multiple synchronized frames")
    require(rgb.dtype == np.uint8 and rgb.shape == (count, height, width, 3), "Invalid RGB")
    require(mask.dtype == bool and mask.shape == depth.shape, "Invalid depth mask")
    require(depth.dtype == np.float32 and np.isfinite(depth).all(), "Invalid depth dtype or range")
    require(np.all(depth[mask] > 0) and np.all(depth[~mask] == 0), "Depth and mask disagree")
    require(mask.reshape(count, -1).any(axis=1).all(), "Frame without valid depth")
    require(regions.shape == depth.shape and regions.dtype == np.uint8, "Invalid region mask")
    require(regions.max() <= 4 and not regions[~mask].any(), "Invalid region IDs")
    require(times.shape == (count,) and np.isfinite(times).all()
            and (np.diff(times) > 0).all(), "Non-monotonic simulation timestamps")
    require(intrinsics.shape == (3, 3) and np.isfinite(intrinsics).all()
            and np.all(intrinsics.diagonal() > 0), "Invalid intrinsics")
    require(extrinsics.shape == (count, 4, 4) and np.isfinite(extrinsics).all()
            and np.allclose(extrinsics[:, 3], [0, 0, 0, 1]), "Invalid extrinsics")
    rotation = extrinsics[:, :3, :3]
    require(np.allclose(rotation @ rotation.transpose(0, 2, 1), np.eye(3), atol=1e-5)
            and np.allclose(np.linalg.det(rotation), 1, atol=1e-5), "Invalid camera rotation")
    require(positions.shape == (count, 2, 3), "Invalid fruit positions")
    require(contacts.shape == (count, 2, 2) and contacts.dtype == bool, "Invalid contacts")

    target = ("apple", "banana").index(identity["target"])
    target_xyz = positions[:, target]
    require(np.isfinite(target_xyz).all(), "Missing target poses")
    target_masks = regions == target + 1
    fruit_pixels = target_masks.sum(axis=(1, 2))
    require(fruit_pixels.any(), "Target is never in view")
    in_camera = np.einsum("fij,fj->fi", rotation, target_xyz) + extrinsics[:, :3, 3]
    # The fruit body origin may be occluded or outside the silhouette.
    # Back-project visible surface pixels and check their distance to the body.
    inverse_intrinsics = np.linalg.inv(intrinsics)
    surface_distances = []
    for frame in np.flatnonzero(fruit_pixels >= 25):
        y, x = np.nonzero(target_masks[frame])
        pixels = np.column_stack((x, y, np.ones_like(x)))
        points = (pixels @ inverse_intrinsics.T) * depth[frame, y, x, None]
        surface_distances.append(np.median(np.linalg.norm(points - in_camera[frame], axis=1)))
    require(surface_distances and np.median(surface_distances) < 0.15,
            "Fruit projections disagree with depth")

    target_contact = contacts[:, target].any(axis=1)
    target_rise = target_xyz[:, 2] - target_xyz[0, 2]
    return {
        **identity,
        "archive": f"{directory.name}/rgbd.npz",
        "frames": count,
        "resolution_wh": [width, height],
        "sampled_sim_duration_s": round(float(times[-1] - times[0]), 3),
        "sampling_hz": round(float((count - 1) / (times[-1] - times[0])), 3),
        "valid_depth_fraction": round(float(mask.mean()), 6),
        "target_visible_frames": int(np.count_nonzero(fruit_pixels)),
        "target_contact_frames": int(np.count_nonzero(target_contact)),
        "target_max_rise_m": round(float(target_rise.max()), 4),
        "target_max_rise_in_contact_m": (
            round(float(target_rise[target_contact].max()), 4) if target_contact.any() else None
        ),
        "projection_checked_frames": len(surface_distances),
        "median_surface_to_body_origin_m": round(float(np.median(surface_distances)), 4),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episodes", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    episodes = [path.resolve() for path in args.episodes]
    require(all(episode.parent == output.parent for episode in episodes),
            "The index must be written next to the episode directories")
    validated = []
    for episode in episodes:
        try:
            validated.append(validate_episode(episode))
        except ValueError as error:
            raise ValueError(f"{episode}: {error}") from error
    payload = {
        "format_version": 1,
        "depth": "optical axis Z in meters; zero is invalid",
        "camera": "pinhole, RGB pixel centers at integer coordinates, world-to-camera OpenCV axes",
        "regions": ["other_or_invalid", "apple", "banana", "left_hand", "right_hand"],
        "fruit_axis": ["apple", "banana"],
        "hand_axis": ["left", "right"],
        "split_unit": "episode",
        "episodes": validated,
    }
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
