"""Index fixed-scene RGB-D rollouts and compare checkpoint scores."""

import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np


def verify_archive(archive, target):
    with np.load(archive, allow_pickle=False) as data:
        depth = data["depth_m"]
        valid = data["valid_mask"]
        rgb = data["rgb"]
        instances = data["instances"]
        labels = data["instance_names"].tolist()
        times = data["sim_time_s"]
        extrinsics = data["extrinsics_w2c"]
        intrinsics = data["intrinsics"]
        positions = data["fruit_world_xyz_m"]
        target_instances = data["target_instance"]
        dropped = int(data["missed_sample_slots"])
    count, height, width = depth.shape
    if (count < 2 or rgb.shape != (count, height, width, 3) or rgb.dtype != np.uint8
            or depth.dtype != np.float32 or valid.dtype != bool or valid.shape != depth.shape
            or instances.shape != depth.shape or instances.dtype != np.uint8
            or times.shape != (count,) or not np.isfinite(times).all()
            or not (np.diff(times) > 0).all() or extrinsics.shape != (count, 4, 4)
            or intrinsics.shape != (3, 3) or positions.shape != (count, 6, 3)
            or target_instances.shape != (count,) or dropped < 0):
        raise ValueError("Invalid synchronized RGB-D tensor shapes or dtypes")
    rotation = extrinsics[:, :3, :3]
    if (not np.isfinite(extrinsics).all() or not np.isfinite(intrinsics).all()
            or not np.isfinite(positions).all() or not np.isfinite(depth).all()
            or not np.allclose(rotation @ rotation.transpose(0, 2, 1), np.eye(3), atol=1e-5)
            or not np.allclose(np.linalg.det(rotation), 1, atol=1e-5)
            or not np.allclose(extrinsics[:, 3], [0, 0, 0, 1])
            or not np.all(intrinsics.diagonal() > 0)
            or not np.all(depth[valid] > 0) or np.any(depth[~valid])
            or np.any(instances[~valid]) or instances.max() >= len(labels)
            or target_instances.min() < 0 or target_instances.max() > 6):
        raise ValueError("Invalid depth, camera geometry, or instance labels")
    if not valid.reshape(count, -1).any(axis=1).all():
        raise ValueError("Empty depth frame")

    visible = {label: int(np.count_nonzero((instances == i).any(axis=(1, 2))))
               for i, label in enumerate(labels) if i and label.startswith("scene_")}
    if not any(visible.values()):
        raise ValueError("No apples or bananas visible")
    if target in labels and not np.any(target_instances == labels.index(target)):
        raise ValueError("Target identity differs from the evaluation result")
    inverse_intrinsics = np.linalg.inv(intrinsics)
    distances = []
    for frame in np.linspace(0, count - 1, min(count, 24), dtype=int):
        for instance in range(1, 7):
            y, x = np.nonzero(instances[frame] == instance)
            if len(x) < 25:
                continue
            pixels = np.column_stack((x, y, np.ones_like(x)))
            surface = (pixels @ inverse_intrinsics.T) * depth[frame, y, x, None]
            origin = rotation[frame] @ positions[frame, instance - 1] + extrinsics[frame, :3, 3]
            distances.append(float(np.median(np.linalg.norm(surface - origin, axis=1))))
    if not distances or median(distances) >= 0.15:
        raise ValueError("Fruit depth and camera poses failed reprojection check")
    return dict(frames=count, resolution_wh=[width, height],
                sampling_hz=round((count - 1) / float(times[-1] - times[0]), 4),
                valid_depth_fraction=round(float(valid.mean()), 6), missed_sample_slots=dropped,
                visible_frames=visible, median_surface_to_origin_m=round(median(distances), 4))


def read_batch(batch, manifest_directory):
    summary = json.loads((batch / "result.json").read_text())
    rounds = []
    for entry in summary["history"]:
        output = entry.get("output_dir")
        row = dict(scene=entry["scene"], status=entry["status"],
                   batch=str(batch.relative_to(manifest_directory)))
        if output is None:
            rounds.append(row)
            continue
        directory = batch / output
        try:
            result = json.loads((directory / "result.json").read_text())
        except (OSError, ValueError) as error:
            row["result_error"] = str(error)
            rounds.append(row)
            continue
        timing = result.get("timing") or {}
        wall = timing.get("execution_wall_seconds")
        sim = timing.get("execution_sim_seconds")
        terminal = result.get("terminal") or {}
        robot_fall = result.get("ever_released") and terminal.get("error") == "robot_fall"
        row.update(valid=result["valid"], success=result["success"], reason=result["reason"],
                   scoreable=result["valid"] or bool(robot_fall), robot_fall=bool(robot_fall),
                   target_fruit=result.get("target_fruit_id"), winner=result.get("winner"),
                   scene_sha256=(result.get("run_configuration") or {}).get("scene_sha256"),
                   real_time_factor=round(sim / wall, 4) if wall and sim is not None else None)
        archive = directory / "rgbd.npz"
        try:
            row.update(verify_archive(archive, row["target_fruit"]))
            row["archive"] = str(archive.relative_to(manifest_directory))
        except (KeyError, OSError, ValueError) as error:
            row["rgbd_error"] = str(error)
        rounds.append(row)
    return summary["status"], rounds


def build_manifest(status, attempts):
    def quality(row):
        return (bool(row.get("scoreable")), "archive" in row)

    selected = {}
    for attempt in attempts:
        scene = attempt["scene"]
        if scene not in selected or quality(attempt) > quality(selected[scene]):
            selected[scene] = attempt
    rounds = list(selected.values())
    return dict(status=status, rounds=rounds, attempts=attempts,
                attempted=len(rounds), valid=sum(row.get("valid") is True for row in rounds),
                successes=sum(row.get("success") is True for row in rounds),
                rgbd_episodes=sum("archive" in row for row in rounds),
                rgbd_frames=sum(row.get("frames", 0) for row in rounds))


def write_json(path, payload):
    partial = path.with_suffix(".partial.json")
    partial.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    partial.replace(path)


def update_ranking(root):
    entries = [json.loads(p.read_text()) for p in sorted(root.glob("checkpoint-*-manifest.json"))]
    scoreable_scenes = [
        {(row["scene"], row["scene_sha256"]) for row in entry["rounds"]
         if row.get("scoreable") and row.get("scene_sha256")}
        for entry in entries
    ]
    common = set.intersection(*scoreable_scenes) if scoreable_scenes else set()
    scores = []
    for entry in entries:
        paired_successes = sum(
            row.get("success") is True and (row["scene"], row.get("scene_sha256")) in common
            for row in entry["rounds"]
        )
        scores.append({key: entry[key] for key in
                       ("step", "attempted", "valid", "successes", "rgbd_episodes", "rgbd_frames")}
                      | {"successes_on_common_scoreable_scenes": paired_successes})
    steps = {entry["step"] for entry in entries if entry["attempted"] == 20
             and entry["status"] in ("completed", "completed_with_invalid")}
    complete = steps == {800, 1600, 2400, 3200, 4000}
    winners = []
    if complete and common:
        best = max(score["successes_on_common_scoreable_scenes"] for score in scores)
        winners = [score["step"] for score in scores
                   if score["successes_on_common_scoreable_scenes"] == best]
    write_json(root / "ranking.json", dict(
        complete=complete, common_scoreable_scenes=[scene for scene, _ in sorted(common)],
        best_steps=winners, scores=sorted(scores, key=lambda score: score["step"]),
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--step", type=int)
    parser.add_argument("--merge-retry", action="store_true")
    args = parser.parse_args()
    status, attempts = read_batch(args.batch.resolve(), args.output.resolve().parent)
    if args.merge_retry:
        previous = json.loads(args.output.read_text())
        attempts = previous["attempts"] + attempts
    manifest = build_manifest(status, attempts)
    manifest["step"] = args.step
    manifest["depth"] = "optical-axis Z in meters"
    manifest["camera"] = "pinhole OpenCV world-to-camera; integral pixel centers"
    manifest["split_unit"] = "scene_id across all checkpoints"
    write_json(args.output, manifest)
    if args.step is not None:
        update_ranking(args.output.parent)
    print(f"Rollouts={manifest['attempted']} valid={manifest['valid']} "
          f"RGB-D={manifest['rgbd_episodes']} frames={manifest['rgbd_frames']}", flush=True)
    if args.step is None and manifest["rgbd_episodes"] != manifest["attempted"]:
        raise SystemExit(2)
