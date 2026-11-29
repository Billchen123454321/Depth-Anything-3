"""Export synchronized head RGB-D from fixed-scene GR00T evaluation rounds."""

from copy import copy
from pathlib import Path
from queue import Empty, Queue
from threading import Thread

import mujoco
import numpy as np

from gear_sonic.utils.mujoco_sim.fixed_scene import FRUIT_NAMES
from gear_sonic.utils.mujoco_sim.sim_utils import get_subtree_geom_ids

INSTANCE_NAMES = ("background", *FRUIT_NAMES, "left_hand", "right_hand", "pointing_hand")


class PointedAppleRGBD:
    """Keep GPU depth rendering and archive compression off the simulator thread."""

    def __init__(self, env, directory, hz=5):
        self.output = Path(directory) / "rgbd.npz"
        self.interval = 1.0 / hz
        self.start = None
        self.next_slot = 0
        self.dropped = 0
        self.frames = []
        self.error = None
        self.live_model = env.mj_model
        self.model = copy(self.live_model)
        self.data = env.mj_data
        config = env.camera_configs["ego_view"]
        self.height, self.width = config["height"], config["width"]
        self.camera_name = config["mjcf_name"]
        self.camera_id = self.model.camera(self.camera_name).id

        self.fruit_bodies = [self.model.body(name).id for name in FRUIT_NAMES]
        self.geom_labels = np.zeros(self.model.ngeom, dtype=np.uint8)
        for label, body in enumerate(self.fruit_bodies, start=1):
            self.geom_labels[self.model.geom_bodyid == body] = label
        for label, name in enumerate(("left_wrist_yaw_link", "right_wrist_yaw_link",
                                      "scene_human_hand"), start=1 + len(FRUIT_NAMES)):
            self.geom_labels[get_subtree_geom_ids(self.model, self.model.body(name).id)] = label

        self.hand_material = self.model.material("scene_human_hand_skin").id
        self.pool = Queue()
        self.pending = Queue()
        for _ in range(16):
            self.pool.put(mujoco.MjData(self.model))
        self.worker = Thread(target=self.render, name="pointed-apple-rgbd", daemon=True)
        self.worker.start()

    def capture(self, rgb, target):
        sim_time = float(self.data.time)
        if self.start is None:
            self.start = sim_time
        slot = int((sim_time - self.start + 1e-8) / self.interval)
        if slot < self.next_slot or self.error is not None:
            return
        self.dropped += slot - self.next_slot
        self.next_slot = slot + 1
        try:
            snapshot = self.pool.get_nowait()
        except Empty:
            self.dropped += 1
            return
        mujoco.mj_copyData(snapshot, self.live_model, self.data)
        hand_alpha = float(self.live_model.mat_rgba[self.hand_material, 3])
        target_id = FRUIT_NAMES.index(target) + 1 if target in FRUIT_NAMES else 0
        self.pending.put((snapshot, rgb.copy(), hand_alpha, target_id))

    def render(self):
        try:
            with mujoco.Renderer(self.model, height=self.height, width=self.width) as renderer:
                while (sample := self.pending.get()) is not None:
                    data, rgb, hand_alpha, target_id = sample
                    self.model.mat_rgba[self.hand_material, 3] = hand_alpha
                    self.frames.append(self.render_sample(renderer, data, rgb, target_id))
                    self.pool.put(data)
        except Exception as exc:
            self.error = exc

    def render_sample(self, renderer, data, rgb, target_id):
        renderer.update_scene(data, camera=self.camera_name)
        renderer.enable_depth_rendering()
        depth = renderer.render()
        renderer.disable_depth_rendering()
        renderer.enable_segmentation_rendering()
        segmentation = renderer.render()
        renderer.disable_segmentation_rendering()

        geom = segmentation[..., 0]
        valid = ((segmentation[..., 1] == mujoco.mjtObj.mjOBJ_GEOM)
                 & (geom >= 0) & np.isfinite(depth) & (depth > 0))
        depth[~valid] = 0
        instances = np.zeros(depth.shape, dtype=np.uint8)
        instances[valid] = self.geom_labels[geom[valid]]

        camera_to_world = data.cam_xmat[self.camera_id].reshape(3, 3) * [1, -1, -1]
        world_to_camera = np.eye(4, dtype=np.float32)
        world_to_camera[:3, :3] = camera_to_world.T
        world_to_camera[:3, 3] = -camera_to_world.T @ data.cam_xpos[self.camera_id]
        fruit_positions = data.xpos[self.fruit_bodies].astype(np.float32)
        return rgb, depth, valid, instances, float(data.time), world_to_camera, fruit_positions, target_id

    def finish(self):
        self.pending.put(None)
        self.worker.join()
        if self.error is not None:
            raise RuntimeError("RGB-D renderer failed") from self.error
        if not self.frames:
            return
        keys = ("rgb", "depth_m", "valid_mask", "instances", "sim_time_s",
                "extrinsics_w2c", "fruit_world_xyz_m", "target_instance")
        arrays = {key: np.stack(values) for key, values in zip(keys, zip(*self.frames))}
        self.frames.clear()
        fovy = self.model.cam_fovy[self.camera_id]
        focal = self.height / (2 * np.tan(np.deg2rad(fovy) / 2))
        arrays["intrinsics"] = np.array(
            [[focal, 0, (self.width - 1) / 2], [0, focal, (self.height - 1) / 2], [0, 0, 1]],
            dtype=np.float32,
        )
        arrays["instance_names"] = np.array(INSTANCE_NAMES)
        arrays["missed_sample_slots"] = np.array(self.dropped, dtype=np.int32)
        partial = self.output.with_suffix(".partial.npz")
        np.savez_compressed(partial, **arrays)
        partial.replace(self.output)
