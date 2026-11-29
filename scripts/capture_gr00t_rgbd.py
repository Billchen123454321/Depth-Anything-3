"""Capture aligned RGB-D from the GR00T/SONIC MuJoCo headless runner."""

import argparse
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np


def redirect_dds_log(destination):
    from unitree_sdk2py.core import channel

    channel.ChannelConfigHasInterface = channel.ChannelConfigHasInterface.replace(
        "/tmp/cdds.LOG", escape(str(destination.resolve())),
    )


class RGBDCapture:
    def __init__(self, env, output, hz):
        import mujoco
        from gear_sonic.utils.mujoco_sim.sim_utils import get_subtree_geom_ids

        self.env = env
        self.output = Path(output)
        self.interval = 1.0 / hz
        self.next_sample = 0.0
        self.frames = []
        self.mujoco = mujoco
        self.renderer = env.renderers["ego_view"]
        model = env.mj_model
        config = env.camera_configs["ego_view"]
        self.camera = model.camera(config.get("mjcf_name", "ego_view")).id

        # Class zero includes background and scene geometry outside these regions.
        self.geom_regions = np.zeros(model.ngeom, dtype=np.uint8)
        self.fruit_bodies = []
        for label, name in enumerate(("scene_apple", "scene_banana"), start=1):
            body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
            self.fruit_bodies.append(body_id)
            if body_id >= 0:
                self.geom_regions[model.geom_bodyid == body_id] = label
        for label, side in enumerate(("left", "right"), start=3):
            wrist = model.body(f"{side}_wrist_yaw_link").id
            self.geom_regions[get_subtree_geom_ids(model, wrist)] = label

    def capture(self, rgb):
        data = self.env.mj_data
        if data.time + 1e-8 < self.next_sample:
            return
        if not self.frames:
            self.next_sample = data.time
        self.next_sample += self.interval

        # Reuse the head camera scene that produced the policy RGB, with no
        # physics step or camera update between the renders.
        self.renderer.enable_depth_rendering()
        try:
            depth = self.renderer.render()
        finally:
            self.renderer.disable_depth_rendering()
        self.renderer.enable_segmentation_rendering()
        try:
            seg = self.renderer.render()
        finally:
            self.renderer.disable_segmentation_rendering()

        is_geom = (seg[..., 1] == self.mujoco.mjtObj.mjOBJ_GEOM) & (seg[..., 0] >= 0)
        valid = is_geom & np.isfinite(depth) & (depth > 0)
        depth[~valid] = 0
        regions = np.zeros(depth.shape, dtype=np.uint8)
        regions[valid] = self.geom_regions[seg[..., 0][valid]]

        # MuJoCo camera local axes are right/up/back. DA3 uses right/down/forward.
        camera_to_world_rotation = data.cam_xmat[self.camera].reshape(3, 3) * [1, -1, -1]
        world_to_camera = np.eye(4, dtype=np.float32)
        world_to_camera[:3, :3] = camera_to_world_rotation.T
        world_to_camera[:3, 3] = -camera_to_world_rotation.T @ data.cam_xpos[self.camera]
        fruit_positions = np.full((2, 3), np.nan, dtype=np.float32)
        for index, body_id in enumerate(self.fruit_bodies):
            if body_id >= 0:
                fruit_positions[index] = data.xpos[body_id]
        contacts = np.zeros((2, 2), dtype=bool)
        for contact in data.contact:
            first, second = sorted(self.geom_regions[contact.geom])
            if contact.dist <= 0 and first in (1, 2) and second in (3, 4):
                contacts[first - 1, second - 3] = True
        self.frames.append((rgb.copy(), depth, valid, regions, data.time,
                            world_to_camera, fruit_positions, contacts))

    def save(self):
        if not self.frames:
            raise RuntimeError("No RGB-D samples were captured")
        keys = ("rgb", "depth_m", "valid_mask", "regions", "sim_time_s",
                "extrinsics_w2c", "fruit_world_xyz_m", "fruit_hand_contact")
        batch = {key: np.stack(values) for key, values in zip(keys, zip(*self.frames))}
        height, width = batch["depth_m"].shape[1:]
        fovy = self.env.mj_model.cam_fovy[self.camera]
        focal = height / (2.0 * np.tan(np.radians(fovy) / 2.0))
        # Pixel coordinates index pixel centers starting at (0, 0).
        batch["intrinsics"] = np.array(
            [[focal, 0, (width - 1) / 2], [0, focal, (height - 1) / 2], [0, 0, 1]],
            dtype=np.float32,
        )
        partial = self.output.with_suffix(".partial.npz")
        np.savez_compressed(partial, **batch)
        partial.replace(self.output)
        print(f"[da3] saved {len(self.frames)} synchronized RGB-D samples to {self.output}", flush=True)


def instrument(source, destination):
    text = source.read_text()
    changes = (
        ("    args = parser.parse_args()",
         "    args = parser.parse_args()\n"
         "    from capture_gr00t_rgbd import redirect_dds_log\n"
         '    redirect_dds_log(args.video.with_name("cyclonedds.log"))'),
        ('    env.update_render_caches = update_render_caches',
         '    env.update_render_caches = update_render_caches\n'
         '    from capture_gr00t_rgbd import RGBDCapture\n'
         '    if args.head_camera != "fork":\n'
         '        raise ValueError("RGB-D capture requires the unwarped ego renderer")\n'
         '    rgbd = RGBDCapture(env, args.video.with_name("rgbd.npz"), hz=5)'),
        ('                frame = compose(caches).tobytes()',
         '                rgbd.capture(caches["ego_view_image"])\n'
         '                frame = compose(caches).tobytes()'),
        ('                save_joint_log()',
         '                save_joint_log()\n'
         '                rgbd.save()'),
    )
    for original, replacement in changes:
        if text.count(original) != 1:
            raise ValueError(f"Expected one matching line in {source}: {original}")
        text = text.replace(original, replacement)
    destination.write_text(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Existing headless_sim.py")
    parser.add_argument("destination", type=Path, help="Path for the instrumented copy")
    args = parser.parse_args()
    instrument(args.source, args.destination)
