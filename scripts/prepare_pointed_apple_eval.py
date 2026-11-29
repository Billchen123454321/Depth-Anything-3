"""Instrument a private copy of the c742fa3 fixed-scene evaluation checkout."""

import argparse
from pathlib import Path
from shutil import copyfile


def replace(path, edits):
    source = path.read_text()
    for before, after in edits:
        if source.count(before) != 1:
            raise ValueError(f"Expected one match for {before!r} in {path}")
        source = source.replace(before, after)
    temporary = path.with_suffix(".new")
    temporary.write_text(source)
    temporary.replace(path)


def prepare(root):
    sim = root / "gear_sonic/utils/mujoco_sim"
    scripts = root / "gear_sonic/scripts"
    evaluation = scripts / "eval"
    replace(sim / "fixed_scene.py", [
        ("0.375 - 1e-12, 0.385 + 1e-12", "0.36 - 1e-12, 0.44 + 1e-12"),
        ('compat["timestep"] != 0.001', 'compat["timestep"] != 0.002'),
        ("requires the official free-standing grasp 1000 Hz configuration",
         "requires free-standing grasp physics at 500 Hz"),
        ('contact_profile="grasp", timestep=.001,', 'contact_profile="grasp", timestep=.002,'),
    ])
    replace(sim / "configs.py", [
        ('self.revo2_contact_profile == "grasp" and self.sim_frequency == 1000',
         'self.revo2_contact_profile == "grasp" and self.sim_frequency == 500'),
        ("and not self.experimental_grasp_2ms and not self.benchmark_dir",
         "and self.experimental_grasp_2ms and not self.benchmark_dir"),
        ("require the documented 1000 Hz free-standing evaluation configuration",
         "require the 500 Hz free-standing evaluation configuration"),
    ])
    replace(evaluation / "launch_fixed_scene_evaluation.py", [
        ('"--sim-frequency", "1000",', '"--sim-frequency", "500", "--experimental-grasp-2ms",'),
        ('            "PYTHONUNBUFFERED",',
         '            "PYTHONUNBUFFERED", "MUJOCO_EGL_DEVICE_ID", "TMPDIR",\n'
         '            "XDG_CACHE_HOME", "PYTHONPYCACHEPREFIX", "CUDA_CACHE_PATH",\n'
         '            "MESA_SHADER_CACHE_DIR", "__GL_SHADER_DISK_CACHE_PATH", "TMUX_TMPDIR",\n'
         '            "DA3_SIM_CPU",'),
    ])
    replace(evaluation / "generate_fixed_scenes.py", [
        ("import mujoco\n", "import mujoco\nimport numpy as np\n"),
        ("model.opt.timestep = .001", "model.opt.timestep = .002"),
        ('apply_revo2_contact_profile(model, "grasp")',
         'apply_revo2_contact_profile(model, "grasp", experimental_2ms=True)'),
        ("    retained = {}\n",
         "    retained = {}\n    stagger_rng = np.random.default_rng(seed + 1)\n"),
        ("        visual.randomize()",
         "        # Keep lateral slot identities while varying distance to the robot.\n"
         "        depths = stagger_rng.permutation([.36, .375, .39, .41, .425, .44])\n"
         "        for name, depth in zip(ordered, depths):\n"
         '            address = model.joint(f"{name}_freejoint").qposadr[0]\n'
         "            data.qpos[address] = depth\n"
         "        mujoco.mj_forward(model, data)\n"
         "        visual.randomize()"),
        ('            selection="First legal TabletopRandomizer.reset per category arrangement; IDs sorted by one-based apple slots",',
         '            selection="First legal staggered layout per category arrangement (stagger RNG seed + 1)",'),
        ('("Fixed scene plate", "Fixed scene scene_plate_")',
         '("Fixed scene plate", "Fixed scene scene_plate_", "Fruit layout", "Banana layout")'),
    ])
    replace(sim / "single_evaluation.py", [
        ("        self.writers = {}",
         "        self.writers = {}\n"
         "        from gear_sonic.utils.mujoco_sim.capture_pointed_apple_rgbd import PointedAppleRGBD\n"
         "        self.rgbd = PointedAppleRGBD(env, self.paths.details.parent)"),
        ("            self.last_frame_sim_time = sim_time",
         '            self.rgbd.capture(caches["ego_view_image"], self.target_name)\n'
         "            self.last_frame_sim_time = sim_time"),
        ('        terminal = self.terminal or dict(reason="aborted")',
         "        try:\n"
         "            self.rgbd.finish()\n"
         "        except Exception as exc:\n"
         '            (self.path / "rgbd_error.txt").write_text(f"{exc!r}\\nCaused by {exc.__cause__!r}\\n")\n'
         '        terminal = self.terminal or dict(reason="aborted")'),
    ])
    replace(sim / "base_sim.py", [
        ('        """Main simulation loop"""\n        sim_cnt = 0',
         '        """Main simulation loop"""\n'
         '        if self.sim_env.single_evaluation is not None and os.environ.get("DA3_SIM_CPU"):\n'
         '            cpu = int(os.environ["DA3_SIM_CPU"])\n'
         '            os.sched_setaffinity(0, {cpu})\n'
         '            print(f"[DA3] Physics loop pinned to CPU {cpu}", flush=True)\n'
         '        sim_cnt = 0'),
    ])
    replace(scripts / "run_sim_loop.py", [
        ("    wbc_config = config.load_wbc_yaml()",
         "    if config.single_evaluation_dir:\n"
         "        from pathlib import Path\n"
         "        from gear_sonic.utils.mujoco_sim.capture_gr00t_rgbd import redirect_dds_log\n"
         '        redirect_dds_log(Path(config.single_evaluation_dir) / "details/cyclonedds.log")\n'
         "    wbc_config = config.load_wbc_yaml()"),
    ])
    for name in ("capture_gr00t_rgbd.py", "capture_pointed_apple_rgbd.py"):
        copyfile(Path(__file__).with_name(name), sim / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    args = parser.parse_args()
    prepare(args.checkout)
