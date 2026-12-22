"""Chase-cam video helpers shared by the scripts."""

from __future__ import annotations

import os


def setup_chase_cam(env_cfg, args, eye=(0.55, -0.55, 0.35), lookat=(0.0, 0.0, 0.12), focal_length=18.0):
    """Record from a headless Kit viewport that follows env 0's ``robot`` root.

    Call before ``launch_simulation``. ``args`` needs ``video`` (True) and ``video_length``.
    """
    from isaaclab_rl.entrypoints.common import pre_launch_video_config
    from isaaclab_visualizers.kit import KitVisualizerCfg

    env_cfg.sim.visualizer_cfgs = [
        KitVisualizerCfg(
            headless=True,
            origin_type="asset",
            origin_track_path="robot",
            origin_env_index=0,
            eye=tuple(eye),
            lookat=tuple(lookat),
            focal_length=focal_length,
        )
    ]
    pre_launch_video_config(env_cfg, args)


def attach_recorder(env_cfg, args, out_dir: str):
    """Call inside ``launch_simulation`` before ``gym.make``. Clips land in ``out_dir/videos``."""
    from isaaclab_rl.entrypoints.common import apply_video_recording

    apply_video_recording(env_cfg, os.path.abspath(out_dir), args, subdir="")
