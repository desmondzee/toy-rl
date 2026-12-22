"""Run one attempt: load a controller file, cook four woks of rice for 20 s, write the verdict as JSON.

    python -m toy_rl.wok.attempt --controller controller.py --seeds 1 2 3 4 --out result.json [--log log.npz] [--states s.npz]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import time
import traceback
from collections import Counter

import numpy as np

SECONDS, GRAINS = 20.0, 3000


def load(path):
    import sys

    import toy_rl.wok.arm

    sys.modules["wokkit"] = toy_rl.wok.arm  # controllers may import the kit
    spec = importlib.util.spec_from_file_location("controller", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Controller


def run(controller_path, seeds, seconds=SECONDS, states_every=0):
    import warp as wp

    wp.config.log_level = wp.LOG_WARNING
    from toy_rl.wok.arm import CTRL_DT, Q_SPEED
    from toy_rl.wok.env import MIN_TOSSES, WokEnv, mat2quat

    t0 = time.time()
    env = WokEnv(len(seeds), GRAINS)
    from toy_rl.wok.arm import Arm

    ctrls, crash = [], None
    try:
        cls = load(controller_path)
        ctrls = [cls(Arm()) for _ in env.arms]
    except Exception:  # noqa: BLE001
        crash = traceback.format_exc(limit=-3)
    obs = env.reset(seeds)
    log = {k: [] for k in ("t", "q", "target", "wok_pos", "wok_tilt_deg", "rice_centre", "rice_in_air", "rice_curling", "grains_out", "tosses")}
    states, clipped, error = [], np.zeros(env.E), crash
    for k in range(0 if crash else round(seconds / CTRL_DT)):
        try:
            tgt = [np.asarray(c.act(o), float).reshape(6) for c, o in zip(ctrls, obs)]
            if not np.isfinite(tgt).all():
                raise ValueError("controller returned a non-finite target")
        except Exception:  # noqa: BLE001  a broken controller ends the attempt
            error = traceback.format_exc(limit=-3)
            break
        for e, a in enumerate(env.arms):
            clipped[e] += np.any(np.abs(tgt[e] - a.cmd) > Q_SPEED * CTRL_DT * 1.001)
        if states_every and k % states_every == 0:
            states.append((np.stack([a.q for a in env.arms]), env.X.astype(np.float32), env.rice.q.numpy().reshape(env.E, -1, 4)))
        obs = env.step(tgt)
        poses = [a.pose() for a in env.arms]
        log["t"].append(env.tick * CTRL_DT)
        log["q"].append([a.q for a in env.arms])
        log["target"].append(tgt)
        log["wok_pos"].append([p for p, _ in poses])
        log["wok_tilt_deg"].append([[np.degrees(np.arctan2(R[0, 2], R[2, 2])), np.degrees(np.arctan2(-R[1, 2], R[2, 2]))] for _, R in poses])
        for key in ("rice_centre", "rice_in_air", "rice_curling", "grains_out"):
            log[key].append([s[key] for s in env.seen])
        log["tosses"].append(env.tosses.copy())
    woks = env.result()
    n = max(env.tick, 1)
    for e, w in enumerate(woks):
        w["toss_log"] = env.toss_log[e]
        by_t = Counter(int(t) for t, _ in env.lost_dir[e])
        w["lost_per_second"] = {str(t): c for t, c in sorted(by_t.items())}
        w["lost_over_side"] = dict(Counter(s for _, s in env.lost_dir[e]))
        w["ticks_speed_limited"] = f"{100 * clipped[e] / n:.0f}%"
    res = dict(perfect=error is None and all(w["outside"] == 0 and w["tosses"] >= MIN_TOSSES and not w["hit_burner"] for w in woks),
               total_outside=sum(w["outside"] for w in woks), min_tosses=min(w["tosses"] for w in woks),
               error=error, seconds_run=round(env.tick * CTRL_DT, 2), seeds=list(seeds), params=env.params, woks=woks,
               wall_s=round(time.time() - t0, 1))
    return res, {k: np.array(v) for k, v in log.items()}, states


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--controller", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--log")
    ap.add_argument("--states", help="save joint angles and every grain's pose at 62.5 fps, for filming")
    a = ap.parse_args()
    res, log, states = run(a.controller, a.seeds, states_every=2 if a.states else 0)
    json.dump(res, open(a.out, "w"), indent=1)
    if a.log:
        np.savez_compressed(a.log, **log)
    if a.states:
        np.savez(a.states, q=np.stack([s[0] for s in states]), x=np.stack([s[1] for s in states]), r=np.stack([s[2] for s in states]).astype(np.float32))
