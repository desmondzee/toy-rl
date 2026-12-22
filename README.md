# toy-rl

Household objects that learn to walk, in Isaac Sim 6.2 / Isaac Lab 3.0 with RL (rsl_rl PPO).
None of them has legs or wheels. Each one has to get to goal points (pink dots) using only the
actuators it would plausibly have.

| Task | What moves it | Result | Video |
|---|---|---|---|
| `Toy-Fridge-Walk` | 4 motorised levelling feet + motorised door | 18.8 cm/s path speed, 28 goals/min, never toppled in eval | `media/fridge_kitchen.mp4`, `media/fridge_house.mp4` |
| `Toy-Washer-Walk` | drum motor only (2 kg of unbalanced laundry) | 7.6 cm/s path speed, 4.5 goals/min, hops ≤1 cm | `media/washer_walk.mp4` |
| `Toy-Bedslinger-Walk` | printer axes: bed Y, gantry Z, toolhead X | 15.5 cm/s path speed, 41 goals/min, never airborne | `media/bedslinger_walk.mp4` |

## Setup (DGX Spark / aarch64, Ubuntu 24.04)

```bash
uv venv --python 3.12 --python-preference only-managed .venv   # managed Python ships headers (psutil builds from source)
source .venv/bin/activate
uv pip install "isaaclab[isaacsim,rsl-rl]==3.0.0" --prerelease=allow --override overrides.txt \
  --extra-index-url https://pypi.nvidia.com --extra-index-url https://download.pytorch.org/whl/cu130 \
  --index-strategy unsafe-best-match
uv pip install "moviepy>=1.0.3,<2.0.0.dev0" imageio-ffmpeg trimesh   # videos + washer asset conversion
uv pip install -e . --no-deps
```

`overrides.txt` works around a `urllib3` pin conflict between isaaclab 3.0.0 and isaacsim 6.2.
`source env.sh` before every run. It activates the venv, preloads `libgomp` (required on aarch64),
and accepts the Isaac Sim EULA.

Assets are fetched and built on first use into `third_party/` and `toy_rl/assets/*.usd[a]` (both gitignored).

## Common commands

```bash
source env.sh
isaaclab train --rl_library rsl_rl --task <Task> --num_envs 2048 --max_iterations <N> --run_name <name>
isaaclab play  --rl_library rsl_rl --task <Task> --num_envs 16          # also exports exported/policy.pt
# "is it really walking?" stats (airborne %, sliding %, speed, goals/min, topples) + optional chase-cam video
python scripts/watch.py --task <Task> --policy logs/rsl_rl/<experiment>/<run>/exported/policy.pt --num_envs 64 --seconds 60
```

Logs and checkpoints go to `logs/rsl_rl/<experiment>/`. Run `tensorboard --logdir logs/rsl_rl` to watch training.

## Fridge Walk

A stainless commercial fridge (~0.92 × 0.65 × 1.84 m, 89 kg) that walks the way furniture movers shift
one: rock onto a corner, pivot, set down. Its actuators are four **motorised levelling feet** (0–5 cm,
1.2 kN each) and a **motorised door** (0–110°). Episodes end if it tilts past 15°. Its real tipping point
is ~23°.

- Visuals are NVIDIA's photoreal ArchVis fridge (`NVIDIA/Assets/ArchVis/Residential/Appliances/Refrigerators`),
  with textured stainless steel, glass shelves and crisper drawers that show when the door swings open.
  `toy_rl/assets/make_fridge.py` downloads it from NVIDIA's public asset bucket, keeps one unit, and wraps it in an
  articulation. It references the render meshes twice, as the cabinet without its door and the door alone, and uses
  simple box/puck colliders for physics.
- `toy_rl/assets/fridge_cfg.py`: actuators. Keep the feet's PhysX velocity clamp loose: a tight one
  (0.2 m/s) locks a loaded prismatic joint solid.
- `toy_rl/tasks/fridge/`: rewards are progress toward the goal, a goal bonus, tilt past 6° (quadratic),
  spin, a door-slam penalty and topples.
- `scripts/fridge_gait.py`: a hand-written rock-and-swing gait as a physics check (14 cm in 10 s).
- `scripts/fridge_kitchen.py`: showcase. It loads NVIDIA's replicator kitchen (`kitchen_l_island`, with colliders),
  removes the kitchen's own fridge, freezes its props, spawns ours in the empty slot and steers the policy along
  a route with a moving "carrot" goal.

- `scripts/fridge_house.py`: showcase 2, "the house as a system". The fridge, stocked with NVIDIA ArchVis
  groceries, walks across a cut-away cabin that sits on a 6-DOF spring foundation. The fridge's stomping shakes
  the house, loose roof shingles slide off, and food rattles out of the open door. The cabin is built by
  `toy_rl/assets/make_house.py`: its own walls and roof boards wear NVIDIA Base MDL materials (shingles, brick,
  plaster, parquet, grass); the furniture, flamingos, ladder and food are NVIDIA ArchVis assets; the sky is an
  NVIDIA HDRI.
  - The cabin is 0.9 t on soft springs (sway ~1.8 Hz). That is exaggerated on purpose, so the shaking is visible.
  - Shingle friction sits just above tan(30°). Left alone for 25 s, none fall; during a 31 s walk, 43 of 124 do.
  - The fridge uses a hollow collider variant (`make_fridge.py --hollow`) so food can sit on its glass shelves.
  - Each view is a separate deterministic run through the Kit viewport, and the runs are stitched together.
    Isaac Lab's RTX camera sensors don't draw the fridge articulation.

```bash
python scripts/fridge_gait.py --num_envs 8 --seconds 10 --video
isaaclab train --rl_library rsl_rl --task Toy-Fridge-Walk --num_envs 2048 --max_iterations 600 --run_name fridge_v2
python scripts/fridge_kitchen.py --policy logs/rsl_rl/fridge_walk/<run>/exported/policy.pt --seconds 40 \
  --fixed_cam --eye 2.6 2.3 2.45 --lookat -0.6 -1.0 0.6
# then speed it up 3x:  ffmpeg -i logs/fridge_kitchen/videos/clip_0000.mp4 -vf setpts=PTS/3 -r 30 media/fridge_kitchen.mp4
python scripts/fridge_house.py --policy logs/rsl_rl/fridge_walk/<run>/exported/policy.pt --views wide,fridge,roof --seconds 32
python scripts/fridge_house.py --policy ... --idle 25 --view none   # control run: the fridge stands still
```

Result (`fridge_v2`, 600 iters, ~7 min on a free GB10, plateaus by ~200):
- ~13.5 cm/s goal-closing speed and 8.6 goals per 40 s episode in training.
- In eval it slides 91% of the time and never lifts off or topples.
- It crosses the 3.6 m kitchen in 26 s, flinging its door open for yaw kicks. The worst lean was 14.6°.

## Washer Walk

A front-loading washing machine (70 kg cabinet on rubber feet) that walks to goal points using **only its drum**.
A 2 kg lump of wet laundry is stuck to the drum wall. Spun up, it shoves the machine with an out-of-balance
force of up to 1.5× its weight, the classic unbalanced spin cycle that wanders across the room. The policy has
one control, a speed knob for the drum. It learned to sit at about 40 rad/s (~380 rpm), where the machine
crabs sideways and yaws, and to use spin direction and speed changes to steer.

- `toy_rl/assets/make_washer.py` fetches "Washing Machine" by bitman (CC BY 4.0, via Objaverse) and converts it to USD
  with PBR materials, a glass porthole and a procedural drum full of laundry. Physics uses simple colliders.
  Attribution is in the script docstring and `third_party/washer/LICENSE_NOTE.md`.
- `toy_rl/assets/washer_cfg.py`: drum motor velocity loop, 60 N·m, capped at 60 rad/s (~570 rpm)
- `toy_rl/tasks/washer/`: the task (`Toy-Washer-Walk`), the rewards and the PPO config
- `scripts/scripted_gait_washer.py` sweeps fixed drum programs: creep from ~33 rad/s, crab and yaw at ~45, hop above ~50
- `scripts/film_washer.py` renders a chase cam that stays on the door side

Result (`v4`, 300 iters, ~7 min): about 4.5 goals per washer-minute, 7.6 cm/s path speed, hops at most ~1 cm
(airborne 0.6% of the time). About 10% of washers dither below walking speed in deterministic eval.

## Bedslinger Walk

A small bed-slinger 3D printer (~5.4 kg, procedural model) that walks across a desk using **only its printer
axes**: bed (Y), gantry (Z) and toolhead (X). The policy discovers stick-slip locomotion: fling the bed hard
(the feet slip), ease it back (the feet grip), and drop the gantry to unload the feet. Real bed-slingers do this
by accident during fast prints. The axes are "overclocked" to ~2× a stock printer.

- `toy_rl/assets/make_bedslinger.py`, `toy_rl/assets/bedslinger_cfg.py`, `toy_rl/tasks/bedslinger/`
- `scripts/scripted_gait.py`: hand-written sawtooth gait (~0.9 cm/s)

Result (`walk_v2`, 300 iters, retrained after the deg/s fix): in eval it slides 95% of the time at 15.5 cm/s,
never leaves the ground or topples, and reaches 41 goals per minute. It learned a fast vibrating shuffle rather
than a slow inch-worm.

## Wok Toss (LLM benchmark)

Not RL: a language model writes the controller for a UR12e-style arm tossing rice in a wok, tests it and rewrites it.
The score is how many iterations it takes until none of 12,000 grains is spilled. Over 6 runs per model, Opus 5.6 needed
2.2 on average and Opus 5.5 at least 5.0. Rules, results and caveats: [`toy_rl/wok/README.md`](toy_rl/wok/README.md).
Video: `media/wok/opus55_vs_opus56_wok_race.mp4`.

## Gotchas found along the way

- Reallusion characters (Isaac `People/Characters`): pose them from the skeleton's **bind** transforms, not
  its rest transforms, or the skin tears. And their toe joints are named `L_MidToe1`, `R_IndexToe1`, ...,
  so a name filter for "Mid"/"Index" fingers drags the sneakers along with the hand.
- `pgrep -f`/`pkill -f` patterns match the shell running them, because the pattern is in its own command
  line. Wait on PIDs instead.

- `PhysxRigidBodyCfg.max_angular_velocity` is in **deg/s**. A "sensible" 20 capped the fridge door and
  tilting at 20°/s. Fixing it doubled the fridge's walking speed.
- A tight PhysX joint velocity limit freezes a heavily loaded prismatic joint (the fridge feet).
- `resolve_task_config` runs Hydra, which re-parses `sys.argv`. Standalone scripts clear argv after argparse.
- Kit ends the process when the `launch_simulation` block exits, so put post-processing inside it.
- The headless Kit viewport ignores `focal_length` for recording. Frame shots by camera position.
- Isaac Lab 3.0's RTX camera sensors render loose rigid bodies but not our articulations; the Kit viewport renders both.
- Don't import pip's `pxr` before Kit starts: it breaks Kit's own USD. Build USDs in a subprocess instead.
- UR10e asset: `wrist_3_link`'s frame is at the wrist-3 joint, not the flange. The open 2F-85's tips are
  0.148 m below it. Its default `shoulder_pan = π` faces away from +x.
- The 2F-85's linkage binds if `finger_joint` is driven past ~0.4 rad with nothing between the pads, and the
  arm blows up on its next move.
- USD bounding boxes of articulation links are stale at runtime (physics state lives in Fabric). Measure
  offsets by contact instead.
- PhysX contact force = impulse / dt. A 1 cm drop reads as a 25 N spike. Judge breakage by impact speed
  or by sustained force, not by peak force.
- Every `.item()`/`float()` on a GPU tensor is a sync. Reading ~30 sensors that way each physics step made the
  sim 20× slower than real time; one `torch.cat(...).cpu()` per step fixed it.
- PhysX switches to dynamic friction at the first slip, so a part on a slope stays put only if its *dynamic*
  friction beats the slope.

## Adding another silly thing

Drop a new package in `toy_rl/tasks/` that calls `gym.register` in its `__init__`. `toy_rl/tasks/__init__.py`
imports every sub-package, and the `isaaclab` CLI finds them through the `isaaclab.tasks` entry point in
`pyproject.toml`.

## License

The code is MIT, see [`LICENSE`](LICENSE). Third-party assets are not in this repo and keep their own licenses: the washing
machine is "Washing Machine" by bitman (CC BY 4.0, via Objaverse), the kitchens, fridge and other props are NVIDIA's, and
the UR10e model for the wok toss comes from MuJoCo Menagerie.
