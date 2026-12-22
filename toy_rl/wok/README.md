# Wok toss: how many iterations until no rice is spilled?

A UR12e-style arm holds a wok of 3,000 rice grains over a gas stove. A model writes the arm's controller, tests it, reads
the result and rewrites it, until every grain stays in. The score is the number of iterations that takes.

Video: `media/wok/opus55_vs_opus56_wok_race.mp4`. First half: Opus 5.6's best run against Opus 5.5's slowest. Second half:
each model's median run. The iterations between the first and the last play at 4x.

## Results

Iterations to a perfect attempt, 3 runs per model and task:

| | Swoosh (in the video) | Straight-up toss (earlier rules) | Mean of 6 |
|---|---|---|---|
| Opus 5.6 | 1, 3, 4 | 1, 1, 3 | 2.2 |
| Opus 5.5 | 4, 5, 6 | 2, 9, stopped after 3 | at least 5.0 |

Per-iteration records are in `results/`. Runs s1, s3, s5, r1, r3, r5 are Opus 5.6; s2, s4, s6, r2, r4, r6 are Opus 5.5.

- The sample is small. Run r2 was stopped, not perfect, when the rules changed to the swoosh.
- A setup mistake crashed each straight-up Opus 5.5 run once. Those crashes are not counted as iterations.
- Perfect means perfect on that attempt's four woks. On 12 unseen woks (36,000 grains) s1, s5 and s6 spilled nothing,
  s2 spilled 6 grains and s3 spilled 9. s4 was not tested.

## Rules

An attempt is 20 s with four woks (12,000 grains) that differ in friction and stickiness. It is perfect when no grain is
outside and every wok made at least 10 tosses. A toss counts when at least 30% of the rice leaves over the far lip moving
back towards the handle, and lands at least 8 cm nearer to it. See `kit/TASK.md` for what the models were told.

## Parts

- `rice.py`: discrete element simulation of the grains on the GPU (NVIDIA Warp). Not validated against real rice.
- `arm.py`, `env.py`: the arm in MuJoCo with speed and torque limits, and the judge. The arm feels the rice as a fixed mass.
- `attempt.py`: runs and scores one controller. `kit/`: the workspace a model gets. It never sees the rice simulator.
- `scripts/wok_bench.py`: set up runs and list scores. `scripts/wok_clip.sh`, `scripts/wok_film.py`: replay an attempt in Isaac Sim.
  `scripts/wok_race.py`: the side-by-side video.

The flames, and spilled rice coming to rest on the stove, are visual only.

Needs `mujoco`, `warp-lang`, `numpy` and `scipy`, plus Isaac Sim for the video, and MuJoCo Menagerie's
`universal_robots_ur10e` copied to `third_party/ur10e` with its main file named `ur10e.xml`.
