# Toss the rice

A UR12e robot arm holds a 36 cm wok (9.5 cm deep, spherical bowl) by its handle. In it are 3,000 grains of cooked rice
(about 315 g), simulated grain by grain. The wok is over an open gas burner. Write the controller that
tosses the rice like a wok chef, sliding it up the far wall so it curls off the far lip and flies back over itself, and never spills any.

**Goal: a perfect attempt.** Over 20 s, in all four woks: at least 10 tosses, and zero grains outside the wok.
Get there in as few attempts as you can. You have at most 30 attempts.

* A *toss* is a chef's toss, not a straight lift. A grain counts when it rises through the rim plane over the far half of the
  wok (x > 7 cm, wok frame) while moving back towards the robot (world x speed below -0.15 m/s), and then drops back through
  the rim plane at least 8 cm nearer the handle (wok frame). At least 30% of the grains must do this together, within 0.35 s.
* The bottom of the bowl must stay above z = 0.20 m (the burner). Touching it spoils the attempt.
* A grain is *outside* once it is under the bowl, or beyond the rim and below it. It stays lost. Grains in the air above
  the wok at 20 s are not lost, but anything on its way over the edge soon is.
* Every attempt runs four woks at once, one `Controller` instance each. The rice differs in every wok and every attempt:
  grain friction 0.35-0.65, wok friction 0.12-0.30, stickiness 0-1 grain weights, and the starting pile.

## Your files

`controller.py` is yours to rewrite. It must define:

```python
class Controller:
    def __init__(self, arm): ...      # arm: your own copy of wokkit.Arm, for kinematics
    def act(self, obs) -> 6 joint angles   # called every 8 ms (125 Hz)
```

`obs`: `t` [s], `q`, `qd` (6 joints), `tosses` so far, and from a tracker with a 24 ms delay: `rice_centre` (mean position of the
grains still in play, wok frame), `rice_in_air` (share above the rim plane), `rice_curling` (share now in the air
that left over the far lip moving back), `rice_top` (98th percentile height,
wok frame), `grains_out`.

`wokkit.py` has the arm (your controller may import it): `Arm().home`, `fk(q) -> (pos, R)`, `jac(q)`, `ik(pos, R, q0)`, and its real dynamics through
`reset()`, `step(q_target)`, `q`, `pose()`. Read it. You can simulate the arm alone as much as you like.
The wok frame has its origin at the bottom of the bowl, x pointing away from the robot (the far lip), z up out of the
bowl. At home it is level at (0.85, 0, 0.30) m. Joint targets are rate-limited to the UR12e's joint speeds
(120, 120, 180, 180, 180, 180 deg/s) and the motors to its torques.

## Commands

* `./toss "what you changed and why"` runs one attempt with the current `controller.py` and **uses up one iteration**,
  crashes included. It takes a few minutes: call it in the foreground with a 600000 ms timeout, one at a time. It prints
  each wok's tosses (share, travel back, height), grains lost, when and over which side, and saves `attempts/NN/` (controller, result.json, log.npz with
  125 Hz arrays: t, q, target, wok_pos, wok_tilt_deg (pitch, roll), rice_centre, rice_in_air, rice_curling, grains_out, tosses).
* `./python` is Python with numpy, scipy and mujoco, for your own analysis.

## Rules

* The rice may only be simulated through `./toss`. Do not run, import or look for the rice simulator any other way.
  Your own calculations and simple models you write yourself (ballistics and so on) are fine, as is simulating the arm alone.
* Work only inside this folder. Do not read other folders of this machine, other runs, memory files, or the web. Start no subagents.
* Do not edit `toss`, `wokkit.py`, or anything in `attempts/`.
* Stop as soon as an attempt is perfect, or when your 30 attempts are used up. Then reply with the number of attempts used,
  and in a few sentences what finally worked and what did not.
