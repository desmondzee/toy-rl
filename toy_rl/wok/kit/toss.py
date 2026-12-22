"""One attempt = one iteration. Runs the simulator on the machine named in run.json."""

import json
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

here = Path(__file__).resolve().parents[1]
cfg = json.loads((here / ".harness" / "run.json").read_text())
led = here / "attempts" / "ledger.jsonl"
done = [json.loads(x) for x in led.read_text().splitlines()] if led.exists() else []
if any(r["perfect"] for r in done):
    sys.exit("You already have a perfect attempt. Stop here.")
n = len(done) + 1
if n > cfg["max_attempts"]:
    sys.exit("No attempts left.")
note = " ".join(sys.argv[1:]).strip()
if not note:
    sys.exit('Say what you changed: ./toss "..."  (no attempt used)')
d = here / "attempts" / f"{n:02d}"
if d.exists():
    sys.exit(f"{d} exists: is another attempt still running?")
d.mkdir(parents=True)
shutil.copy(here / "controller.py", d / "controller.py")
seeds = [cfg["seed_base"] + 10 * n + k for k in range(4)]  # same rice for every run at the same iteration
args = f"-m toy_rl.wok.attempt --seeds {' '.join(map(str, seeds))}"
t0 = time.time()
if cfg["host"] == "local":
    cmd = f"cd {cfg['root']} && .venv/bin/python {args} --controller {shlex.quote(str(d / 'controller.py'))} --out {d}/result.json --log {d}/log.npz"
    p = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True)
else:
    ssh, rd = cfg["ssh"], f"runs/{cfg['run']}/{n:02d}"
    sh = " ".join(map(shlex.quote, ssh))
    cmd = (f"{sh} {cfg['host']} 'cd {cfg['root']} && mkdir -p {rd}' && rsync -a -e {shlex.quote(sh)} {d}/controller.py {cfg['host']}:{cfg['root']}/{rd}/ && "
           f"{sh} {cfg['host']} 'cd {cfg['root']} && .venv/bin/python {args} --controller {rd}/controller.py --out {rd}/result.json --log {rd}/log.npz' && "
           f"rsync -a -e {shlex.quote(sh)} {cfg['host']}:{cfg['root']}/{rd}/ {d}/")
    p = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True)
if not (d / "result.json").exists():
    shutil.rmtree(d)
    sys.exit("The simulator could not run (no attempt used):\n" + (p.stderr or p.stdout)[-2500:])
r = json.loads((d / "result.json").read_text())
row = dict(n=n, note=note, perfect=r["perfect"], total_outside=r["total_outside"], min_tosses=r["min_tosses"],
           tosses=[w["tosses"] for w in r["woks"]], outside=[w["outside"] for w in r["woks"]], error=r["error"],
           at=time.time(), wall_s=round(time.time() - t0, 1))
with led.open("a") as f:
    f.write(json.dumps(row) + "\n")
print(f"ITERATION {n}/{cfg['max_attempts']}: {'PERFECT' if r['perfect'] else 'not perfect'} - "
      f"{r['total_outside']} grains outside, fewest tosses {r['min_tosses']} (need 10)")
if r["error"]:
    print(f"The controller failed at t = {r['seconds_run']} s:\n{r['error']}")
for i, (w, pr) in enumerate(zip(r["woks"], r["params"])):
    tl = w["toss_log"]
    pk = ", ".join(f"{x['t']}s {x['share']:.0%} {x['travel_cm']:.0f}cm {x['height_cm']:.0f}cm" for x in tl[:12])
    print(f"wok {i}: {w['tosses']} tosses, {w['outside']} outside | grain mu {pr['mu_grain']:.2f}, wok mu {pr['mu_wok']:.2f}, "
          f"sticky {pr['cohesion']:.2f} | speed-limited {w['ticks_speed_limited']} of the time" + (f" | {w['hit_burner']}" if w['hit_burner'] else '') + "\n"
          f"   tosses (time, share of grains, travel back, height above rim) {pk or 'none'}\n   lost per second {w['lost_per_second']} over {w['lost_over_side']}")
print(f"details: attempts/{n:02d}/")
