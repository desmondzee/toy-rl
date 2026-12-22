"""Set up and score the wok-tossing benchmark: which model reaches a perfect attempt in fewer iterations?

    python scripts/wok_bench.py setup a1 a2 ... [--host jarvis] # one sealed workspace per run, logs/wok/<run>
    python scripts/wok_bench.py table a1 a2 ...                 # iterations so far
"""

import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / "toy_rl" / "wok" / "kit"
OUT = ROOT / "logs" / "wok"


def setup(run, host, remote_root, ssh):
    d = OUT / run
    if d.exists():
        raise SystemExit(f"{d} exists")
    (d / ".harness").mkdir(parents=True)
    (d / "attempts").mkdir()
    shutil.copy(KIT / "TASK.md", d)
    shutil.copy(KIT / "controller.py", d)
    shutil.copy(KIT / "toss.py", d / ".harness" / "toss.py")
    arm = (ROOT / "toy_rl" / "wok" / "arm.py").read_text()
    arm = arm.replace("from toy_rl.wok.rice import DEPTH, RIM_R", "DEPTH, RIM_R = 0.095, 0.18  # wok depth and rim radius [m]")
    arm = arm.replace('Path(__file__).resolve().parents[2] / "third_party" / "ur10e" / "ur10e.xml"', f'Path("{d}/.harness/ur10e/ur10e.xml")')
    (d / "wokkit.py").write_text(arm)
    shutil.copytree(ROOT / "third_party" / "ur10e", d / ".harness" / "ur10e")
    cfg = dict(run=run, host=host, root=str(ROOT) if host == "local" else remote_root, ssh=ssh, max_attempts=30, seed_base=70000)
    (d / ".harness" / "run.json").write_text(json.dumps(cfg))
    py = ROOT / ".venv" / "bin" / "python"
    (d / "toss").write_text(f'#!/bin/bash\nexec {py} {d}/.harness/toss.py "$@"\n')
    (d / "python").write_text(f'#!/bin/bash\nexport PYTHONPATH={d}\nexec {py} "$@"\n')
    for f in ("toss", "python"):
        (d / f).chmod(0o755)
    print(d)


def table(run):
    led = OUT / run / "attempts" / "ledger.jsonl"
    rows = [json.loads(x) for x in led.read_text().splitlines()] if led.exists() else []
    print(f"== {run}: {len(rows)} iterations" + (", PERFECT" if rows and rows[-1]["perfect"] else ""))
    for r in rows:
        print(f"  {r['n']:2d}  out {r['total_outside']:5d} {str(r['outside']):26s} tosses {str(r['tosses']):18s} {r['wall_s']:.0f}s  {r['note'][:110]}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["setup", "table"])
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--host", default="local")
    ap.add_argument("--remote_root", default="toy-rl-wok")
    ap.add_argument("--ssh", nargs="+", default=["ssh"], help="ssh command, one word per argument")
    a = ap.parse_args()
    for r in a.runs:
        setup(r, a.host, a.remote_root, a.ssh) if a.cmd == "setup" else table(r)
