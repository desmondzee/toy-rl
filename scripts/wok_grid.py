"""2x2 comparison video: each model's first iteration and its perfect iteration, with live counters.

    python scripts/wok_grid.py --out media/wok_grid.mp4 --panel "Opus 5.5|1|clip.mp4|run.json|log.npz" ... (4 panels, row by row)

A sixth field on a panel is an extra line of text.
"""

import argparse
import json
import subprocess

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ap = argparse.ArgumentParser()
ap.add_argument("--panel", action="append", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--wok", type=int, default=0)
ap.add_argument("--fps", type=int, default=30)
ap.add_argument("--hold", type=float, default=3.0, help="seconds to hold the last frame")
ap.add_argument("--still", type=float, help="write one PNG at this time instead")
a = ap.parse_args()

W, H, GAP = 1920, 1080, 8  # each panel; the grid is 4K
FF = imageio_ffmpeg.get_ffmpeg_exe()
FD = "/usr/share/fonts/truetype/dejavu/DejaVuSans"
f_big, f_mid, f_num = (ImageFont.truetype(FD + s, n) for s, n in (("-Bold.ttf", 54), (".ttf", 36), ("-Bold.ttf", 78)))
WHITE, DIM, GOOD, BAD = (255, 255, 255), (222, 222, 226), (126, 226, 148), (255, 122, 104)


class Panel:
    def __init__(self, spec):
        f = spec.split("|")
        self.model, self.it, clip, res, log = f[:5]
        self.extra = f[5] if len(f) > 5 else ""
        self.r, self.log = json.load(open(res)), np.load(log)
        self.land = [x["t"] for x in self.r["woks"][a.wok]["toss_log"]]
        self.p = subprocess.Popen([FF, "-loglevel", "error", "-i", clip, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
        self.img = None

    def frame(self, t):
        b = self.p.stdout.read(W * H * 3)
        if len(b) == W * H * 3:
            self.img = Image.frombytes("RGB", (W, H), b)
        im = self.img.copy()
        shade = Image.new("L", (1, H), 0)  # darken top and bottom so the text reads
        for y in range(H):
            shade.putpixel((0, y), int(150 * max(0, 1 - y / 230) + 185 * max(0, (y - H + 250) / 250)))
        im.paste((0, 0, 0), (0, 0), shade.resize((W, H)))
        d = ImageDraw.Draw(im)
        k = min(int(t / 0.008), len(self.log["t"]) - 1)
        out, tosses = int(self.log["grains_out"][k, a.wok]), sum(x <= t for x in self.land)
        d.text((48, 36), f"{self.model}  ·  iteration {self.it}", font=f_big, fill=WHITE)
        tot, n = self.r["total_outside"], sum(w["grains"] for w in self.r["woks"])
        verdict = "PERFECT: 0" if self.r["perfect"] else f"{tot:,}"
        d.text((48, 106), f"{verdict} of {n:,} grains lost across all 4 woks" + (f"  ·  {self.extra}" if self.extra else ""),
               font=f_mid, fill=GOOD if self.r["perfect"] else DIM)
        d.text((48, H - 158), f"{out:,}", font=f_num, fill=BAD if out else GOOD)
        d.text((48, H - 68), "grains outside this wok", font=f_mid, fill=DIM)
        d.text((620, H - 158), f"{tosses}", font=f_num, fill=WHITE)
        d.text((620, H - 68), "tosses", font=f_mid, fill=DIM)
        return im


panels = [Panel(s) for s in a.panel]
GW, GH = 2 * W, 2 * H
n = round(20.0 * a.fps)
enc = None
if a.still is None:
    enc = subprocess.Popen([FF, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{GW}x{GH}", "-r", str(a.fps), "-i", "-",
                            "-c:v", "libx264", "-crf", "20", "-preset", "medium", "-pix_fmt", "yuv420p", "-movflags", "+faststart", a.out], stdin=subprocess.PIPE)
for k in range(n):
    g = Image.new("RGB", (GW, GH), (0, 0, 0))
    for i, p in enumerate(panels):
        g.paste(p.frame(k / a.fps), ((i % 2) * W, (i // 2) * H))
    d = ImageDraw.Draw(g)
    d.rectangle([W - GAP // 2, 0, W + GAP // 2, GH], fill=(0, 0, 0))
    d.rectangle([0, H - GAP // 2, GW, H + GAP // 2], fill=(0, 0, 0))
    if a.still is not None:
        if k / a.fps >= a.still:
            g.save(a.out)
            break
        continue
    enc.stdin.write(g.tobytes())
if enc:
    for _ in range(round(a.hold * a.fps)):
        enc.stdin.write(g.tobytes())
    enc.stdin.close()
    enc.wait()
print("wrote", a.out)
