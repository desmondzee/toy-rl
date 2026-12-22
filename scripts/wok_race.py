"""Side-by-side race: both models play iteration 1, 2, 3... in sync, with grains lost per iteration charted underneath.

    python scripts/wok_race.py plan  --left s2 --right s3 --names "Opus 5.5" "Opus 5.6"        # list the footage needed
    python scripts/wok_race.py make  --left s2 --right s3 --names "Opus 5.5" "Opus 5.6" --out media/wok/race.mp4

Clips are logs/wok_film/<run>_<NN>_race.mp4, 1920x1500. The first and last iterations play in real time, those between are
sped up. Failed attempts show their closing seconds, so the live count ends on the score. A model that reaches a perfect
iteration keeps playing it, stamped, while the other carries on.
"""

import argparse
import json
import math
import subprocess
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ap = argparse.ArgumentParser()
ap.add_argument("cmd", choices=["plan", "make"])
ap.add_argument("--left", required=True)
ap.add_argument("--right", required=True)
ap.add_argument("--names", nargs=2, required=True)
ap.add_argument("--out")
ap.add_argument("--wok", type=int, default=0, help="which of the four woks the clips show")
ap.add_argument("--ends", type=float, nargs=2, default=[3.5, 3.7], help="real-time seconds of the first and the last iteration")
ap.add_argument("--mid", type=float, default=3.2, help="seconds of footage of each iteration between")
ap.add_argument("--fast", type=float, default=4.0, help="playback speed of the iterations between")
ap.add_argument("--fps", type=int, default=30)
ap.add_argument("--still", type=float)
a = ap.parse_args()
ROOT = Path(__file__).resolve().parents[1]
FILM = ROOT / "logs" / "wok_film"
W, H, STRIP, GAP = 1920, 1500, 660, 8
FF = imageio_ffmpeg.get_ffmpeg_exe()


def ledger(run):
    return [json.loads(x) for x in (ROOT / "logs/wok" / run / "attempts/ledger.jsonl").read_text().splitlines()]


L = [ledger(a.left), ledger(a.right)]
N = max(len(x) for x in L)
foot = [a.ends[0], *[a.mid] * (N - 2), a.ends[1]]  # seconds of footage per iteration
durs = [x if k in (0, N - 1) else x / a.fast for k, x in enumerate(foot)]  # seconds on screen
starts = np.r_[0, np.cumsum(durs)]

if a.cmd == "plan":
    for s, run in enumerate((a.left, a.right)):
        for k, r in enumerate(L[s]):
            print(run, f"{k + 1:02d}", "0 20" if r["perfect"] else f"{20 - foot[k]:g} 20")
    raise SystemExit

FD = "/usr/share/fonts/truetype/dejavu/DejaVuSans"
F = lambda n, b=True: ImageFont.truetype(FD + ("-Bold.ttf" if b else ".ttf"), n)  # noqa: E731
INK, DIM, FAINT, BG = (245, 245, 247), (168, 170, 178), (62, 64, 72), (13, 13, 16)
BAD, GOOD = (240, 112, 88), (112, 220, 140)


class Clip:
    """Footage by simulation time. Failed attempts were filmed up to t = 20 s, perfect ones from t = 0."""

    def __init__(self, run, k, perfect):
        self.stem = FILM / f"{run}_{k:02d}"
        self.log = np.load(f"{self.stem}_log.npz")
        self.len = imageio_ffmpeg.count_frames_and_secs(f"{self.stem}_race.mp4")[0]
        self.t0 = 0.0 if perfect else 20.0 - self.len / a.fps
        first = float(self.log["t"][np.argmax(self.log["tosses"][:, a.wok] > 0)]) if perfect else 0.0
        self.begin = max(first - 1.2, 0.0)  # where a perfect clip starts playing: just before its first toss
        self.p = None

    def at(self, t):
        want = min(max(round((t - self.t0) * a.fps), 0), self.len - 1)
        if self.p is None or want < self.n - 1:
            self.p = subprocess.Popen([FF, "-loglevel", "quiet", "-i", f"{self.stem}_race.mp4", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
            self.n = 0
        while self.n <= want:
            self.b = self.p.stdout.read(W * H * 3)
            self.n += 1
        return Image.frombytes("RGB", (W, H), self.b)


shade = Image.new("L", (1, H), 0)
for y in range(H):
    shade.putpixel((0, y), int(150 * max(0, 1 - y / 260)))
shade = shade.resize((W, H))
scale = max(r["total_outside"] for x in L for r in x)


def bar_h(v, full):
    return 0 if v == 0 else full * (0.10 + 0.90 * math.log10(v) / max(math.log10(max(scale, 10)), 1))


def strip(side, k, live):
    """Bars for iterations up to k (0-based); the current one pulses in as an outline until its clip is over."""
    im = Image.new("RGB", (W, STRIP), BG)
    d = ImageDraw.Draw(im)
    d.text((56, 28), "Grains spilled per iteration", font=F(34, False), fill=DIM)
    x0, x1, base, full = 56, W - 56, STRIP - 86, STRIP - 230
    d.line([x0, base, x1, base], fill=FAINT, width=3)
    slot = min((x1 - x0) / N, 300)
    for i in range(N):
        cx, bw = x0 + slot * (i + 0.5), slot * 0.62
        shown = i < len(L[side]) and i <= k
        d.text((cx, base + 16), str(i + 1), font=F(34, shown), fill=INK if i == min(k, len(L[side]) - 1) else (DIM if shown else FAINT), anchor="ma")
        if not shown:
            continue
        r = L[side][i]
        if r["perfect"]:
            d.ellipse([cx - 40, base - 104, cx + 40, base - 24], fill=GOOD)
            d.line([(cx - 18, base - 64), (cx - 4, base - 49), (cx + 20, base - 80)], fill=BG, width=10, joint="curve")
            continue
        h = bar_h(r["total_outside"], full)
        d.rectangle([cx - bw / 2, base - h, cx + bw / 2, base], fill=BAD if i == min(k, len(L[side]) - 1) else (150, 76, 64))
        txt = f"{r['total_outside']:,}" if r["total_outside"] else "too few tosses"
        d.text((cx, base - h - 12), txt, font=F(min(34, max(18, int(slot / 5)))), fill=INK, anchor="ms")
    return im


GW, GH = 2 * W, H + STRIP
enc = None
if a.still is None:
    enc = subprocess.Popen([FF, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{GW}x{GH}", "-r", str(a.fps), "-i", "-",
                            "-c:v", "libx264", "-crf", "19", "-preset", "medium", "-pix_fmt", "yuv420p", "-movflags", "+faststart", a.out], stdin=subprocess.PIPE)
clips, cur, since = [None, None], [-1, -1], [0, 0]
total = float(starts[-1])
for f in range(round(total * a.fps)):
    t = f / a.fps
    k = min(int(np.searchsorted(starts, t + 1e-9, side="right")) - 1, N - 1)
    g = Image.new("RGB", (GW, GH), BG)
    for s, run in enumerate((a.left, a.right)):
        i = min(k, len(L[s]) - 1)
        r = L[s][i]
        if cur[s] != i:
            clips[s], cur[s], since[s] = Clip(run, i + 1, r["perfect"]), i, k
        c = clips[s]
        into = (t - starts[k]) * (foot[k] / durs[k])  # footage seconds into this iteration
        if not r["perfect"]:
            tc = 20.0 - foot[k] + into
        elif k == N - 1:
            tc = c.begin + into  # both sides restart on the last cut
        else:
            tc = c.begin + sum(foot[since[s]:k]) + into
        im = c.at(tc)
        im.paste((0, 0, 0), (0, 0), shade)
        d = ImageDraw.Draw(im)
        d.text((56, 40), a.names[s], font=F(76), fill=INK)
        d.text((56, 136), f"Iteration {i + 1}", font=F(54), fill=GOOD if r["perfect"] else INK)
        j = min(int(tc / 0.008), len(c.log["t"]) - 1)
        out = int(c.log["grains_out"][j].sum())  # all four woks, like the bars
        d.text((W - 56, 36), f"{out:,}", font=F(96), fill=BAD if out else GOOD, anchor="ra")
        d.text((W - 56, 146), "grains spilled", font=F(34, False), fill=INK, anchor="ra")
        if r["perfect"]:
            lab = "PERFECT"
            w = d.textlength(lab, font=F(56))
            d.rounded_rectangle([W / 2 - w / 2 - 40, H - 150, W / 2 + w / 2 + 40, H - 46], 22, fill=GOOD)
            d.text((W / 2, H - 98), lab, font=F(56), fill=BG, anchor="mm")
        g.paste(im, (s * W, 0))
        g.paste(strip(s, k, tc), (s * W, H))
    ImageDraw.Draw(g).rectangle([W - GAP // 2, 0, W + GAP // 2, GH], fill=(0, 0, 0))
    if a.still is not None:
        if t >= a.still:
            g.save(a.out)
            break
        continue
    enc.stdin.write(g.tobytes())
if enc:
    enc.stdin.close()
    enc.wait()
print("wrote", a.out)
