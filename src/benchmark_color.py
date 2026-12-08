"""Colour mode: GPU (Metal) vs CPU (numba) on every image.

    python src/benchmark_color.py                      # CMYK threads on a white board
    python src/benchmark_color.py --background auto    # per image, the better of white / black
    python src/benchmark_color.py --verify             # also replays every GPU move in float64

Writes out/benchmark_color.md and out/color/ (renders, winding lists, overview).
Per-image times exclude reading the JPEG. CPU = Radon sums (3 channels) +
greedy; GPU = residual upload + greedy. With --background auto the GPU first
generates on both boards to choose (that time is listed separately), then
both CPU and GPU are timed on the chosen board.
"""

import argparse
import glob
import os
import time

import numba
import numpy as np
from PIL import Image, ImageDraw

import stringart as sa
import stringart_color as sc
from stringart_gpu import GpuBoard


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nails", type=int, default=800)
    ap.add_argument("-x", "--strength", type=float, default=0.1, help="strength of every thread")
    ap.add_argument("--strengths", default=None, help="per-thread override, e.g. C=0.1,K=0.08")
    ap.add_argument("--background", choices=["white", "black", "auto"], default="white")
    ap.add_argument("--min-dist", type=int, default=20)
    ap.add_argument("--images", default="images/*.jpg")
    ap.add_argument("--out", default="out")
    ap.add_argument("--verify", action="store_true", help="float64 replay of every GPU move")
    a = ap.parse_args()
    pals = {bg: sc.parse_palette(a.strength, a.strengths, bg) for bg in sc.BACKGROUNDS}
    os.makedirs(f"{a.out}/color", exist_ok=True)
    paths = sorted(glob.glob(a.images))
    images = {os.path.basename(p).rsplit(".", 1)[0]: sc.load_rgb(p) for p in paths}
    W = next(iter(images.values())).shape[0]
    used = sc.BACKGROUNDS if a.background == "auto" else (a.background,)
    lines = [f"# Colour string art: {len(paths)} images, {a.nails} nails, {W}x{W}, "
             f"background {a.background}\n",
             "Threads: " + "; ".join(f"{bg} board " + ", ".join(
                 f"{t.name} rgb{tuple(t.rgb)} x = {t.strength}" for t in pals[bg]) for bg in used)]

    def log(s=""):
        print(s, flush=True)
        lines.append(s)

    t = time.perf_counter()
    gb = GpuBoard(a.nails, W)
    gpu_build = time.perf_counter() - t
    t = time.perf_counter()
    cpu = sa.Board(a.nails, W)
    cpu_build = time.perf_counter() - t
    first = next(iter(images.values()))
    for bg in used:                                                  # warm-up
        gb.generate_color(sc.target_for(first, bg), pals[bg], a.min_dist, 20, background=bg)
        sc.generate_color(cpu, sc.target_for(first, bg), pals[bg], a.min_dist, 20, background=bg)

    log(f"GPU: {gb.dev.name()}, Metal via PyObjC. CPU: {numba.get_num_threads()} numba threads.")
    log(f"One-time setup (shared with greyscale): GPU board {gpu_build:.2f} s, "
        f"{gb.nbytes / 2**20:.0f} MB; CPU board {cpu_build:.2f} s, {cpu.nbytes() / 2**20:.0f} MB.")
    log(f"Threads start spread around the circle at nails "
        f"{', '.join(str(s) for s in sc.default_starts(a.nails, 4))}.")
    if a.background == "auto":
        log("Board choice: generate on both boards, keep black only if its blur error "
            "(RMS difference to the image after a 2 px Gaussian blur) is at least 5% lower.")
    log()
    auto = a.background == "auto"
    log("| image | board |" + (" blur err white | blur err black | choice GPU (s) |" if auto else "")
        + " moves | per thread | same moves | CPU (s) | GPU (s) | speedup | GPU us/move |"
        + (" max gain gap |" if a.verify else ""))
    log("|---|---|" + ("---:|---:|---:|" if auto else "") + "---:|---|---:|---:|---:|---:|---:|"
        + ("---:|" if a.verify else ""))
    tot = np.zeros(4)
    results = {}

    def run(target, pal, bg):
        return gb.generate_color(target, pal, a.min_dist, background=bg)

    for name, rgb in images.items():
        row = f"| {name} |"
        if auto:
            t = time.perf_counter()
            bg, res = sc.choose_background(rgb, run, pals)
            choose_s = time.perf_counter() - t
            tot[3] += choose_s
            row = (f"| {name} | **{bg}** | {res['white'][4]:.4f} | {res['black'][4]:.4f} | "
                   f"{choose_s:.2f} |")
        else:
            bg = a.background
            row += f" {bg} |"
        pal = pals[bg]
        target = sc.target_for(rgb, bg)
        mc, _, _, tc = sc.generate_color(cpu, target, pal, a.min_dist, background=bg)
        mg, st, rg, tg = gb.generate_color(target, pal, a.min_dist, background=bg)
        c_s = tc["radon"] + tc["greedy"]
        g_s = tg["upload"] + tg["greedy"]
        m = min(len(mc), len(mg))
        diff = np.nonzero((mc[:m] != mg[:m]).any(1))[0]
        same = "all" if len(diff) == 0 and len(mc) == len(mg) else f"first {diff[0] if len(diff) else m}"
        per = " ".join(f"{k} {v}" for k, v in sc.thread_counts(mg, pal).items())
        row += (f" {len(mg)} | {per} | {same} | {c_s:.2f} | {g_s:.3f} | {c_s / g_s:.1f}x | "
                f"{1e6 * tg['greedy'] / max(len(mg), 1):.0f} |")
        if a.verify:
            gains, r, _ = sc.replay_color(cpu, target, mg, st, pal, a.min_dist, bg)
            K = len(mg)
            assert gains[K, 0] < 1e-5 and np.abs(rg - r).max() < 1e-4
            row += f" {(gains[:K, 0] - gains[:K, 1]).max():.0e} |"
        log(row)
        tot[:3] += (len(mg), c_s, g_s)
        results[name] = (bg, mg, rg)
        Image.fromarray(sc.render_color(target, rg, bg)).save(f"{a.out}/color/{name}.png")
        sc.write_moves(f"{a.out}/color/{name}_moves.txt", mg, st, pal, a.nails, bg)
    k = len(images)
    pad = " | |" if auto else ""
    log(f"| **all {k}** | |{pad}" + (f" {tot[3]:.2f} |" if auto else "")
        + f" {tot[0]:.0f} | | | {tot[1]:.2f} | {tot[2]:.2f} | {tot[1] / tot[2]:.1f}x | "
        f"{1e6 * tot[2] / tot[0]:.0f} |" + (" |" if a.verify else ""))
    with open(f"{a.out}/benchmark_color.md", "w") as f:
        f.write("\n".join(lines) + "\n")

    # overview: original | colour string art
    thumb = 400
    sheet = Image.new("RGB", (2 * thumb + 10, (thumb + 20) * k), "white")
    d = ImageDraw.Draw(sheet)
    for i, (name, rgb) in enumerate(images.items()):
        y = i * (thumb + 20)
        bg, mg, rg = results[name]
        orig = Image.fromarray((rgb * 255 + 0.5).astype(np.uint8))
        art = Image.fromarray(sc.render_color(sc.target_for(rgb, bg), rg, bg))
        sheet.paste(orig.resize((thumb, thumb), Image.LANCZOS), (0, y + 18))
        sheet.paste(art.resize((thumb, thumb), Image.LANCZOS), (thumb + 10, y + 18))
        cnt = sc.thread_counts(mg, pals[bg])
        d.text((2, y + 2), f"{name}, {bg} board: {len(mg)} moves ("
               + ", ".join(f"{a} {b}" for a, b in cnt.items()) + ")", fill="black")
    sheet.save(f"{a.out}/color/overview.jpg", quality=88)


if __name__ == "__main__":
    main()
