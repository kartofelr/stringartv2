"""Benchmark the generator on every image in images/ (800 nails by default).

    python src/benchmark.py              # main run, renders to out/
    python src/benchmark.py --compare    # also time the baselines and check they agree

Full-HD inputs (1920x1080) are cropped to the central 1080x1080 square,
which holds the circular board, so the working resolution is 1080.
"""

import argparse
import glob
import os
import time

import numba
import numpy as np
from PIL import Image, ImageDraw

import stringart as sa


def fmt(t):
    return f"{t:.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nails", type=int, default=800)
    ap.add_argument("-x", "--strength", type=float, default=0.1)
    ap.add_argument("--min-dist", type=int, default=20)
    ap.add_argument("--images", default="images/*.jpg")
    ap.add_argument("--out", default="out")
    ap.add_argument("--compare", action="store_true",
                    help="also run 1-thread and rescoring baselines and the non-antialiased mode")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    paths = sorted(glob.glob(a.images))
    threads = numba.get_num_threads()
    lines = [f"# String art benchmark: {len(paths)} images, {a.nails} nails, x = {a.strength}\n"]

    def log(s=""):
        print(s, flush=True)
        lines.append(s)

    # JIT: compiles on the first run, loads from numba's on-disk cache afterwards
    t = time.perf_counter()
    tiny = sa.Board(16, 32)
    tiny.generate(np.full((32, 32), 0.5), max_lines=5)
    tiny.generate(np.full((32, 32), 0.5), max_lines=5, method="rescore")
    jit = time.perf_counter() - t

    targets = {os.path.basename(p).rsplit(".", 1)[0]: sa.load_target(p) for p in paths}
    W = next(iter(targets.values())).shape[0]
    t = time.perf_counter()
    board = sa.Board(a.nails, W)
    build = time.perf_counter() - t

    log(f"machine: {threads} numba threads ({numba.threading_layer()}), numba {numba.__version__}")
    log(f"JIT compile / cache load: {fmt(jit)} s (once per process)")
    log(f"board build: {fmt(build)} s (once per (nails, resolution), reused for every image): "
        + ", ".join(f"{k} {fmt(v)} s" for k, v in board.timings.items()))
    log(f"board: {board.n_lines} chords, {len(board.ca)} canonical, "
        f"{len(board.data) / 1e6:.1f}M index entries, {board.nbytes() / 2**20:.0f} MB")
    log()
    log("| image | lines | load (s) | radon (s) | greedy (s) | total (s) | ms/line |")
    log("|---|---:|---:|---:|---:|---:|---:|")
    results = {}
    sums = np.zeros(5)
    for (name, target), path in zip(targets.items(), paths):
        t = time.perf_counter()
        sa.load_target(path)
        load = time.perf_counter() - t
        seq, r, tm = board.generate(target, a.strength, a.min_dist)
        total = load + tm["radon"] + tm["greedy"]
        results[name] = (seq, r)
        log(f"| {name} | {len(seq) - 1} | {fmt(load)} | {fmt(tm['radon'])} | "
            f"{fmt(tm['greedy'])} | {fmt(total)} | {1e3 * tm['greedy'] / (len(seq) - 1):.3f} |")
        sums += (len(seq) - 1, load, tm["radon"], tm["greedy"], total)
        Image.fromarray(sa.render(target, r)).save(f"{a.out}/{name}.png")
        np.savetxt(f"{a.out}/{name}_nails.txt", seq, fmt="%d")
    k = len(targets)
    log(f"| **mean** | {sums[0] / k:.0f} | {fmt(sums[1] / k)} | {fmt(sums[2] / k)} | "
        f"{fmt(sums[3] / k)} | {fmt(sums[4] / k)} | {1e3 * sums[3] / sums[0]:.3f} |")
    log(f"| **all {k}** | {sums[0]:.0f} | {fmt(sums[1])} | {fmt(sums[2])} | "
        f"{fmt(sums[3])} | {fmt(sums[4])} | |")
    log()

    # overview: original | string art
    thumb = 360
    sheet = Image.new("L", (2 * thumb + 10, (thumb + 20) * len(targets)), 255)
    d = ImageDraw.Draw(sheet)
    for i, (name, target) in enumerate(targets.items()):
        y = i * (thumb + 20)
        orig = Image.fromarray(((1 - target) * 255).astype(np.uint8)).resize((thumb, thumb), Image.LANCZOS)
        art = Image.fromarray(sa.render(target, results[name][1])).resize((thumb, thumb), Image.LANCZOS)
        sheet.paste(orig, (0, y + 18))
        sheet.paste(art, (thumb + 10, y + 18))
        d.text((2, y + 2), f"{name}: {len(results[name][0]) - 1} lines", fill=0)
    sheet.save(f"{a.out}/overview.jpg", quality=85)

    if a.compare:
        log("## Same images, other methods (greedy time, s)\n")
        log("| image | index, 1 thread | rescore, " + str(threads) + " threads | rescore, 1 thread "
            "| same nails | no antialiasing, index, " + str(threads) + " threads (lines) |")
        log("|---|---:|---:|---:|:---:|---:|")
        fast = sa.Board(a.nails, W, aa=False)
        for name, target in targets.items():
            seq = results[name][0]
            numba.set_num_threads(1)
            s1, _, t1 = board.generate(target, a.strength, a.min_dist)
            s2, _, t2 = board.generate(target, a.strength, a.min_dist, method="rescore")
            numba.set_num_threads(threads)
            s3, _, t3 = board.generate(target, a.strength, a.min_dist, method="rescore")
            s4, _, t4 = fast.generate(target, a.strength, a.min_dist)
            same = all(np.array_equal(seq, s) for s in (s1, s2, s3))
            log(f"| {name} | {fmt(t1['greedy'])} | {fmt(t3['greedy'])} | {fmt(t2['greedy'])} "
                f"| {'yes' if same else 'NO'} | {fmt(t4['greedy'])} ({len(s4) - 1}) |")
        log()

    with open(f"{a.out}/benchmark.md", "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
