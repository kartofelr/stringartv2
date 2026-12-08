"""GPU (Metal) vs CPU (numba, pixel index) on every image in images/.

    python src/benchmark_gpu.py            # writes out/benchmark_gpu.md and out/gpu/
    python src/benchmark_gpu.py --verify   # also replays every GPU step in float64

Per-image times exclude reading the JPEG (identical for both). CPU = Radon
sums + greedy; GPU = residual upload + greedy (it needs no Radon pass).
"""

import argparse
import glob
import os
import time

import numba
import numpy as np
from PIL import Image

import stringart as sa
from stringart_gpu import GpuBoard


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nails", type=int, default=800)
    ap.add_argument("-x", "--strength", type=float, default=0.1)
    ap.add_argument("--min-dist", type=int, default=20)
    ap.add_argument("--images", default="images/*.jpg")
    ap.add_argument("--out", default="out")
    ap.add_argument("--verify", action="store_true", help="float64 replay of every GPU step")
    a = ap.parse_args()
    os.makedirs(f"{a.out}/gpu", exist_ok=True)
    paths = sorted(glob.glob(a.images))
    targets = {os.path.basename(p).rsplit(".", 1)[0]: sa.load_target(p) for p in paths}
    W = next(iter(targets.values())).shape[0]
    lines = [f"# GPU vs CPU: {len(paths)} images, {a.nails} nails, {W}x{W}, x = {a.strength}\n"]

    def log(s=""):
        print(s, flush=True)
        lines.append(s)

    t = time.perf_counter()
    gb = GpuBoard(a.nails, W)
    gpu_build = time.perf_counter() - t
    t = time.perf_counter()
    cpu = sa.Board(a.nails, W)
    cpu_build = time.perf_counter() - t
    # warm both up (JIT / pipeline caches)
    first = next(iter(targets.values()))
    gb.generate(first, a.strength, a.min_dist, max_lines=20)
    cpu.generate(first, a.strength, a.min_dist, max_lines=20)

    log(f"GPU: {gb.dev.name()}, Metal via PyObjC. CPU: {numba.get_num_threads()} numba threads.")
    log(f"One-time setup: GPU board {gpu_build:.2f} s ("
        + ", ".join(f"{k} {v:.2f} s" for k, v in gb.timings.items())
        + f"), {gb.nbytes / 2**20:.0f} MB; CPU board {cpu_build:.2f} s, {cpu.nbytes() / 2**20:.0f} MB.")
    log(f"Chords: {len(gb.hdr)} canonical, {gb.n_explicit} with explicit lists, "
        f"{gb.words.size / 1e6:.1f}M compact words for {cpu.cpix.size / 1e6:.1f}M pixel entries.\n")
    log("| image | lines CPU | lines GPU | same nails | CPU (s) | GPU (s) | speedup | GPU us/line |"
        + (" max pick gap |" if a.verify else ""))
    log("|---|---:|---:|---:|---:|---:|---:|---:|" + ("---:|" if a.verify else ""))
    tot = np.zeros(4)
    if a.verify:
        from test_gpu import check_walk
    for name, target in targets.items():
        seq_c, _, tc = cpu.generate(target, a.strength, a.min_dist)
        seq_g, r_g, tg = gb.generate(target, a.strength, a.min_dist)
        c_s = tc["radon"] + tc["greedy"]
        g_s = tg["upload"] + tg["greedy"]
        m = min(len(seq_c), len(seq_g))
        diff = np.nonzero(seq_c[:m] != seq_g[:m])[0]
        same = "all" if len(diff) == 0 and len(seq_c) == len(seq_g) else f"first {diff[0] if len(diff) else m}"
        row = (f"| {name} | {len(seq_c) - 1} | {len(seq_g) - 1} | {same} | {c_s:.2f} | {g_s:.3f} | "
               f"{c_s / g_s:.1f}x | {1e6 * tg['greedy'] / max(len(seq_g) - 1, 1):.0f} |")
        if a.verify:
            row += f" {check_walk(gb, target, a.strength, a.min_dist)[2]:.0e} |"
        log(row)
        tot += (len(seq_c) - 1, len(seq_g) - 1, c_s, g_s)
        Image.fromarray(sa.render(target, r_g)).save(f"{a.out}/gpu/{name}.png")
        np.savetxt(f"{a.out}/gpu/{name}_nails.txt", seq_g, fmt="%d")
    k = len(targets)
    log(f"| **all {k}** | {tot[0]:.0f} | {tot[1]:.0f} | | {tot[2]:.2f} | {tot[3]:.2f} | "
        f"{tot[2] / tot[3]:.1f}x | {1e6 * tot[3] / tot[1]:.0f} |" + (" |" if a.verify else ""))
    log(f"| **mean** | {tot[0] / k:.0f} | {tot[1] / k:.0f} | | {tot[2] / k:.2f} | {tot[3] / k:.3f} | | |"
        + (" |" if a.verify else ""))
    with open(f"{a.out}/benchmark_gpu.md", "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
