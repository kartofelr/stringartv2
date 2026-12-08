"""Live mode on synthetic camera sequences (no camera needed).

    python src/benchmark_live.py
    python src/benchmark_live.py --sticks 0,0.01,0.02,0.04 --frames 90

Every image becomes two 30 fps sequences, as a camera filming it would see
them:
  still  the centre square with fresh sensor noise every frame (Gaussian,
         sigma 2 grey levels, added at the board's resolution);
  pan    the same square swinging left and right (up to 2 board pixels per
         frame), with the same noise.
Every frame goes through LiveBoard, auto levels included, as in the live
window, in each mode: grey or colour threads (CMYK on white, RGBW on
black), on a white or a black board. For each mode and stickiness the
report gives:
  - GPU and wall time per frame (wall = upload + walk + render + readback);
  - the lines drawn;
  - turnover: the share of a frame's chords not drawn in the frame before;
  - flicker: the mean change of the picture between frames, in grey levels;
  - error: the RMS blur error against the frame (sigma 2 px, as in colour
    mode).

It also times a few board sizes (grey on white), and writes
out/live/<image>_<sequence>.mp4 (camera | no stickiness | default
stickiness, grey on white) and out/live/modes_<image>_pan.mp4 (camera |
the other three modes, default stickiness).
"""

import argparse
import glob
import os
import time

import cv2
import numpy as np

from stringart_live import LiveBoard, Levels, disk

FPS = 30.0
NOISE = 2.0


MODES = [("grey", "white"), ("grey", "black"), ("colour", "white"), ("colour", "black")]


def sequence(path, W, kind, frames, seed=0):
    """W x W x 3 BGR uint8 frames of a camera filming the image (see module doc)."""
    img = cv2.imread(path, cv2.IMREAD_COLOR).astype(np.float32)
    H, Wd = img.shape[:2]
    m = int(0.8 * min(H, Wd))
    rng = np.random.default_rng(seed)
    period = 3.0 * FPS
    amp = 2.0 * period / (2 * np.pi) * m / W              # peak speed 2 board px / frame
    out = []
    for f in range(frames):
        cx = Wd / 2.0 + (amp * np.sin(2 * np.pi * f / period) if kind == "pan" else 0.0)
        sq = cv2.getRectSubPix(img, (m, m), (cx, H / 2.0))
        g = cv2.resize(sq, (W, W), interpolation=cv2.INTER_AREA)
        g = g + rng.normal(0.0, NOISE, g.shape)
        out.append(np.clip(g + 0.5, 0, 255).astype(np.uint8))
    return out


def blur_err(render, target, mask, bg):
    """render: grey or BGR uint8 picture; target: what the threads build
    (grey, or RGB channels)."""
    pic = render.astype(np.float32) / 255.0
    if pic.ndim == 3:
        pic = pic[:, :, ::-1]
    want = target if bg == "black" else 1.0 - target
    a = cv2.GaussianBlur(pic, (13, 13), 2.0, borderType=cv2.BORDER_REFLECT_101)
    b = cv2.GaussianBlur(want, (13, 13), 2.0, borderType=cv2.BORDER_REFLECT_101)
    return float(np.sqrt(np.mean((a - b)[mask] ** 2)))


def play(board, frames, x, lines, stick, keep=False, mode=("grey", "white")):
    """Run a sequence of BGR frames. Returns per-frame stats (and the
    pictures, BGR, if keep)."""
    color, bg = mode[0] == "colour", mode[1]
    W = board.W
    levels = Levels(W)
    mask = disk(W)
    inner = np.pad(disk(W - 8), 4)                     # error: away from the nails
    board.forget()
    st = {k: [] for k in ("gpu", "wall", "lines", "turnover", "flicker", "error")}
    pics, prev = [], None
    for f in frames:
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        lo, hi = levels(g)
        out, seq, info = board.run(f if color else g, x, lines, None, stick, lo, hi,
                                   background=bg, color=color)
        out = out.copy()
        st["gpu"].append(info["gpu"])
        st["wall"].append(info["wall"])
        st["lines"].append(info["lines"])
        st["error"].append(blur_err(out, board.target(), inner, bg))
        if prev is not None:
            st["turnover"].append(board.turnover())
            st["flicker"].append(float(np.abs(out.astype(np.int16) - prev)[mask].mean()))
        prev = out.astype(np.int16)
        if keep:
            src = f if color else g
            cam = np.clip((src.astype(np.float32) - lo) * 255.0 / (hi - lo), 0, 255).astype(np.uint8)
            if out.ndim == 2:
                out, cam = (cv2.cvtColor(a, cv2.COLOR_GRAY2BGR) for a in (out, cam))
            pics.append((cam, out))
    return {k: np.array(v) for k, v in st.items()}, pics


def label(img, text):
    img = img.copy()
    cv2.putText(img, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (40, 40, 220), 1, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nails", type=int, default=256)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("-x", "--strength", type=float, default=0.15)
    ap.add_argument("--lines", type=int, default=4000)
    ap.add_argument("--sticks", default="0,0.01,0.02,0.04",
                    help="stickiness values for grey on white")
    ap.add_argument("--mode-sticks", default="0,0.02",
                    help="stickiness values for the other modes")
    ap.add_argument("--stick", type=float, default=0.02, help="default stickiness (videos)")
    ap.add_argument("--frames", type=int, default=90)
    ap.add_argument("--images", default="images/*.jpg")
    ap.add_argument("--videos", default="portrait_closeup,portrait_window",
                    help="images to write videos for ('all', or comma-separated names)")
    ap.add_argument("--mode-videos", default="portrait_sunglasses,portrait_closeup",
                    help="images to write the four-mode videos for")
    ap.add_argument("--sizes", default="256x512:0.15,320x512:0.15,400x512:0.12,400x640:0.12,512x640:0.1",
                    help="board sizes to time: nails x W : strength")
    ap.add_argument("--out", default="out")
    a = ap.parse_args()
    sticks = [float(s) for s in a.sticks.split(",")]
    msticks = [float(s) for s in a.mode_sticks.split(",")]
    paths = sorted(glob.glob(a.images))
    names = [os.path.basename(p).rsplit(".", 1)[0] for p in paths]
    vids = names if a.videos == "all" else a.videos.split(",")
    os.makedirs(f"{a.out}/live", exist_ok=True)
    md = [f"# Live mode: synthetic 30 fps camera sequences, {len(paths)} images x "
          f"{a.frames} frames\n",
          f"Default board: {a.nails} nails, {a.size}x{a.size}, x = {a.strength}, at most "
          f"{a.lines} lines per frame, auto levels. Noise: sigma {NOISE} grey levels per "
          "frame. pan: the crop swings left and right, up to 2 board px per frame.\n"]

    def log(s=""):
        print(s, flush=True)
        md.append(s)

    t = time.perf_counter()
    board = LiveBoard(a.nails, a.size, max_lines=a.lines)
    log(f"Board built once at start-up: {time.perf_counter() - t:.2f} s "
        f"(first run includes numba / shader compilation).\n")
    W = a.size

    log("## Modes and stickiness\n")
    log("Means over all frames of all images (turnover and flicker: over consecutive "
        "frames; flicker in grey levels, per channel in colour). Flicker of the input "
        "itself (noise, levels): see the camera rows. Error: against the frame as the "
        "board shows it (grey, or colour).\n")
    log("| mode | sequence | stick | GPU ms | wall ms | max wall ms | lines | turnover | flicker | error |")
    log("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    mvids = a.mode_videos.split(",")
    for kind in ("still", "pan"):
        seqs = {nm: sequence(p, W, kind, a.frames, seed=i) for i, (nm, p) in enumerate(zip(names, paths))}
        mask = disk(W)
        cam_flicker = np.mean([np.abs(np.diff(np.array([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
                                                        for f in s], np.int16), axis=0))[:, mask].mean()
                               for s in seqs.values()])
        log(f"| | {kind} | camera | | | | | | {cam_flicker:.2f} | |")
        keep = {}
        for mode in MODES:
            for stick in (sticks if mode == MODES[0] else msticks):
                acc = {}
                for nm, frames in seqs.items():
                    want = ((mode == MODES[0] and nm in vids and stick in (0.0, a.stick))
                            or (kind == "pan" and nm in mvids and stick == a.stick))
                    st, pics = play(board, frames, a.strength, a.lines, stick, keep=want, mode=mode)
                    if want:
                        keep[(nm, mode, stick)] = pics
                    for k, v in st.items():
                        acc.setdefault(k, []).append(v)
                m = {k: np.concatenate(v) for k, v in acc.items()}
                log(f"| {mode[0]} on {mode[1]} | {kind} | {stick:g} | {1e3 * m['gpu'].mean():.1f} | "
                    f"{1e3 * m['wall'].mean():.1f} | {1e3 * m['wall'].max():.1f} | "
                    f"{m['lines'].mean():.0f} | {m['turnover'].mean():.3f} | "
                    f"{m['flicker'].mean():.2f} | {m['error'].mean():.4f} |")
        for nm in vids:
            k0, k1 = (nm, MODES[0], 0.0), (nm, MODES[0], a.stick)
            if k0 not in keep or k1 not in keep:
                continue
            vw = cv2.VideoWriter(f"{a.out}/live/{nm}_{kind}.mp4", cv2.VideoWriter_fourcc(*"avc1"),
                                 FPS, (3 * W, W))
            for (cam, o0), (_, o1) in zip(keep[k0], keep[k1]):
                vw.write(np.concatenate([label(cam, "camera"), label(o0, "stick 0"),
                                         label(o1, f"stick {a.stick:g}")], axis=1))
            vw.release()
        for nm in mvids:
            ks = [(nm, md, a.stick) for md in MODES[1:]]
            if kind != "pan" or not all(k in keep for k in ks):
                continue
            vw = cv2.VideoWriter(f"{a.out}/live/modes_{nm}_pan.mp4", cv2.VideoWriter_fourcc(*"avc1"),
                                 FPS, (4 * W, W))
            for fr in zip(*(keep[k] for k in ks)):
                cam = fr[2][0]                                  # colour camera
                vw.write(np.concatenate([label(cam, "camera")] + [
                    label(o, f"{md[0]} on {md[1]}") for (_, o), md in zip(fr, MODES[1:])], axis=1))
            vw.release()
    log("")

    log(f"## Board sizes (stick {a.stick:g}, still sequences, first 30 frames)\n")
    log("| nails | W | x | build s | GPU ms | wall ms | max wall ms | lines | fps possible |")
    log("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for spec in a.sizes.split(","):
        nw, x = spec.split(":")
        n, Ws = (int(v) for v in nw.split("x"))
        t = time.perf_counter()
        b = board if (n, Ws) == (a.nails, a.size) else LiveBoard(n, Ws, max_lines=a.lines)
        build = time.perf_counter() - t
        acc = {}
        for i, p in enumerate(paths):
            st, _ = play(b, sequence(p, Ws, "still", 30, seed=i), float(x), a.lines, a.stick)
            # (grey on white)
            for k, v in st.items():
                acc.setdefault(k, []).append(v[1:])          # skip the warm-up frame
        m = {k: np.concatenate(v) for k, v in acc.items()}
        log(f"| {n} | {Ws} | {x} | {build:.2f} | {1e3 * m['gpu'].mean():.1f} | "
            f"{1e3 * m['wall'].mean():.1f} | {1e3 * m['wall'].max():.1f} | {m['lines'].mean():.0f} | "
            f"{1.0 / m['wall'].mean():.0f} |")
    with open(f"{a.out}/benchmark_live.md", "w") as f:
        f.write("\n".join(md) + "\n")
    print(f"wrote {a.out}/benchmark_live.md")


if __name__ == "__main__":
    main()
