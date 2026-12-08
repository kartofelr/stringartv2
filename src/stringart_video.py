"""Render a video file as string art, every frame, offline, with its audio.

    python src/stringart_video.py clip.mp4                   # -> out/video/clip_stringart.mp4
    python src/stringart_video.py clip.mp4 --start 60 --duration 10 --side-by-side   # preview
    python src/stringart_video.py clip.mp4 -n 512 --size 1024    # finer, ~2.5x slower
    python src/stringart_video.py clip.mp4 --zoom 0.75       # whole width of a 4:3 frame
    python src/stringart_video.py clip.mp4 --background auto # board follows the scene
    python src/stringart_video.py clip.mp4 --white 1         # pure black and white target

Each frame gets stringart_live.py's GPU walk (LiveBoard) with the stickiness
bonus, so that lines stay put from one frame to the next. Nothing is capped:
a frame takes the lines it needs and the time they take. The output is H.264
(yuv420p, plays anywhere) with the source's audio re-encoded as AAC; ffmpeg
comes from imageio-ffmpeg (or the PATH).

Grey floor. A string runs from nail to nail: it cannot stop at an edge. With
a pure black and white target, every string a black shape needs also crosses
white areas, which it should not darken at all, so the walk draws streaky
fans along the shapes and over the white. With white mapped to grey (--white
0.5, the default on a white board) crossing the background is wanted, so
strings can go anywhere and a shape comes out as a change of density, with
crisp edges. On a black board it is the black that must be lifted: --black
0.5 is the default there. Ordinary footage rarely needs this: use --white 1
--black 0 (and --levels) for it.

Board colour. Each board has a hard case: a frame that is mostly the colour
it must build with dense string (mostly black on a white board). The strings
filling that area keep crossing the few light shapes in it, which come out
patchy. --background auto gives every frame the board of its majority
colour (mean grey of the disk), so the dense string always goes into the
smaller area; it switches only when the frame is more than 70% one colour,
so balanced frames keep the board they have (Bad Apple: 26 switches in 3:39,
about one per scene change).
"""

import argparse
import os
import shutil
import subprocess
import sys
import time
from fractions import Fraction

import cv2
import numpy as np

from stringart_live import LiveBoard, Levels, disk, to_square


def ffmpeg_exe():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        exe = shutil.which("ffmpeg")
        if exe is None:
            raise SystemExit("needs ffmpeg: pip install imageio-ffmpeg (or put ffmpeg on the PATH)")
        return exe


def kernel_levels(black, white, lo_in=0.0, hi_in=255.0):
    """(lo, hi) for LiveBoard.run, which maps grey g to (g - lo) / (hi - lo)
    (then clamps to [0, 1]): input grey lo_in shows as `black` and hi_in as
    `white`, both fractions of white."""
    if not 0.0 <= black < white <= 1.0:
        raise ValueError("need 0 <= black < white <= 1")
    s = (white - black) / max(hi_in - lo_in, 1e-6)      # output per input grey level
    lo = lo_in - black / s
    return lo, lo + 1.0 / s


def floor_levels(background, black=None, white=None):
    """(black, white) greys for a board: the given ones, else the defaults
    that keep the target off the board's own colour."""
    b = black if black is not None else (0.0 if background == "white" else 0.5)
    w = white if white is not None else (0.5 if background == "white" else 1.0)
    return b, w


class BoardChooser:
    """--background auto: the board takes the colour most of the picture has
    (mean of the disk, 0 = black, 1 = white), changing only below `lo` or
    above `hi`, so that balanced frames do not make it flicker."""

    def __init__(self, W, lo=0.3, hi=0.7):
        self.mask, self.lo, self.hi, self.cur = disk(W), lo, hi, None

    def __call__(self, v):
        m = float(v[self.mask].mean())
        if self.cur is None:
            self.cur = "white" if m >= 0.5 else "black"
        elif m < self.lo:
            self.cur = "black"
        elif m > self.hi:
            self.cur = "white"
        return self.cur


class Encoder:
    """Raw frames in, H.264 out through an ffmpeg pipe, audio from `audio`
    (a media file, from `t0` seconds on) if it has an audio track."""

    def __init__(self, path, w, h, fps, channels=1, audio=None, t0=0.0, crf=20, preset="slow"):
        exe = ffmpeg_exe()
        rate = Fraction(fps).limit_denominator(1001)
        cmd = [exe, "-y", "-loglevel", "error",
               "-f", "rawvideo", "-pix_fmt", "gray" if channels == 1 else "bgr24",
               "-s", f"{w}x{h}", "-r", f"{rate.numerator}/{rate.denominator}", "-i", "-"]
        if audio:
            cmd += ["-ss", f"{t0:.6f}", "-i", audio, "-map", "0:v", "-map", "1:a:0?",
                    "-c:a", "aac", "-b:a", "192k", "-shortest"]
        cmd += ["-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", path]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    def write(self, frame):
        try:
            self.proc.stdin.write(np.ascontiguousarray(frame).tobytes())
        except BrokenPipeError:
            raise RuntimeError("ffmpeg: " + self.proc.stderr.read().decode()) from None

    def close(self):
        self.proc.stdin.close()
        err = self.proc.stderr.read().decode()
        if self.proc.wait() != 0:
            raise RuntimeError("ffmpeg: " + err)


def render(src, dst, n=384, W=768, x=0.12, stick=0.02, min_dist=None, white=None, black=None,
           background="white", color=False, levels=False, zoom=1.0, start=0.0, duration=None,
           frames=None, side_by_side=False, audio=True, crf=20, preset="slow",
           max_lines=40000, log=print):
    """Render video `src` to `dst`. background: white, black or auto (per
    frame, BoardChooser). Returns per-frame stats: lines, GPU seconds,
    turnover (fraction of last frame's lines that are new), black board."""
    boards = ("white", "black") if background == "auto" else (background,)
    for bg in boards:                                    # validate before the long part
        kernel_levels(*floor_levels(bg, black, white))
    if W % 2:
        raise ValueError("size must be even (yuv420p)")
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {src}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    skip = int(round(start * fps))
    for _ in range(skip):                                # exact, unlike seeking
        if not cap.grab():
            raise SystemExit(f"{src} is shorter than --start {start}")
    bounds = [b for b in (total - skip if total > 0 else None,      # count unknown: until EOF
                          None if duration is None else int(round(duration * fps)),
                          frames) if b is not None]
    left = max(min(bounds), 0) if bounds else None

    t = time.perf_counter()
    board = LiveBoard(n, W, max_lines=max_lines)
    log(f"{src}: {fps:.3f} fps, {left if left is not None else 'all'} frames from {skip} "
        f"(of {total}); "
        f"board {n} nails, {W} px ready in {time.perf_counter() - t:.2f}s; "
        f"x {x}, stick {stick}; " + "; ".join(
            "{} board: black -> {:g}, white -> {:g}".format(bg, *floor_levels(bg, black, white))
            for bg in boards))
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    ch = 3 if color else 1
    enc = Encoder(dst, 2 * W if side_by_side else W, W, fps, ch,
                  src if audio else None, skip / fps, crf, preset)
    lev = Levels(W) if levels else None
    choose = BoardChooser(W) if background == "auto" else None
    stats = []
    t0 = last = time.perf_counter()
    try:
        while left is None or len(stats) < left:
            ok, frame = cap.read()
            if not ok:
                break
            img = to_square(frame, W, zoom=zoom, color=color)
            grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if color else img
            lo_in, hi_in = lev(grey) if lev else (0.0, 255.0)
            bg = background
            if choose:
                bg = choose(np.clip((grey - lo_in) / max(hi_in - lo_in, 1e-6), 0.0, 1.0))
            lo, hi = kernel_levels(*floor_levels(bg, black, white), lo_in, hi_in)
            out, _, info = board.run(img, x, max_lines, min_dist, stick, lo, hi, 1.0, bg, color)
            stats.append((info["lines"], info["gpu"], board.turnover(), bg == "black"))
            enc.write(np.hstack([img, out]) if side_by_side else out)
            now = time.perf_counter()
            if now - last > 5 or len(stats) == left:
                last = now
                k = len(stats)
                s = np.array(stats[-150:])
                eta = f"{(now - t0) / k * (left - k) / 60:5.1f} min" if left else "?"
                log(f"  frame {k}/{left or '?'}  {k / (now - t0):5.1f} fps  ETA {eta}  "
                    f"lines {s[:, 0].mean():6.0f}  GPU {1e3 * s[:, 1].mean():5.1f} ms  "
                    f"turnover {s[:, 2].mean():.3f}")
    finally:
        cap.release()
        enc.close()
    s = np.array(stats)
    if len(s):
        log(f"wrote {dst}: {len(s)} frames in {(time.perf_counter() - t0) / 60:.1f} min, "
            f"lines {s[:, 0].mean():.0f} (max {s[:, 0].max():.0f}), "
            f"GPU {1e3 * s[:, 1].mean():.1f} ms per frame, turnover {s[1:, 2].mean():.3f}"
            + (f", black board {s[:, 3].mean():.0%} of frames, {int(np.abs(np.diff(s[:, 3])).sum())}"
               " board switches" if background == "auto" else ""))
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("-o", "--out", help="default: out/video/<name>_stringart.mp4")
    ap.add_argument("-n", "--nails", type=int, default=384, help="multiple of 8")
    ap.add_argument("--size", type=int, default=768, help="board and video size, px")
    ap.add_argument("-x", type=float, default=0.12, help="thread strength (darkness per line)")
    ap.add_argument("--stick", type=float, default=0.02,
                    help="score bonus of last frame's lines: higher = steadier, 0 = off")
    ap.add_argument("--min-dist", type=int, default=None, help="nails; default 9 degrees")
    ap.add_argument("--white", type=float, default=None,
                    help="grey the source's white becomes, 0-1 (default 0.5 on a white board)")
    ap.add_argument("--black", type=float, default=None,
                    help="grey the source's black becomes, 0-1 (default 0.5 on a black board)")
    ap.add_argument("--background", choices=["white", "black", "auto"], default="white",
                    help="auto: each frame on the board of its majority colour")
    ap.add_argument("--color", action="store_true", help="CMYK threads (RGBW on black)")
    ap.add_argument("--levels", action="store_true",
                    help="auto contrast per frame first (for camera footage)")
    ap.add_argument("--zoom", type=float, default=1.0,
                    help="1 = centre square; < 1 shows more, padding with the edges")
    ap.add_argument("--start", type=float, default=0.0, help="seconds")
    ap.add_argument("--duration", type=float, default=None, help="seconds")
    ap.add_argument("--frames", type=int, default=None)
    ap.add_argument("--side-by-side", action="store_true", help="source | string art")
    ap.add_argument("--no-audio", action="store_true")
    ap.add_argument("--crf", type=int, default=20,
                    help="H.264 quality: lower = better and bigger (20: ~17 Mb/s at 768 px)")
    ap.add_argument("--preset", default="slow", help="x264 preset")
    a = ap.parse_args()
    stem = os.path.splitext(os.path.basename(a.video))[0]
    dst = a.out or os.path.join("out", "video", f"{stem}_stringart.mp4")
    render(a.video, dst, a.nails, a.size, a.x, a.stick, a.min_dist, a.white, a.black,
           a.background, a.color, a.levels, a.zoom, a.start, a.duration, a.frames,
           a.side_by_side, not a.no_audio, a.crf, a.preset)


if __name__ == "__main__":
    sys.exit(main())
