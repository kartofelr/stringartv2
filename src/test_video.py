"""Checks of the offline video renderer (stringart_video.py). Run: python src/test_video.py

1. kernel_levels: source black and white land on the asked greys;
2. to_square: zoom 1 is the centre square, zoom > 1 crops in, zoom < 1 pads
   by repeating the frame's edges;
3. BoardChooser (--background auto): majority colour, with hysteresis;
4. end to end, on a white board, a black board (default grey floors) and
   auto boards (each frame's board from BoardChooser, both used):
   a clip rendered from --start for --frames (lossless H.264) decodes to
   exactly the frames a separate LiveBoard draws from the same source frames
   (up to the 1-level rounding of the grey -> YUV round trip), one for one,
   with the source's frame rate and its audio from --start on; side by side,
   the left half is the source square.
"""

import os
import re
import subprocess
import tempfile

import cv2
import numpy as np

from stringart_live import LiveBoard, to_square
from stringart_video import BoardChooser, ffmpeg_exe, floor_levels, kernel_levels, render

TOL = 2           # grey -> limited-range YUV -> grey: 1 level, plus margin


def check_levels():
    for black, white, lo_in, hi_in in [(0, 0.5, 0, 255), (0.5, 1, 0, 255), (0.2, 0.7, 30, 200),
                                       (0, 1, 0, 255)]:
        lo, hi = kernel_levels(black, white, lo_in, hi_in)
        for g, want in [(lo_in, black), (hi_in, white)]:
            assert abs((g - lo) / (hi - lo) - want) < 1e-9, (black, white, lo_in, hi_in)
    for bad in [(0.5, 0.5), (0.6, 0.4), (-0.1, 1), (0, 1.1)]:
        try:
            kernel_levels(*bad)
        except ValueError:
            continue
        raise AssertionError(f"kernel_levels{bad} should refuse")


def check_square():
    rng = np.random.default_rng(0)
    f = rng.integers(0, 256, (90, 120, 3), dtype=np.uint8)
    assert np.array_equal(to_square(f, 90, color=True), f[:, 15:105])
    assert np.array_equal(to_square(f, 45, zoom=2, color=True), f[22:67, 37:82])
    sq = to_square(f, 120, zoom=0.75, color=True)               # 4:3, the whole width
    assert np.array_equal(sq[15:105], f)
    assert (sq[:15] == f[:1]).all() and (sq[105:] == f[-1:]).all()
    sq = to_square(f, 150, zoom=0.6, color=True)                # all of it
    assert np.array_equal(sq[30:120, 15:135], f)
    assert (sq[:30, 15:135] == f[:1]).all() and (sq[30:120, :15] == f[:, :1]).all()
    g = to_square(f, 64, zoom=0.75)
    assert g.shape == (64, 64) and g.dtype == np.uint8


def check_chooser():
    ch = BoardChooser(16)
    seq = [(0.6, "white"), (0.45, "white"), (0.25, "black"), (0.5, "black"), (0.69, "black"),
           (0.71, "white"), (0.31, "white"), (0.1, "black")]
    for m, want in seq:
        assert ch(np.full((16, 16), m)) == want, (m, want)
    assert BoardChooser(16)(np.full((16, 16), 0.49)) == "black"
    assert floor_levels("white") == (0.0, 0.5) and floor_levels("black") == (0.5, 1.0)
    assert floor_levels("black", white=0.8) == (0.5, 0.8)


def make_clip(path, n_frames, fps, w=160, h=120):
    """Moving black and white shapes with a sine track."""
    cmd = [ffmpeg_exe(), "-y", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
           "-f", "lavfi", "-i", f"sine=frequency=330:duration={n_frames / fps}",
           "-c:v", "libx264", "-crf", "0", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", path]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    yy, xx = np.mgrid[:h, :w]
    for k in range(n_frames):
        cx, cy = 40 + 4 * k, 60 + 20 * np.sin(k / 3)
        f = np.where((xx - cx) ** 2 + (yy - cy) ** 2 < (15 + k // 2) ** 2, 0, 255)
        f[(xx > 110 - 2 * k) & (xx < 120 - 2 * k) & (yy > 60)] = 0
        if k % 8 >= 6:
            f = 255 - f                                          # inverted shots, hard cuts
        p.stdin.write(f.astype(np.uint8).tobytes())
    p.stdin.close()
    assert p.wait() == 0


def decode(path):
    c = cv2.VideoCapture(path)
    fps = c.get(cv2.CAP_PROP_FPS)
    fr = []
    while True:
        ok, f = c.read()
        if not ok:
            return np.array(fr), fps
        fr.append(f)


def probe(path):
    err = subprocess.run([ffmpeg_exe(), "-hide_banner", "-i", path],
                         capture_output=True, text=True).stderr
    h, m, s = re.search(r"Duration: (\d+):(\d+):([\d.]+)", err).groups()
    return 3600 * int(h) + 60 * int(m) + float(s), "Audio:" in err


def check_end_to_end(tmp, bg, n=64, W=128, x=0.15, stick=0.02, fps=24, start=0.25, count=12):
    src = os.path.join(tmp, "clip.mp4")
    if not os.path.exists(src):
        make_clip(src, 30, fps)
    frames, _ = decode(src)
    skip = int(round(start * fps))
    ref = LiveBoard(n, W, max_lines=5000)
    choose = BoardChooser(W) if bg == "auto" else None
    want, used = [], set()
    for f in frames[skip:skip + count]:
        sq = to_square(f, W)
        b = choose(sq / 255.0) if choose else bg
        lo, hi = kernel_levels(*floor_levels(b))
        out, _, _ = ref.run(sq, x, 5000, None, stick, lo, hi, 1.0, b)
        want.append(out.copy())
        used.add(b)
    want = np.array(want, np.int16)
    if bg == "auto":
        assert used == {"white", "black"}, used
    gaps = np.abs(np.diff(want, axis=0)).max(axis=(1, 2))
    assert gaps.min() > 10 * TOL, "consecutive frames too alike to check alignment"

    dst = os.path.join(tmp, f"out_{bg}.mp4")
    render(src, dst, n, W, x, stick, background=bg, start=start, frames=count, crf=0,
           preset="ultrafast", max_lines=5000, log=lambda *_: None)
    got, out_fps = decode(dst)
    assert len(got) == count, (len(got), count)
    assert abs(out_fps - fps) < 1e-3, out_fps
    err = np.abs(got[..., 0].astype(np.int16) - want).max()
    assert err <= TOL, f"{bg}: frames differ by {err}"
    dur, audio = probe(dst)
    assert audio and abs(dur - count / fps) < 0.1, (dur, audio)

    dst2 = os.path.join(tmp, f"sbs_{bg}.mp4")
    render(src, dst2, n, W, x, stick, background=bg, start=start, frames=4, side_by_side=True,
           audio=False, crf=0, preset="ultrafast", max_lines=5000, log=lambda *_: None)
    got2, _ = decode(dst2)
    assert got2.shape[1:3] == (W, 2 * W) and not probe(dst2)[1]
    src_sq = np.array([to_square(f, W) for f in frames[skip:skip + 4]], np.int16)
    assert np.abs(got2[:, :, :W, 0] - src_sq).max() <= TOL
    assert np.abs(got2[:, :, W:, 0] - want[:4]).max() <= TOL
    return err, want.reshape(count, -1).mean(axis=1)


def main():
    check_levels()
    print("kernel_levels: ok")
    check_square()
    print("to_square (crop, zoom in, pad): ok")
    check_chooser()
    print("BoardChooser, floor_levels: ok")
    with tempfile.TemporaryDirectory() as tmp:
        for bg in ("white", "black", "auto"):
            err, mean = check_end_to_end(tmp, bg)
            print(f"end to end, {bg} board: ok (frames match to {err} grey levels, "
                  f"mean grey {mean.min():.0f}-{mean.max():.0f})")
    print("all video checks passed")


if __name__ == "__main__":
    main()
