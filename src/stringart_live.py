"""Live string art from a webcam, on the Apple GPU (Metal): grey or coloured
threads, on a white or a black board.

    python src/stringart_live.py                       # default camera, black on white
    python src/stringart_live.py --background black    # white threads on black
    python src/stringart_live.py --color               # CMYK threads on white
    python src/stringart_live.py --color --background black   # RGBW threads on black
    python src/stringart_live.py --camera 1 -n 320
    python src/stringart_live.py --video clip.mp4
    python src/stringart_live.py --image photo.jpg --noise 3   # still + sensor noise

Every camera frame gets its own greedy walk: stringart.py's algorithm (grey)
or stringart_color.py's (colour: the best move of any thread each step), run
by stringart_gpu.py's kernels. The camera's scale never changes, so
everything that depends only on the board is built once at start-up: the
chords, their compact GPU encoding, the compiled kernels and every buffer. A
frame then only uploads its W x W image, and the GPU does the rest:

  lprep / lprep3      camera -> target (levels, gamma; darkness on a white
                      board, brightness on a black one), residual = target;
  score + select,     one step of the walk each (stringart_gpu.py);
  cscore + cselect
  lrender / lrender3  target - residual -> the W x W picture of the threads.

The walk is committed in chunks of `chunk` steps. Consecutive frames need
about as many lines, so 95% of the last frame's count is enqueued at once,
without waiting (a late CPU wake-up cannot starve the GPU); after that, at
most `depth` chunks are in flight and enqueuing stops once the GPU has
flagged the walk done, so a frame costs only the lines it needs.
`budget` caps the lines so that the GPU time of a frame fits the camera's
frame period.

Stability. The greedy walk is chaotic: a little camera noise sends frame
k + 1 down another path than frame k, and every line moves ("boiling").
With stick > 0, a chord drawn in the previous frame scores `stick` more
(scores are the mean residual along a chord, projected on the thread's
colour; a step needs > x / 2). The walk then keeps last frame's lines unless
the picture under them really changed.

Threads: the camera is read on its own thread, which keeps only the newest
frame; a worker thread prepares and runs each frame; the main thread only
shows the results (on macOS a window update waits ~13 ms for the display,
and the next frame's walk runs meanwhile).

Defaults (256 nails, 512 px, x = 0.15) need ~1000-2500 lines and ~10-20 ms
of GPU per frame in grey, ~20-40 ms in colour, on an M5 (benchmark_live.py).

Keys: q / Esc quit, s save, c camera side by side, i info, m mirror,
b white / black board, k colour / grey, + / - thread strength,
] / [ stickiness, l auto levels on / off.
"""

import os
import struct
import threading
import time
from collections import deque

import Metal
import numpy as np

from stringart import WSCALE
from stringart_color import (MAX_THREADS, default_palette, default_starts, palette_arrays,
                             write_moves)
from stringart_gpu import FULL, SRC, ST_DIRTY, ST_NAIL, GpuBoard, _check

LIVE_SRC = r"""
// black != 0: a black board, the threads add brightness; else a white board,
// they add darkness. T, WW: colour mode (threads, floats per plane).
struct LParams { int W; int TW; int start; int nwords; float lo; float scale; float gamma;
                 int black; int T; int WW; };

static inline uint tiled(int x, int y, int TW) {
    return uint((((y >> 3) * TW + (x >> 3)) << 6) | ((y & 7) << 3) | (x & 7));
}

// camera level(s) -> what the threads must build: brightness on a black
// board, darkness on a white one, after levels and gamma
static inline float3 build(float3 v, constant LParams& L) {
    v = clamp((v - L.lo) * L.scale, 0.0f, 1.0f);
    if (L.gamma != 1.0f) v = powr(v, L.gamma);
    return L.black ? v : 1.0f - v;
}

static inline bool in_disk(int x, int y, int W) {
    float c = 0.5f * float(W - 1), dx = float(x) - c, dy = float(y) - c;
    return dx * dx + dy * dy <= (c + 0.5f) * (c + 0.5f);
}

// Greyscale. One thread per pixel of the padded, tiled image: target and
// residual. The first threads also clear this frame's chord set and reset
// the walk.
kernel void lprep(device float*        r     [[buffer(5)]],
                  device int*          state [[buffer(7)]],
                  device int*          seq   [[buffer(8)]],
                  device uint*         cur   [[buffer(13)]],
                  device const uchar*  img   [[buffer(15)]],
                  device float*        tgt   [[buffer(16)]],
                  constant LParams&    L     [[buffer(18)]],
                  uint2 g  [[thread_position_in_grid]],
                  uint2 gs [[threads_per_grid]])
{
    int x = int(g.x), y = int(g.y);
    float t = 0.0f;
    if (x < L.W && y < L.W) t = build(float3(float(img[y * L.W + x])), L).x;
    uint i = tiled(x, y, L.TW);
    tgt[i] = t;
    r[i] = t;
    uint lin = g.y * gs.x + g.x;
    if (lin < uint(L.nwords)) cur[lin] = 0u;
    if (lin == 0) {
        state[0] = L.start;
        state[1] = 0;
        state[2] = 0;
        seq[0] = L.start;
    }
}

// The threads drawn so far, on the board (stringart.render, in float32).
kernel void lrender(device const float* r   [[buffer(5)]],
                    device const float* tgt [[buffer(16)]],
                    device uchar*       out [[buffer(17)]],
                    constant LParams&   L   [[buffer(18)]],
                    uint2 g [[thread_position_in_grid]])
{
    int x = int(g.x), y = int(g.y);
    if (x >= L.W || y >= L.W) return;
    float v = 0.0f;                    // drawn
    if (in_disk(x, y, L.W)) {
        uint i = tiled(x, y, L.TW);
        v = clamp(tgt[i] - r[i], 0.0f, 1.0f);
    }
    out[y * L.W + x] = uchar((L.black ? v : 1.0f - v) * 255.0f + 0.5f);
}

// Colour (planes as in cscore / cselect). BGR pixels -> per-channel targets
// (C, M, Y on a white board, R, G, B on a black one) -> residual planes 0-2,
// and each thread's projection.
kernel void lprep3(device float*        r   [[buffer(5)]],
                   constant CThread*    pal [[buffer(10)]],
                   device const uchar*  img [[buffer(15)]],
                   device float*        tgt [[buffer(16)]],
                   constant LParams&    L   [[buffer(18)]],
                   uint2 g [[thread_position_in_grid]])
{
    int x = int(g.x), y = int(g.y);
    float3 t = 0.0f;
    if (x < L.W && y < L.W) {
        uint p = 3u * uint(y * L.W + x);
        t = build(float3(float(img[p + 2]), float(img[p + 1]), float(img[p])), L);
    }
    uint i = tiled(x, y, L.TW), WW = uint(L.WW);
    for (int ch = 0; ch < 3; ch++) {
        tgt[uint(ch) * WW + i] = t[ch];
        r[uint(ch) * WW + i] = t[ch];
    }
    for (int u = 0; u < L.T; u++) r[uint(3 + u) * WW + i] = dot(pal[u].v.xyz, t);
}

kernel void lrender3(device const float* r   [[buffer(5)]],
                     device const float* tgt [[buffer(16)]],
                     device uchar*       out [[buffer(17)]],
                     constant LParams&   L   [[buffer(18)]],
                     uint2 g [[thread_position_in_grid]])
{
    int x = int(g.x), y = int(g.y);
    if (x >= L.W || y >= L.W) return;
    float3 v = 0.0f;
    if (in_disk(x, y, L.W)) {
        uint i = tiled(x, y, L.TW), WW = uint(L.WW);
        for (int ch = 0; ch < 3; ch++)
            v[ch] = clamp(tgt[uint(ch) * WW + i] - r[uint(ch) * WW + i], 0.0f, 1.0f);
    }
    v = (L.black ? v : 1.0f - v) * 255.0f + 0.5f;
    uint p = 3u * uint(y * L.W + x);
    out[p] = uchar(v.z);                // BGR
    out[p + 1] = uchar(v.y);
    out[p + 2] = uchar(v.x);
}
"""


def default_min_dist(n):
    """The 20-of-800 nails (9 degrees) used for the stills, scaled to n."""
    return max(1, round(20 * n / 800))


def disk(W):
    yy, xx = np.mgrid[:W, :W]
    c = (W - 1) / 2.0
    return (xx - c) ** 2 + (yy - c) ** 2 <= (c + 0.5) ** 2


class LiveBoard(GpuBoard):
    """A GpuBoard with per-frame buffers and the live kernels, greyscale and
    colour, on a white or a black board. Build once, then call run() for
    every frame."""

    def __init__(self, n=256, W=512, max_lines=20000, chunk=128, depth=3):
        super().__init__(n, W)
        TP = 8 * self.TW
        self.npairs = n * (n - 1) // 2
        self.nwords = -(-self.npairs // 32)
        if self.nwords > TP * TP:
            raise ValueError("too many nails for this size")
        t = time.perf_counter()
        lib = _check(self.dev.newLibraryWithSource_options_error_(
            "#define LIVE 1\n" + SRC + LIVE_SRC, None, None), "compile live kernels")

        def pipe(name):
            return _check(self.dev.newComputePipelineStateWithFunction_error_(
                lib.newFunctionWithName_(name), None), name)
        self.ps_lscore, self.ps_lselect = pipe("score"), pipe("select")
        self.ps_lcscore, self.ps_lcselect = pipe("cscore"), pipe("cselect")
        self.ps_prep, self.ps_render = pipe("lprep"), pipe("lrender")
        self.ps_prep3, self.ps_render3 = pipe("lprep3"), pipe("lrender3")
        self.timings["compile live kernels"] = time.perf_counter() - t

        self.max_lines, self.chunk, self.depth = max_lines, chunk, depth
        self.bits = []                                     # chord sets (per thread), alternating
        for _ in range(2):
            buf, a = self._alloc(MAX_THREADS * self.nwords, np.uint32)
            a[:] = 0
            self.bits.append((buf, a))
        self.img_buf, self.img = self._alloc(3 * W * W, np.uint8)          # 15
        self.tgt_buf, self.tgt = self._alloc(3 * self.WW, np.float32)      # 16
        self.out_buf, self.out = self._alloc(3 * W * W, np.uint8)          # 17
        self.lseq_buf, self.lseq = self._alloc(max_lines + 1, np.int32)    # 8 (grey)
        self._color_buffers(max_lines)                                     # colour planes etc.
        self.frame, self.used, self.mode = 0, 0, None
        self.expect = {}                                                   # last frame's lines, per mode
        self.grid_pix = Metal.MTLSizeMake(TP, TP, 1)
        self.tg_pix = Metal.MTLSizeMake(16, 16, 1)

    def _encode_live(self, bufs, consts, steps, kernels, prep=None, render=None):
        cb = self.queue.commandBufferWithUnretainedReferences()
        enc = cb.computeCommandEncoder()
        for i, buf in enumerate(bufs):
            if buf is not None:
                enc.setBuffer_offset_atIndex_(buf, 0, i)
        for i, data in consts.items():
            enc.setBytes_length_atIndex_(data, len(data), i)
        set_ps = enc.setComputePipelineState_
        if prep is not None:
            set_ps(prep)
            enc.dispatchThreads_threadsPerThreadgroup_(self.grid_pix, self.tg_pix)
        dispatch = enc.dispatchThreadgroups_threadsPerThreadgroup_
        (ps1, g1, t1), (ps2, g2, t2) = kernels
        for _ in range(steps):
            set_ps(ps1)
            dispatch(g1, t1)
            set_ps(ps2)
            dispatch(g2, t2)
        if render is not None:
            set_ps(render)
            enc.dispatchThreads_threadsPerThreadgroup_(self.grid_pix, self.tg_pix)
        enc.endEncoding()
        cb.commit()
        return cb

    def _walk(self, bufs, consts, kernels, prep, render, lines, done, expect):
        """Enqueue the walk in chunks (see the module doc). Returns (steps
        enqueued, GPU seconds)."""
        inflight = deque()
        enq, gpu, first = 0, 0.0, True
        ahead = min(lines, int(0.95 * expect))
        while True:
            while enq < lines and (len(inflight) < self.depth or enq < ahead):
                k = min(self.chunk, lines - enq)
                inflight.append(self._encode_live(bufs, consts, k, kernels,
                                                  prep=prep if first else None))
                first = False
                enq += k
            if not inflight:
                break
            cb = inflight.popleft()
            cb.waitUntilCompleted()
            gpu += self._gpu_time(cb)
            if done():
                break
        for cb in inflight:
            cb.waitUntilCompleted()
            gpu += self._gpu_time(cb)
        cb = self._encode_live(bufs, consts, 0, kernels, prep=prep if first else None,
                               render=render)
        cb.waitUntilCompleted()
        return enq, gpu + self._gpu_time(cb)

    def run(self, img, x=0.15, lines=4000, min_dist=None, stick=0.0, lo=0.0, hi=255.0,
            gamma=1.0, background="white", color=False, palette=None, start=0):
        """One frame.

        Greyscale: img W x W grey uint8; one thread of strength x, black on a
        white board, white on a black one, starting at nail `start`.
        Colour (color=True): img W x W x 3 BGR uint8; `palette` (default CMYK
        on white, RGBW on black, all of strength x), starting spread out.

        Returns (picture: W x W grey or W x W x 3 BGR uint8; moves: the nail
        sequence, or (K, 2) thread, nail; info: lines, steps enqueued, GPU and
        wall seconds, start nails). The arrays are views into GPU memory,
        valid until the next call."""
        if lines > self.max_lines:
            raise ValueError(f"lines > max_lines ({self.max_lines})")
        if background not in ("white", "black"):
            raise ValueError("background must be white or black")
        t0 = time.perf_counter()
        n, W, WW = self.n, self.W, self.WW
        md = default_min_dist(n) if min_dist is None else min_dist
        if color:
            palette = palette or default_palette(background, x)
            V, X = palette_arrays(palette, background)
            T = len(palette)
            mode = (True, background, tuple(map(tuple, V)))
        else:
            T = 1
            mode = (False, background)
        if mode != self.mode:                  # last frame's chords mean nothing here
            self.forget()
            self.mode = mode
        prev_buf = self.bits[(self.frame + 1) % 2][0]
        cur_buf, cur = self.bits[self.frame % 2]
        cur[:T * self.nwords] = 0
        lp = struct.pack("4i3f3i", W, self.TW, start, self.nwords, lo,
                         1.0 / max(hi - lo, 1e-6), gamma, int(background == "black"), T, WW)
        info = {}
        if color:
            self.img[:3 * W * W] = np.asarray(img, np.uint8).ravel()
            starts = default_starts(n, T)
            self.cstate[:] = 0
            self.cstate[ST_NAIL:ST_NAIL + T] = starts
            self.cstate[ST_DIRTY:ST_DIRTY + T] = FULL
            self.stale[:] = 0
            c = self.cbufs
            bufs = c[:9] + [None, None, c[11], prev_buf, cur_buf, None,
                            self.img_buf, self.tgt_buf, self.out_buf, None, c[19]]
            consts = {9: struct.pack("7i", n, W, md, lines, self.TW, T, WW),
                      10: self._palette_bytes(V, X), 14: struct.pack("f", stick), 18: lp}
            kernels = [(self.ps_lcscore, self.grid_score, self.tg_cscore),
                       (self.ps_lcselect, self.grid_one, self.tg_cselect)]
            enq, gpu = self._walk(bufs, consts, kernels, self.ps_prep3, self.ps_render3, lines,
                                  lambda: self.cstate[1], self.expect.get(mode, 0))
            k = int(self.cstate[0])
            out = self.out[:3 * W * W].reshape(W, W, 3)
            moves = self.cseq[:2 * k].reshape(k, 2)
            info["starts"] = starts
        else:
            self.img[:W * W] = np.asarray(img, np.uint8).ravel()
            bufs = self.bufs[:5] + [self.r_buf, self.sc_buf, self.st_buf, self.lseq_buf,
                                    None, None, None, prev_buf, cur_buf, None,
                                    self.img_buf, self.tgt_buf, self.out_buf]
            consts = {9: struct.pack("4i2fi", n, W, md, lines, 0.5 * x, x * WSCALE, self.TW),
                      14: struct.pack("f", stick), 18: lp}
            kernels = [(self.ps_lscore, self.grid_score, self.tg_score),
                       (self.ps_lselect, self.grid_one, self.tg_select)]
            enq, gpu = self._walk(bufs, consts, kernels, self.ps_prep, self.ps_render, lines,
                                  lambda: self.state[2], self.expect.get(mode, 0))
            k = int(self.state[1])
            out = self.out[:W * W].reshape(W, W)
            moves = self.lseq[:k + 1]
            info["starts"] = np.array([start])
        self.frame += 1
        self.used = T * self.nwords
        self.expect[mode] = k
        info.update(lines=k, steps=enq, gpu=gpu, wall=time.perf_counter() - t0)
        return out, moves, info

    @staticmethod
    def _gpu_time(cb):
        if cb.error() is not None:
            raise RuntimeError(f"GPU error: {cb.error()}")
        return cb.GPUEndTime() - cb.GPUStartTime()

    def target(self):
        """Last frame's target (what the threads build): W x W, or W x W x 3
        in colour, float32."""
        if self.mode and self.mode[0]:
            return np.stack([self._untile(self.tgt[ch * self.WW:(ch + 1) * self.WW])
                             for ch in range(3)], axis=2)
        return self._untile(self.tgt[:self.WW])

    def residual(self):
        if self.mode and self.mode[0]:
            return np.stack([self._untile(self.r3[ch * self.WW:(ch + 1) * self.WW])
                             for ch in range(3)], axis=2)
        return self._untile(self.r)

    def chord_set(self, which=0):
        """Chords drawn in the last frame (which=0) or the one before (1):
        boolean over pair ids, (threads, pairs) in colour."""
        a = self.bits[(self.frame - 1 - which) % 2][1][:self.used].reshape(-1, self.nwords)
        s = np.unpackbits(a.view(np.uint8), axis=1, bitorder="little")[:, :self.npairs]
        s = s.astype(bool)
        return s if self.mode and self.mode[0] else s[0]

    def turnover(self):
        """Fraction of the last frame's (thread, chord)s that were not in the
        frame before: 0 = the same lines, 1 = all new."""
        a = self.bits[(self.frame - 1) % 2][1][:self.used]
        b = self.bits[self.frame % 2][1][:self.used]
        na = int(np.unpackbits(a.view(np.uint8)).sum())
        both = int(np.unpackbits((a & b).view(np.uint8)).sum())
        return 1.0 - both / na if na else 0.0

    def forget(self):
        """Drop the previous frame's chords (no stickiness on the next frame)."""
        for _, a in self.bits:
            a[:] = 0


class Levels:
    """Auto contrast: black and white points at the lo / hi percentiles of
    the disk, smoothed over frames so that exposure changes do not pump."""

    def __init__(self, W, lo=1.0, hi=99.0, alpha=0.2, min_range=32):
        self.mask = disk(W)
        self.p = (lo / 100.0, hi / 100.0)
        self.alpha, self.min_range = alpha, min_range
        self.v = None

    def __call__(self, grey):
        h = np.bincount(grey[self.mask], minlength=256).cumsum()
        lo, hi = np.searchsorted(h, h[-1] * np.array(self.p))
        mid = 0.5 * (lo + hi)
        half = max(0.5 * (hi - lo), 0.5 * self.min_range)     # flat frames: no noise blow-up
        v = np.array([mid - half, mid + half], float)
        self.v = v if self.v is None else self.v + self.alpha * (v - self.v)
        return float(self.v[0]), float(self.v[1])


def to_square(frame, W, mirror=False, zoom=1.0, color=False):
    """Centre square of a BGR frame, zoomed, as W x W uint8: grey, or BGR if
    color. zoom < 1 takes a square larger than the frame, padded by repeating
    its edges (on a 4:3 frame, 0.75 fits the whole width, 0.6 all of it)."""
    import cv2
    H, Wd = frame.shape[:2]
    m = max(8, int(round(min(H, Wd) / zoom)))
    if m > H or m > Wd:
        py, px = max(0, -(-(m - H) // 2)), max(0, -(-(m - Wd) // 2))
        frame = cv2.copyMakeBorder(frame, py, py, px, px, cv2.BORDER_REPLICATE)
        H, Wd = frame.shape[:2]
    y0, x0 = (H - m) // 2, (Wd - m) // 2
    sq = frame[y0:y0 + m, x0:x0 + m]
    if sq.ndim == 3 and not color:
        sq = cv2.cvtColor(sq, cv2.COLOR_BGR2GRAY)
    elif sq.ndim == 2 and color:
        sq = cv2.cvtColor(sq, cv2.COLOR_GRAY2BGR)
    g = cv2.resize(sq, (W, W), interpolation=cv2.INTER_AREA if m > W else cv2.INTER_LINEAR)
    return np.ascontiguousarray(g[:, ::-1] if mirror else g)


def to_grey(frame, W, mirror=False, zoom=1.0):
    return to_square(frame, W, mirror, zoom)


# ---------------------------------------------------------------------------
# Frame sources: read(last) blocks until a frame newer than `last` exists and
# returns (frame number, BGR frame), or (last, None) at the end.
# ---------------------------------------------------------------------------

class Camera:
    """Reads the camera on its own thread and keeps only the newest frame,
    so a slow frame never makes the picture lag behind."""

    def __init__(self, index=0, width=1280, height=720):
        import cv2
        self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            raise RuntimeError(
                f"cannot open camera {index}. On macOS, allow camera access for the app "
                "running Python (Terminal, iTerm, VS Code...) in System Settings > "
                "Privacy & Security > Camera, then restart that app.")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.cond = threading.Condition()
        self.frame, self.count, self.running = None, 0, True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        while self.running:
            ok, fr = self.cap.read()
            with self.cond:
                if not ok:
                    self.running = False
                else:
                    self.frame, self.count = fr, self.count + 1
                self.cond.notify_all()

    def read(self, last):
        with self.cond:
            self.cond.wait_for(lambda: self.count > last or not self.running, timeout=5.0)
            if self.count > last:
                return self.count, self.frame
            return last, None

    def close(self):
        self.running = False
        self.thread.join(timeout=1.0)
        self.cap.release()


class Video:
    """A video file played at its own frame rate, looping."""

    def __init__(self, path, loop=True):
        import cv2
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open video {path}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.loop, self.count, self.t0 = loop, 0, None

    def read(self, last):
        import cv2
        now = time.perf_counter()
        if self.t0 is None:
            self.t0 = now
        due = max(self.count + 1, int((now - self.t0) * self.fps))   # skip late frames
        while True:
            ok, fr = self.cap.read()
            if not ok:
                if not self.loop or self.count == 0:
                    return last, None
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            self.count += 1
            if self.count >= due:
                break
        time.sleep(max(0.0, self.t0 + self.count / self.fps - time.perf_counter()))
        return self.count, fr

    def close(self):
        self.cap.release()


class Still:
    """One image served at `fps` (with --noise: a camera filming a still)."""

    def __init__(self, path, fps=30.0):
        import cv2
        self.img = cv2.imread(path, cv2.IMREAD_COLOR)
        if self.img is None:
            raise RuntimeError(f"cannot read {path}")
        self.fps = fps
        self.count, self.t0 = 0, None

    def read(self, last):
        if self.t0 is None:
            self.t0 = time.perf_counter()
        time.sleep(max(0.0, self.t0 + self.count / self.fps - time.perf_counter()))
        self.count += 1
        return self.count, self.img

    def close(self):
        pass


# ---------------------------------------------------------------------------
# The window. A worker thread captures, prepares and runs every frame; the
# main thread only shows the results (macOS wants the GUI there, and a
# window update takes ~13 ms waiting for the display: the GPU walk of the
# next frame runs meanwhile).
# ---------------------------------------------------------------------------

class Worker(threading.Thread):
    """Runs the newest source frame through the board, over and over. The
    settings in `cfg` may be changed at any time (read once per frame)."""

    def __init__(self, src, board, cfg, budget):
        super().__init__(daemon=True)
        self.src, self.board, self.cfg, self.budget = src, board, cfg, budget
        self.cond = threading.Condition()
        self.result, self.count, self.running, self.error = None, 0, True, None
        self.stats = []                     # (time done, lines, GPU s, turnover)

    def run(self):
        try:
            self._loop()
        except Exception as e:              # shown by the main thread
            self.error = e
        finally:
            with self.cond:
                self.running = False
                self.cond.notify_all()

    def _loop(self):
        import cv2
        b, W = self.board, self.board.W
        levels, rng = Levels(W), np.random.default_rng(0)
        step_t, last = {}, 0                                   # GPU s per step (EMA), per mode
        while self.running:
            last, frame = self.src.read(last)
            if frame is None:
                break
            c = dict(self.cfg)
            img = to_square(frame, W, c["mirror"], c["zoom"], c["color"])
            if c["noise"] > 0:                                 # sensor noise, board resolution
                img = np.clip(img + rng.normal(0.0, c["noise"], img.shape).astype(np.float32),
                              0, 255).astype(np.uint8)
            grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if c["color"] else img
            lo, hi = levels(grey) if c["levels"] else (0.0, 255.0)
            st = step_t.get(c["color"])
            cap = c["lines"] if st is None else int(min(c["lines"], self.budget / st))
            out, moves, info = b.run(img, c["x"], cap, c["min_dist"], c["stick"], lo, hi,
                                     c["gamma"], c["background"], c["color"])
            if info["steps"] > 50:
                s = info["gpu"] / info["steps"]
                step_t[c["color"]] = s if st is None else 0.9 * st + 0.1 * s
            info.update(cap=cap, lo=lo, hi=hi, turnover=b.turnover(), x=c["x"],
                        stick=c["stick"], color=c["color"], background=c["background"])
            res = (img, out.copy(), moves.copy(), info)
            with self.cond:
                self.result, self.count = res, self.count + 1
                self.stats.append((time.perf_counter(), info["lines"], info["gpu"], info["turnover"]))
                self.cond.notify_all()

    def wait(self, seen, timeout=1.0):
        """The newest result if newer than `seen`: (count, result) or None."""
        with self.cond:
            self.cond.wait_for(lambda: self.count > seen or not self.running, timeout)
            return (self.count, self.result) if self.count > seen else None


def compose(cam, out, info, show_cam, show_info, display, fps):
    import cv2
    W = out.shape[0]
    bgr = (lambda a: a) if out.ndim == 3 else (lambda a: cv2.cvtColor(a, cv2.COLOR_GRAY2BGR))
    img = bgr(out)
    if show_cam:
        lo, hi = info["lo"], info["hi"]
        c = np.clip((cam.astype(np.float32) - lo) * (255.0 / max(hi - lo, 1e-6)), 0, 255)
        img = np.concatenate([bgr(c.astype(np.uint8)), img], axis=1)
    if display != W:
        img = cv2.resize(img, (img.shape[1] * display // W, display),
                         interpolation=cv2.INTER_AREA if display < W else cv2.INTER_LINEAR)
    if show_info:
        capped = " (capped)" if info["lines"] >= info["cap"] else ""
        mode = ("colour" if info["color"] else "grey") + " on " + info["background"]
        lines = [f"{fps:4.1f} fps  {mode}  {info['lines']} lines{capped}",
                 f"gpu {info['gpu'] * 1e3:4.1f} ms  x {info['x']:.3f}  stick {info['stick']:.3f}  "
                 f"turnover {info['turnover']:.2f}"]
        for i, txt in enumerate(lines):
            cv2.putText(img, txt, (8, img.shape[0] - 28 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, (40, 40, 220), 1, cv2.LINE_AA)
    return img


def save(stem, cam, out, moves, info, board, x):
    import cv2
    cv2.imwrite(stem + ".png", out)
    cv2.imwrite(stem + "_camera.png", cam)
    if info["color"]:
        pal = default_palette(info["background"], x)
        write_moves(stem + "_moves.txt", moves, info["starts"], pal, board.n, info["background"])
    else:
        np.savetxt(stem + "_nails.txt", moves, fmt="%d",
                   header=f"{board.n} nails, {info['background']} board, x={x}")
    print(f"saved {stem}.png ({info['lines']} lines)")


def live(src, board, a):
    import cv2
    win = "string art"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    budget = (a.budget if a.budget else 0.8 * 1000.0 / src.fps) / 1000.0   # GPU s per frame
    cfg = {"x": a.strength, "stick": a.stick, "mirror": a.mirror, "levels": a.levels,
           "zoom": a.zoom, "noise": a.noise, "lines": a.lines, "min_dist": a.min_dist,
           "gamma": a.gamma, "background": a.background, "color": a.color}
    show_cam, show_info, seen, fps = False, True, 0, 0.0
    os.makedirs(a.save_dir, exist_ok=True)
    print(f"{board.n} nails, {board.W} px, source {src.fps:.0f} fps, budget "
          f"{budget * 1e3:.0f} ms of GPU per frame. Keys: q quit, s save, c camera, i info, "
          "m mirror, b board white/black, k colour/grey, +/- strength, ]/[ stickiness, l levels")
    worker = Worker(src, board, cfg, budget)
    worker.start()
    try:
        while True:
            got = worker.wait(seen)
            if got is None:
                if not worker.running:
                    break
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
                continue
            seen, (cam, out, moves, info) = got
            st = worker.stats[-16:]
            if len(st) > 1:
                fps = (len(st) - 1) / max(st[-1][0] - st[0][0], 1e-6)
            cv2.imshow(win, compose(cam, out, info, show_cam, show_info, a.display, fps))
            key = cv2.waitKey(1) & 0xFF
            if (key in (ord("q"), 27) or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1
                    or (a.frames and seen >= a.frames)):
                break
            elif key == ord("s"):
                save(os.path.join(a.save_dir, time.strftime("live-%Y%m%d-%H%M%S")),
                     cam, out, moves, info, board, info["x"])
            elif key == ord("c"):
                show_cam = not show_cam
            elif key == ord("i"):
                show_info = not show_info
            elif key == ord("m"):
                cfg["mirror"] = not cfg["mirror"]
            elif key == ord("l"):
                cfg["levels"] = not cfg["levels"]
            elif key == ord("b"):
                cfg["background"] = "black" if cfg["background"] == "white" else "white"
            elif key == ord("k"):
                cfg["color"] = not cfg["color"]
            elif key in (ord("+"), ord("=")):
                cfg["x"] = min(1.0, cfg["x"] * 1.1)
            elif key in (ord("-"), ord("_")):
                cfg["x"] = max(0.01, cfg["x"] / 1.1)
            elif key == ord("]"):
                cfg["stick"] = round(cfg["stick"] + 0.005, 3)
            elif key == ord("["):
                cfg["stick"] = max(0.0, round(cfg["stick"] - 0.005, 3))
    finally:
        worker.running = False
        worker.join(timeout=2.0)
        cv2.destroyAllWindows()
        cv2.waitKey(1)
    if worker.error is not None:
        raise worker.error
    st = worker.stats[1:]                                   # frame 1 has the warm-up
    if len(st) > 1:
        t, ln, gp, to = np.array(st).T
        print(f"{len(st)} frames at {(len(st) - 1) / (t[-1] - t[0]):.1f} fps, {ln.mean():.0f} lines, "
              f"GPU {1e3 * gp.mean():.1f} ms per frame (max {1e3 * gp.max():.1f}), "
              f"turnover {to.mean():.3f}")


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--camera", type=int, default=0, help="camera index (default 0)")
    src.add_argument("--video", help="play a video file instead of the camera")
    src.add_argument("--image", help="a still image instead of the camera")
    ap.add_argument("--noise", type=float, default=0.0,
                    help="add Gaussian noise of this many grey levels to every frame (try with --image)")
    ap.add_argument("--background", choices=["white", "black"], default="white",
                    help="board colour: black threads on white, or white threads on black")
    ap.add_argument("--color", action="store_true",
                    help="coloured threads: CMYK on a white board, RGBW on a black one")
    ap.add_argument("-n", "--nails", type=int, default=256)
    ap.add_argument("--size", type=int, default=512, help="board resolution W")
    ap.add_argument("-x", "--strength", type=float, default=0.15)
    ap.add_argument("--stick", type=float, default=0.02,
                    help="score bonus of last frame's chords (0: none)")
    ap.add_argument("--lines", type=int, default=4000, help="most lines per frame")
    ap.add_argument("--budget", type=float, default=None,
                    help="GPU ms per frame (default: 80%% of the camera's frame period)")
    ap.add_argument("--min-dist", type=int, default=None)
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--no-levels", dest="levels", action="store_false",
                    help="no auto contrast")
    ap.add_argument("--no-mirror", dest="mirror", action="store_false")
    ap.add_argument("--zoom", type=float, default=1.0, help="crop the centre (2: half the frame)")
    ap.add_argument("--display", type=int, default=None, help="window height in pixels")
    ap.add_argument("--save-dir", default="out/live")
    ap.add_argument("--frames", type=int, default=0, help="quit after this many frames")
    a = ap.parse_args()
    a.display = a.display or a.size
    if a.image:
        source = Still(a.image)
        a.mirror = False
    elif a.video:
        source = Video(a.video)
        a.mirror = False
    else:
        source = Camera(a.camera)
    t = time.perf_counter()
    board = LiveBoard(a.nails, a.size, max_lines=max(a.lines, 1))
    print(f"board ready in {time.perf_counter() - t:.2f}s")
    try:
        live(source, board, a)
    finally:
        source.close()


if __name__ == "__main__":
    main()
