"""Colour string art: several coloured threads on a white or black board (numba, CPU).

Colour model, white board. The image is stored as CMY darkness, t = 1 - RGB
per channel (C = 1 - R, M = 1 - G, Y = 1 - B, RGB in [0, 1]), and so is the
residual r. A thread of colour rgb darkens channel ch by v[ch] = 1 - rgb[ch]
per unit of coverage: ideal cyan, magenta and yellow threads each darken their
own channel (v = (1,0,0), (0,1,0), (0,0,1)), black darkens all three
(v = (1,1,1)). Real threads are just other rgb values; any number of threads
(up to 8) works.

Black board: the same with brightness instead of darkness. The image is stored
as t = RGB, a thread brightens channel ch by v[ch] = rgb[ch]: ideal red, green
and blue threads one channel each, white all three. Mostly light images (the
sunglasses portrait) need a black board: on a white board every dark line
drawn to build their few dark features also crosses the large light areas and
streaks them, whereas on a black board the threads build the light areas and
the dark features are the board itself. choose_background() runs both and
keeps the better one.

Drawing thread p, strength x_p, along chord L subtracts x_p * v_p * w(px, L)
from the residual. Every thread has its own current nail. At each step, for
every thread, every chord from its nail is scored by the drop in squared error
per unit length it would give (unit weights, as in the greyscale version):

    G_p(L) = x_p * (2 * m_p(L) - x_p * |v_p|^2),  m_p(L) = sum_ch v_p[ch] S_ch(L) / len(L)

and the single best (thread, chord) over all threads is drawn: only that
thread moves. The walk stops when no thread has a chord with G > 0. With one
channel and one thread this is exactly the greyscale rule (mean residual > x/2).
Ties go to the lowest thread, then the lowest nail.

Because black darkens all three channels and the coloured threads one each,
the threads compete for the same pixels: black wins where the three channels
are dark together, the coloured threads where the colour is saturated, so the
black / colour split comes out of the optimisation (no fixed CMYK separation).
The residual only ever decreases, so scores never increase: a thread that has
no useful chord left stays that way unless it moves.

CPU algorithm: the same pixel -> chords index as the greyscale version, with
one sinogram per channel, S[slot, ch], updated incrementally; selecting a move
scans the ~n candidates of each thread.
"""

import time
from dataclasses import dataclass

import numpy as np
from numba import njit, prange

from stringart import MULT, WBITS, WSCALE, pair_id, pix_map

MAX_THREADS = 8


BACKGROUNDS = ("white", "black")


@dataclass
class Thread:
    name: str
    rgb: tuple            # thread colour, 0..255 per channel
    strength: float = 0.1

    def effect(self, background="white"):
        """What one unit of coverage does to the target channels: how much it
        darkens C, M, Y on a white board, brightens R, G, B on a black one."""
        c = np.asarray(self.rgb, dtype=np.float64) / 255.0
        if background == "white":
            return 1.0 - c
        if background == "black":
            return c
        raise ValueError(f"background must be one of {BACKGROUNDS}")


def cmyk(strength=0.1):
    """Ideal cyan, magenta, yellow and black threads (white board)."""
    return [Thread("C", (0, 255, 255), strength), Thread("M", (255, 0, 255), strength),
            Thread("Y", (255, 255, 0), strength), Thread("K", (0, 0, 0), strength)]


def rgbw(strength=0.1):
    """Ideal red, green, blue and white threads (black board)."""
    return [Thread("R", (255, 0, 0), strength), Thread("G", (0, 255, 0), strength),
            Thread("B", (0, 0, 255), strength), Thread("W", (255, 255, 255), strength)]


def default_palette(background="white", strength=0.1):
    return cmyk(strength) if background == "white" else rgbw(strength)


def palette_arrays(palette, background="white"):
    """(V (T, 3), X (T,)) float64 arrays of a list of Threads, validated."""
    if not 1 <= len(palette) <= MAX_THREADS:
        raise ValueError(f"1 to {MAX_THREADS} threads")
    V = np.array([t.effect(background) for t in palette], dtype=np.float64)
    X = np.array([t.strength for t in palette], dtype=np.float64)
    if (V < 0).any() or (V > 1).any() or not (X > 0).all():
        raise ValueError("thread colours must be in 0..255 and strengths > 0")
    return V, X


def default_starts(n, T):
    """The threads start spread evenly around the circle."""
    return np.array([(t * n) // T for t in range(T)], dtype=np.int64)


# ----------------------------------------------------------------------------
# numba kernels
# ----------------------------------------------------------------------------

@njit(parallel=True, cache=True)
def line_sums3(r, W, line_canon, line_g, cptr, cpix, cwq):
    """S[L, ch] = sum_p w(p, L) r(p, ch) for every chord and channel; r: (W*W, 3)."""
    NL = line_canon.shape[0]
    S = np.empty((NL, 3), np.float64)
    for L in prange(NL):
        C = line_canon[L]
        g = line_g[L]
        a0 = 0.0
        a1 = 0.0
        a2 = 0.0
        for e in range(cptr[C], cptr[C + 1]):
            p = pix_map(g, cpix[e], W)
            q = cwq[e]
            a0 += q * r[p, 0]
            a1 += q * r[p, 1]
            a2 += q * r[p, 2]
        S[L, 0] = a0 * WSCALE
        S[L, 1] = a1 * WSCALE
        S[L, 2] = a2 * WSCALE
    return S


@njit(parallel=True, cache=True)
def greedy_color(S, line_slot, inv_len, r, V, X, nails, n, W, min_dist, max_lines, forced,
                 line_canon, line_g, cptr, cpix, cwq, rep, pix_g, pix_f, ptr2, data):
    """Multi-thread greedy with incremental per-channel sinogram updates.
    S: (NC * 8, 3) orbit-major sinogram, r: (W * W, 3) residual, V: (T, 3),
    X: (T,), nails: (T,) current nails. S, r and nails are updated in place.
    forced: (F, 2) moves; if F > 0, replay exactly those moves instead of
    choosing (to check another walk in float64).
    Returns (moves (K, 2) int32: thread, nail it moves to;
             gains (K + 1, 2): best G over all candidates, G of the move taken,
             at every step; row K is the final state, where no move was taken)."""
    P = ptr2.shape[0]
    T = V.shape[0]
    cst = np.empty(T)
    for t in range(T):
        cst[t] = X[t] * (V[t, 0] * V[t, 0] + V[t, 1] * V[t, 1] + V[t, 2] * V[t, 2])
    cap = 0
    for C in range(cptr.shape[0] - 1):
        cap = max(cap, cptr[C + 1] - cptr[C])
    d_f = np.empty(cap, np.int64)
    d_g = np.empty(cap, np.int64)
    d_w = np.empty(cap, np.float64)
    touch = np.zeros(P, np.int64)
    F = forced.shape[0]
    limit = F if F > 0 else max_lines
    moves = np.empty((limit, 2), np.int32)
    gains = np.full((limit + 1, 2), np.nan)
    cmask = (1 << WBITS) - 1
    k = 0
    while True:
        bt = -1
        bb = -1
        bG = -np.inf
        for t in range(T):
            c = nails[t]
            v0 = V[t, 0]
            v1 = V[t, 1]
            v2 = V[t, 2]
            x = X[t]
            ct = cst[t]
            for b in range(n):
                d = abs(b - c)
                if n - d < d:
                    d = n - d
                if d < min_dist:
                    continue
                L = pair_id(c, b, n)
                s = line_slot[L]
                m = (v0 * S[s, 0] + v1 * S[s, 1] + v2 * S[s, 2]) * inv_len[L]
                G = x * (2.0 * m - ct)
                if G > bG:
                    bG = G
                    bt = t
                    bb = b
        gains[k, 0] = bG
        if k == limit or (F == 0 and not bG > 0.0):
            break
        if F > 0:
            bt = forced[k, 0]
            bb = forced[k, 1]
            L = pair_id(nails[bt], bb, n)
            s = line_slot[L]
            m = (V[bt, 0] * S[s, 0] + V[bt, 1] * S[s, 1] + V[bt, 2] * S[s, 2]) * inv_len[L]
            bG = X[bt] * (2.0 * m - cst[bt])
        gains[k, 1] = bG
        L = pair_id(nails[bt], bb, n)
        C = line_canon[L]
        g = line_g[L]
        a0 = X[bt] * V[bt, 0] * WSCALE
        a1 = X[bt] * V[bt, 1] * WSCALE
        a2 = X[bt] * V[bt, 2] * WSCALE
        m = 0
        for e in range(cptr[C], cptr[C + 1]):
            p = pix_map(g, cpix[e], W)
            q = cwq[e]
            r[p, 0] -= a0 * q
            r[p, 1] -= a1 * q
            r[p, 2] -= a2 * q
            d_f[m] = pix_f[p]
            d_g[m] = pix_g[p]
            d_w[m] = q * WSCALE
            m += 1
        for j in prange(P):
            acc = 0
            for i in range(m):
                f = d_f[i]
                for tt in range(ptr2[j, f], ptr2[j, f + 1], 16):
                    acc += data[tt]
            touch[j] = acc
            for i in range(m):
                f = d_f[i]
                gp = d_g[i]
                c0 = a0 * d_w[i]
                c1 = a1 * d_w[i]
                c2 = a2 * d_w[i]
                for tt in range(ptr2[j, f], ptr2[j, f + 1]):
                    e = np.int64(data[tt])
                    C2 = e >> (3 + WBITS)
                    h = MULT[gp, (e >> WBITS) & 7]
                    s = C2 * 8 + rep[C2 * 8 + h]
                    q2 = e & cmask
                    if c0 != 0.0:
                        S[s, 0] -= c0 * q2
                    if c1 != 0.0:
                        S[s, 1] -= c1 * q2
                    if c2 != 0.0:
                        S[s, 2] -= c2 * q2
        moves[k, 0] = bt
        moves[k, 1] = bb
        nails[bt] = bb
        k += 1
    return moves[:k], gains[:k + 1]


def _run(board, target, palette, min_dist, max_lines, starts, forced, background):
    if board.data is None:
        raise ValueError("this board was built with index=False")
    palette = palette or default_palette(background)
    V, X = palette_arrays(palette, background)
    n, W = board.n, board.W
    starts = default_starts(n, len(palette)) if starts is None else np.asarray(starts, np.int64)
    r = np.ascontiguousarray(target, dtype=np.float64).reshape(W * W, 3).copy()
    timings = {}
    t = time.perf_counter()
    S = np.zeros((len(board.ca) * 8, 3))
    S[board.line_slot] = line_sums3(r, W, board.line_canon, board.line_g,
                                    board.cptr, board.cpix, board.cwq)
    timings["radon"] = time.perf_counter() - t
    t = time.perf_counter()
    moves, gains = greedy_color(
        S, board.line_slot, board.inv_len, r, V, X, starts.copy(), n, W, min_dist,
        max_lines, forced, board.line_canon, board.line_g, board.cptr, board.cpix,
        board.cwq, board.rep, board.pix_g, board.pix_f, board.ptr2, board.data)
    timings["greedy"] = time.perf_counter() - t
    return moves, gains, starts, r.reshape(W, W, 3), S[board.line_slot], timings


def generate_color(board, target, palette=None, min_dist=20, max_lines=100000, starts=None,
                   background="white"):
    """Run the colour greedy on a stringart.Board (built with its index).
    target: (W, W, 3) in [0, 1], CMY darkness on a white background, RGB
    brightness on a black one (see target_for). palette: list of Threads
    (default: CMYK on white, RGBW on black).
    Returns (moves (K, 2): thread, nail it moves to; start nails (T,);
    residual (W, W, 3); timings)."""
    moves, _, starts, r, _, timings = _run(board, target, palette, min_dist, max_lines,
                                           starts, np.empty((0, 2), np.int32), background)
    return moves, starts, r, timings


def replay_color(board, target, moves, starts, palette=None, min_dist=20, background="white"):
    """float64 replay of a list of moves (e.g. from the GPU) with the CPU's
    incremental sinogram. Returns (gains (K + 1, 2): best G over all
    candidates and G of the move taken, at every step (row K: final state);
    residual (W, W, 3); final sinogram (NL, 3))."""
    moves = np.asarray(moves, np.int32).reshape(-1, 2)
    _, gains, _, r, S, _ = _run(board, target, palette, min_dist, 0, starts, moves, background)
    return gains, r, S


# ----------------------------------------------------------------------------
# Images and outputs
# ----------------------------------------------------------------------------

def load_rgb(path, W=None):
    """Centre square crop, RGB in [0, 1], shape (W, W, 3)."""
    from PIL import Image
    im = Image.open(path).convert("RGB")
    w, h = im.size
    m = min(w, h)
    im = im.crop(((w - m) // 2, (h - m) // 2, (w - m) // 2 + m, (h - m) // 2 + m))
    if W is not None and W != m:
        im = im.resize((W, W), Image.LANCZOS)
    return np.asarray(im, dtype=np.float64) / 255.0


def target_for(rgb, background="white"):
    """What the threads must build: darkness on a white board, brightness on a black one."""
    if background not in BACKGROUNDS:
        raise ValueError(f"background must be one of {BACKGROUNDS}")
    return 1.0 - rgb if background == "white" else np.array(rgb, dtype=np.float64)


def load_target_rgb(path, W=None):
    """White-board target: CMY darkness = 1 - RGB, shape (W, W, 3)."""
    return target_for(load_rgb(path, W), "white")


def _disk(W, margin=0.5):
    yy, xx = np.mgrid[:W, :W]
    c = (W - 1) / 2.0
    return (xx - c) ** 2 + (yy - c) ** 2 <= (c + margin) ** 2


def render_float(target, residual, background="white"):
    """Linear-model rendering (what the greedy optimises), RGB in [0, 1]: the
    board colour plus or minus the drawn threads in every channel."""
    drawn = np.clip(target - residual, 0.0, 1.0)
    img = 1.0 - drawn if background == "white" else drawn
    img[~_disk(target.shape[0])] = 1.0 if background == "white" else 0.0
    return img


def render_color(target, residual, background="white"):
    """render_float as uint8 RGB."""
    return (render_float(target, residual, background) * 255 + 0.5).astype(np.uint8)


def gauss_blur(img, sigma):
    """Separable Gaussian blur of a (H, W, ...) array, reflected edges."""
    r = int(3 * sigma + 0.5)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    for axis in (0, 1):
        pad = [(0, 0)] * img.ndim
        pad[axis] = (r, r)
        a = np.pad(img, pad, mode="reflect")
        n = img.shape[axis]
        img = sum(k[i] * np.take(a, np.arange(i, i + n), axis=axis) for i in range(2 * r + 1))
    return img


def blur_error(img, rgb, sigma=2.0):
    """RMS difference inside the board after a Gaussian blur (seen from a
    distance): how far a rendering is from the image."""
    d = (gauss_blur(img, sigma) - gauss_blur(rgb, sigma))[_disk(img.shape[0], -2.0)]
    return float(np.sqrt(np.mean(d ** 2)))


def choose_background(rgb, run, palettes=None, margin=0.05, sigma=2.0):
    """Generate on both boards and keep the better one.
    run(target, palette, background) -> (moves, starts, residual, timings), e.g.
    a bound GpuBoard.generate_color or generate_color. A black board is kept only
    if its blur error is at least `margin` (5%) lower: by eye, near-equal
    errors still favour the white board, whose artefacts are less visible
    (on the 10 test images this picks black for the two backlit/high-key
    portraits only). Returns (chosen background, {background: (moves, starts,
    residual, timings, error)})."""
    palettes = palettes or {}
    res = {}
    for bg in BACKGROUNDS:
        target = target_for(rgb, bg)
        moves, starts, r, tm = run(target, palettes.get(bg) or default_palette(bg), bg)
        res[bg] = (moves, starts, r, tm, blur_error(render_float(target, r, bg), rgb, sigma))
    choice = "black" if res["black"][4] < (1.0 - margin) * res["white"][4] else "white"
    return choice, res


def thread_counts(moves, palette):
    return {t.name: int((moves[:, 0] == i).sum()) for i, t in enumerate(palette)}


def write_moves(path, moves, starts, palette, n, background="white"):
    """Winding instructions: one line per thread move, in drawing order."""
    nails = np.array(starts, np.int64).copy()
    with open(path, "w") as f:
        f.write(f"# colour string art, {n} nails, {background} board; threads: "
                + ", ".join(f"{t.name} rgb{tuple(t.rgb)} x={t.strength}" for t in palette) + "\n")
        f.write("# start nails: " + ", ".join(f"{t.name} {s}" for t, s in zip(palette, starts)) + "\n")
        f.write("# step thread from to\n")
        for k, (t, b) in enumerate(moves, 1):
            f.write(f"{k} {palette[t].name} {nails[t]} {b}\n")
            nails[t] = b


def parse_palette(strength, strengths, background="white"):
    """Default palette of the background (CMYK / RGBW); strengths like
    'C=0.1,K=0.08' override the common one (names not in it are ignored, so
    one string can serve both boards)."""
    pal = default_palette(background, strength)
    if strengths:
        by_name = {t.name: t for t in pal}
        for item in strengths.split(","):
            name, val = item.split("=")
            if name.strip().upper() in by_name:
                by_name[name.strip().upper()].strength = float(val)
    return pal


def main():
    import argparse
    from PIL import Image
    ap = argparse.ArgumentParser(description="Colour string art (CMYK threads on white, RGBW on black)")
    ap.add_argument("image")
    ap.add_argument("-n", "--nails", type=int, default=800)
    ap.add_argument("-x", "--strength", type=float, default=0.1, help="strength of every thread")
    ap.add_argument("--strengths", default=None, help="per-thread override, e.g. C=0.1,K=0.08")
    ap.add_argument("--background", choices=["white", "black", "auto"], default="white",
                    help="board colour; auto: generate on both, keep the better one")
    ap.add_argument("--min-dist", type=int, default=20)
    ap.add_argument("--max-lines", type=int, default=100000, help="total over all threads")
    ap.add_argument("--size", type=int, default=None)
    ap.add_argument("--gpu", action="store_true", help="use the Metal version")
    ap.add_argument("-o", "--out", default=None, help="output PNG")
    a = ap.parse_args()
    rgb = load_rgb(a.image, a.size)
    W = rgb.shape[0]
    pals = {bg: parse_palette(a.strength, a.strengths, bg) for bg in BACKGROUNDS}
    t = time.perf_counter()
    if a.gpu:
        from stringart_gpu import GpuBoard
        board = GpuBoard(a.nails, W)

        def run(target, pal, bg):
            return board.generate_color(target, pal, a.min_dist, a.max_lines, background=bg)
    else:
        from stringart import Board
        board = Board(a.nails, W)

        def run(target, pal, bg):
            return generate_color(board, target, pal, a.min_dist, a.max_lines, background=bg)
    print(f"board: {time.perf_counter() - t:.2f}s")
    if a.background == "auto":
        bg, res = choose_background(rgb, run, pals)
        print("blur error: " + ", ".join(f"{k} board {v[4]:.4f}" for k, v in res.items())
              + f" -> {bg} board")
        moves, starts, r, tm, _ = res[bg]
    else:
        bg = a.background
        moves, starts, r, tm = run(target_for(rgb, bg), pals[bg], bg)
    pal = pals[bg]
    print(f"{bg} board: {len(moves)} lines ({thread_counts(moves, pal)}), "
          + ", ".join(f"{k} {v:.2f}s" for k, v in tm.items()))
    out = a.out or a.image.rsplit(".", 1)[0] + "_color.png"
    Image.fromarray(render_color(target_for(rgb, bg), r, bg)).save(out)
    write_moves(out.rsplit(".", 1)[0] + "_moves.txt", moves, starts, pal, a.nails, bg)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
