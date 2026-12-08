"""Checks of the live mode (stringart_live.py). Run: python src/test_live.py

Greyscale, on a white and on a black board:
1. lprep: the target matches the CPU formula (levels, gamma; darkness on
   white, brightness on black);
2. with stick = 0 a frame is exactly GpuBoard.generate on that target (same
   nails, same residual), and lrender matches stringart.render (or its
   black-board version);
3. the chord set of a frame is exactly the chords of its nail sequence;
4. with stick > 0, over consecutive noisy frames, every step replayed in
   float64 took a best chord for score + stick * (drawn in the frame before),
   above x / 2, and the walk stopped only when none was left; the residual
   matches the replay; a capped frame draws exactly `lines` lines.
Colour (CMYK on white, RGBW on black):
5. lprep3: channel targets and every thread's projection plane match the
   CPU formula;
6. a frame replayed in float64 by stringart_color.replay_color takes a best
   move at every step and stops correctly; residual, picture (render_color)
   and per-thread chord sets match;
7. with stick > 0 (small boards), every move replayed in float64 is a best
   one for G + 2 x |v|^2 stick * (drawn by that thread in the frame before).
"""

import cv2
import numpy as np
from numba import njit

from stringart import WSCALE, Board, pair_id, pix_map, render
from stringart_color import (default_palette, line_sums3, palette_arrays, render_color,
                             replay_color)
from stringart_live import LiveBoard, Levels, default_min_dist, to_square

TOL = 1e-5


@njit(cache=True)
def _replay(seq, r, x, n, W, min_dist, prev, stick, line_canon, line_g, cptr, cpix, cwq, inv_len):
    """float64 replay of a sticky walk: best candidate and taken chord's score
    (mean residual + stick if the chord is in prev) at every step."""
    K = len(seq) - 1
    best = np.empty(K + 1)
    taken = np.full(K + 1, np.nan)
    sc = np.empty(n)
    for k in range(K + 1):
        c = seq[k]
        for b in range(n):
            d = abs(b - c)
            d = min(d, n - d)
            if d < min_dist:
                sc[b] = -np.inf
                continue
            L = pair_id(c, b, n)
            C = line_canon[L]
            g = line_g[L]
            acc = 0.0
            for e in range(cptr[C], cptr[C + 1]):
                acc += cwq[e] * r[pix_map(g, cpix[e], W)]
            sc[b] = acc * WSCALE * inv_len[L] + (stick if prev[L] else 0.0)
        best[k] = sc.max()
        if k < K:
            nb = seq[k + 1]
            taken[k] = sc[nb]
            L = pair_id(c, nb, n)
            C = line_canon[L]
            g = line_g[L]
            for e in range(cptr[C], cptr[C + 1]):
                r[pix_map(g, cpix[e], W)] -= x * WSCALE * cwq[e]
    return best, taken


def pairs_of(seq, n):
    s = np.zeros(n * (n - 1) // 2, bool)
    for a, b in zip(seq[:-1], seq[1:]):
        s[pair_id(int(a), int(b), n)] = True
    return s


def pairs_of_moves(moves, starts, n, T):
    s = np.zeros((T, n * (n - 1) // 2), bool)
    nails = np.array(starts)
    for t, b in moves:
        s[t, pair_id(int(nails[t]), int(b), n)] = True
        nails[t] = b
    return s


def build(v, lo, hi, gamma, bg):
    v = np.clip((v.astype(np.float64) - lo) / (hi - lo), 0.0, 1.0) ** gamma
    return v if bg == "black" else 1.0 - v


def render_grey(t, r, bg):
    if bg == "white":
        return render(t, r)
    W = t.shape[0]
    img = np.clip(t - r, 0.0, 1.0)
    yy, xx = np.mgrid[:W, :W]
    c = (W - 1) / 2.0
    img[(xx - c) ** 2 + (yy - c) ** 2 > (c + 0.5) ** 2] = 0.0
    return (img * 255 + 0.5).astype(np.uint8)


# ------------------------------------------------------------------- grey

def check_prep(lb, grey, lo, hi, gamma, bg):
    lb.run(grey, 0.1, 0, None, 0.0, lo, hi, gamma, bg)
    assert np.abs(lb.target() - build(grey, lo, hi, gamma, bg)).max() < 1e-5, "lprep target"
    assert np.array_equal(lb.residual(), lb.target()), "lprep residual"


def check_frame_vs_generate(lb, grey, x, md, bg):
    lb.forget()
    out, seq, info = lb.run(grey, x, lb.max_lines, md, 0.0, background=bg)
    seq, out = seq.copy(), out.copy()
    tgt, res = lb.target(), lb.residual()
    s2, r2, _ = lb.generate(tgt, x, md, lb.max_lines)
    assert np.array_equal(seq, s2), "live walk differs from GpuBoard.generate"
    assert np.array_equal(res, r2.astype(np.float32)), "live residual differs"
    ref = render_grey(tgt.astype(np.float64), res.astype(np.float64), bg)
    assert np.abs(out.astype(int) - ref).max() <= 1, "lrender"
    assert np.array_equal(lb.chord_set(), pairs_of(seq, lb.n)), "chord set"
    assert info["lines"] == len(seq) - 1 and info["steps"] >= info["lines"]
    return len(seq) - 1


def check_sticky(lb, frames, x, md, stick, cap, bg):
    b = lb.board
    lb.forget()
    prev = np.zeros(lb.npairs, bool)
    worst = 0.0
    for f, grey in enumerate(frames):
        out, seq, info = lb.run(grey, x, cap, md, stick, background=bg)
        seq = seq.astype(np.int64).copy()
        r = lb.target().astype(np.float64).ravel().copy()
        best, taken = _replay(seq, r, x, b.n, b.W, md, prev, stick, b.line_canon,
                              b.line_g, b.cptr, b.cpix, b.cwq, b.inv_len)
        K = len(seq) - 1
        if K:
            gap = (best[:K] - taken[:K]).max()
            assert gap < TOL, f"frame {f}: a step did not take a best chord ({gap})"
            assert taken[:K].min() > x / 2 - TOL, f"frame {f}: a chord below x / 2"
            worst = max(worst, gap)
        if K < cap:
            assert best[K] < x / 2 + TOL, f"frame {f}: stopped early"
        else:
            assert K == cap
        assert np.abs(lb.residual().ravel() - r).max() < 1e-4, f"frame {f}: residual"
        cur = lb.chord_set()
        assert np.array_equal(cur, pairs_of(seq, lb.n)), f"frame {f}: chord set"
        if f:
            assert abs(lb.turnover() - (1 - (cur & prev).sum() / cur.sum())) < 1e-12
        prev = cur
    return worst


# ----------------------------------------------------------------- colour

def check_prep3(lb, bgr, lo, hi, gamma, bg):
    lb.run(bgr, 0.1, 0, None, 0.0, lo, hi, gamma, bg, color=True)
    t = build(bgr[:, :, ::-1], lo, hi, gamma, bg)
    assert np.abs(lb.target() - t).max() < 1e-5, "lprep3 target"
    assert np.array_equal(lb.residual(), lb.target()), "lprep3 residual"
    V, _ = palette_arrays(default_palette(bg), bg)
    for u in range(len(V)):
        p = lb._untile(lb.r3[(3 + u) * lb.WW:(4 + u) * lb.WW])
        assert np.abs(p - t @ V[u]).max() < 1e-5, "lprep3 projection"


def check_color_frame(lb, cpu, bgr, x, md, bg):
    lb.forget()
    out, moves, info = lb.run(bgr, x, lb.max_lines, md, 0.0, background=bg, color=True)
    out, moves = out.copy(), moves.copy()
    tgt = lb.target().astype(np.float64)
    pal = default_palette(bg, x)
    gains, r, _ = replay_color(cpu, tgt, moves, info["starts"], pal, md, bg)
    K = len(moves)
    gap = (gains[:K, 0] - gains[:K, 1]).max() if K else 0.0
    assert gap < TOL, "a live colour move was not a best one"
    assert K == 0 or gains[:K, 1].min() > -TOL, "a move with no gain"
    assert gains[K, 0] < TOL, "stopped while a move still had a gain"
    assert np.abs(lb.residual() - r).max() < 1e-4, "colour residual differs from the replay"
    ref = render_color(tgt, lb.residual().astype(np.float64), bg)[:, :, ::-1]
    assert np.abs(out.astype(int) - ref).max() <= 1, "lrender3"
    assert np.array_equal(lb.chord_set(), pairs_of_moves(moves, info["starts"], lb.n, len(pal))), \
        "colour chord sets"
    return K, gap


def color_replay_bonus(b, target, moves, starts, V, X, md, prev, stick):
    """Brute force float64: (best G, taken G) at every move, G including the
    bonus 2 x |v|^2 stick of the chords each thread drew in the frame before."""
    n = b.n
    r = target.reshape(-1, 3).astype(np.float64).copy()
    nails = np.array(starts)
    out = []
    for k in range(len(moves) + 1):
        S = line_sums3(r, b.W, b.line_canon, b.line_g, b.cptr, b.cpix, b.cwq)
        G = np.full((len(V), n), -np.inf)
        for t, c in enumerate(nails):
            for kk in range(n):
                if min(abs(kk - c), n - abs(kk - c)) >= md:
                    L = pair_id(int(c), kk, n)
                    vv = X[t] * V[t] @ V[t]
                    G[t, kk] = X[t] * (2 * (S[L] @ V[t]) * b.inv_len[L] - vv) \
                        + (2 * vv * stick if prev[t, L] else 0.0)
        if k == len(moves):
            out.append((G.max(), np.nan))
            break
        t, nb = moves[k]
        out.append((G.max(), G[t, nb]))
        p, w = b.chord_pixels(int(nails[t]), int(nb))
        r[p] -= X[t] * V[t] * w[:, None]
        nails[t] = nb
    return np.array(out), r


def check_color_sticky(lb, cpu, frames, x, md, stick, bg):
    pal = default_palette(bg, x)
    V, X = palette_arrays(pal, bg)
    lb.forget()
    prev = np.zeros((len(pal), lb.npairs), bool)
    worst = 0.0
    for f, bgr in enumerate(frames):
        out, moves, info = lb.run(bgr, x, lb.max_lines, md, stick, background=bg, color=True)
        moves = moves.copy()
        g, r = color_replay_bonus(cpu, lb.target(), moves, info["starts"], V, X, md, prev, stick)
        K = len(moves)
        if K:
            gap = (g[:K, 0] - g[:K, 1]).max()
            assert gap < TOL, f"frame {f}: a sticky colour move was not a best one ({gap})"
            assert g[:K, 1].min() > -TOL
            worst = max(worst, gap)
        assert g[K, 0] < TOL, f"frame {f}: stopped early"
        assert np.abs(lb.residual().reshape(-1, 3) - r).max() < 1e-4
        prev = lb.chord_set()
        assert np.array_equal(prev, pairs_of_moves(moves, info["starts"], lb.n, len(pal)))
    return worst


def noisy(img, frames, sigma, rng):
    return [np.clip(img + rng.normal(0, sigma, img.shape), 0, 255).astype(np.uint8)
            for _ in range(frames)]


def main():
    rng = np.random.default_rng(1)
    for n, W in [(32, 48), (64, 96), (256, 512)]:
        lb = LiveBoard(n, W, max_lines=6000)
        cpu = Board(n, W)                                  # CPU replays (with index)
        md = default_min_dist(n) if n >= 200 else 3
        if n >= 200:
            bgr = to_square(cv2.imread("images/portrait_sunglasses.jpg"), W, color=True)
        else:
            bgr = (rng.random((W, W, 3)) * 255).astype(np.uint8)
        grey = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        for bg in ("white", "black"):
            check_prep(lb, grey, 0.0, 255.0, 1.0, bg)
            check_prep(lb, grey, 30.0, 200.0, 1.0, bg)
            check_prep(lb, grey, 10.0, 240.0, 0.7, bg)
            K = check_frame_vs_generate(lb, grey, 0.15, md, bg)
            frames = noisy(grey, 5, 3.0, rng)
            worst = check_sticky(lb, frames, 0.15, md, 0.02, lb.max_lines, bg)
            check_sticky(lb, frames[:3], 0.15, md, 0.05, max(1, K // 2), bg)   # capped
            print(f"n={n} W={W} grey on {bg}: ok ({K} lines; sticky walks over {len(frames)} "
                  f"frames, largest float32 pick gap {worst:.1e})")
        for bg in ("white", "black"):
            check_prep3(lb, bgr, 0.0, 255.0, 1.0, bg)
            check_prep3(lb, bgr, 20.0, 230.0, 0.8, bg)
            K, gap = check_color_frame(lb, cpu, bgr, 0.15, md, bg)
            msg = f"n={n} W={W} colour on {bg}: ok ({K} moves, largest float32 gain gap {gap:.1e}"
            if n <= 64:
                worst = check_color_sticky(lb, cpu, noisy(bgr, 3, 3.0, rng), 0.15, md, 0.02, bg)
                msg += f"; sticky walks over 3 frames, largest gap {worst:.1e}"
            print(msg + ")")
    lv = Levels(64)
    flat = np.full((64, 64), 128, np.uint8)
    lo, hi = lv(flat)
    assert hi - lo >= lv.min_range - 1e-9 and lo < 128 < hi, "levels on a flat frame"
    print("all live checks passed")


if __name__ == "__main__":
    main()
