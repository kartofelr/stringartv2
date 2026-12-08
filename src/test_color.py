"""Checks of the colour mode (CPU and Metal). Run: python src/test_color.py

1. with a single thread the colour walk is the greyscale walk (black thread on
   a grey image, cyan thread on its own channel);
2. CPU colour walks on small boards, checked step by step against a brute-force
   float64 rescoring from the residual: every move is a best (thread, chord),
   its gain is positive, the walk stops only when no gain is left, and the
   incremental sinogram equals the Radon sums of the final residual;
3. the GPU scores (mean projected residual per thread) match the CPU's;
4. GPU walks, replayed in float64 by the CPU (replay_color), pick a best move
   at every step (up to float32 rounding) and stop correctly; the GPU residual
   matches the replay. Ideal CMYK, ideal RGBW on a black board and an
   arbitrary palette on both boards, capped walks and custom starts included;
5. the automatic board choice keeps the black board for the high-key portrait.
"""

import glob
import time

import numpy as np

from stringart import Board, pair_id
from stringart_color import (Thread, choose_background, cmyk, generate_color, line_sums3,
                             load_rgb, palette_arrays, replay_color, rgbw, target_for)

TOL = 1e-5      # float32 vs float64 gain difference allowed on the GPU

# an arbitrary palette: off-hue threads, different strengths
ODD = [Thread("teal", (40, 160, 150), 0.08), Thread("rust", (180, 80, 40), 0.12),
       Thread("navy", (20, 30, 90), 0.1)]


def sums(b, r):
    return line_sums3(r.reshape(-1, 3), b.W, b.line_canon, b.line_g, b.cptr, b.cpix, b.cwq)


def all_gains(b, S, nails, V, X, min_dist):
    n = b.n
    G = np.full((len(nails), n), -np.inf)
    for t, c in enumerate(nails):
        for k in range(n):
            if min(abs(k - c), n - abs(k - c)) >= min_dist:
                L = pair_id(c, k, n)
                m = S[L] @ V[t] * b.inv_len[L]
                G[t, k] = X[t] * (2 * m - X[t] * V[t] @ V[t])
    return G


def brute_check(b, target, moves, starts, palette, min_dist, bg, capped=False, tol=1e-9):
    """Rescore everything from the residual at every step (float64)."""
    V, X = palette_arrays(palette, bg)
    r = target.reshape(-1, 3).astype(np.float64).copy()
    nails = np.array(starts)
    for k in range(len(moves) + 1):
        G = all_gains(b, sums(b, r), nails, V, X, min_dist)
        if k == len(moves):
            assert capped or G.max() <= tol, "stopped while a move still had a positive gain"
            break
        t, nb = moves[k]
        assert G[t, nb] >= G.max() - tol and G[t, nb] > 0, (k, G[t, nb], G.max())
        p, w = b.chord_pixels(nails[t], nb)
        r[p] -= X[t] * V[t] * w[:, None]
        nails[t] = nb
    return r


def check_single_thread(b, rng, min_dist):
    t = rng.random((b.W, b.W))
    seq = b.generate(t, 0.1, min_dist)[0]
    grey = np.repeat(t[:, :, None], 3, 2)
    mk = generate_color(b, grey, [Thread("K", (0, 0, 0))], min_dist, starts=[0])[0]
    cyan = np.stack([t, 0 * t, 0 * t], 2)
    mc = generate_color(b, cyan, [Thread("C", (0, 255, 255))], min_dist, starts=[0])[0]
    assert np.array_equal(mk[:, 1], seq[1:]) and np.array_equal(mc[:, 1], seq[1:])


def check_cpu_walk(b, target, palette, min_dist, bg, max_lines=100000, starts=None):
    moves, st, r, _ = generate_color(b, target, palette, min_dist, max_lines, starts, bg)
    r_ref = brute_check(b, target, moves, st, palette, min_dist, bg, capped=len(moves) == max_lines)
    assert np.abs(r.reshape(-1, 3) - r_ref).max() < 1e-9
    gains, r2, S = replay_color(b, target, moves, st, palette, min_dist, bg)
    assert np.abs(S - sums(b, r2)).max() < 1e-9, "incremental sinogram drifted"
    return moves


def check_partials(gb, target, palette, nails, min_dist, bg="white"):
    b = gb.board
    S = sums(b, target)
    P = gb.color_partials(target, palette, nails, min_dist, bg)
    V, _ = palette_arrays(palette, bg)
    for t, c in enumerate(nails):
        for k in range(b.n):
            if min(abs(k - c), b.n - abs(k - c)) < min_dist:
                continue
            L = pair_id(c, k, b.n)
            assert abs(P[t, k] - S[L] @ V[t] * b.inv_len[L]) < TOL, (t, k)


def check_gpu_walk(gb, target, palette, min_dist, bg="white", max_lines=100000, starts=None):
    b = gb.board
    moves, st, r_gpu, _ = gb.generate_color(target, palette, min_dist, max_lines, starts,
                                            background=bg)
    gains, r, _ = replay_color(b, target, moves, st, palette, min_dist, bg)
    K = len(moves)
    gap = (gains[:K, 0] - gains[:K, 1]).max() if K else 0.0
    assert gap < TOL, "a GPU step did not take a best move"
    assert K == 0 or gains[:K, 1].min() > -TOL, "a GPU step took a move with no gain"
    assert K == max_lines or gains[K, 0] < TOL, "the GPU stopped while a move still had a gain"
    assert np.abs(r_gpu - r).max() < 1e-4, "GPU residual differs from the replay"
    cpu = generate_color(b, target, palette, min_dist, max_lines, starts, bg)[0]
    return moves, cpu, gap


def same_prefix(a, b):
    m = min(len(a), len(b))
    d = np.nonzero((a[:m] != b[:m]).any(1))[0]
    return int(d[0]) if len(d) else m


def main():
    from stringart_gpu import GpuBoard
    rng = np.random.default_rng(0)
    for n, W, aa in [(32, 48, True), (40, 61, True), (48, 50, False), (64, 96, True)]:
        b = Board(n, W, aa)
        gb = GpuBoard(b)
        check_single_thread(b, rng, 3)
        t = rng.random((W, W, 3))
        for pal, bg in ((cmyk(), "white"), (rgbw(), "black"), (ODD, "white"), (ODD, "black")):
            m = check_cpu_walk(b, t, pal, 3, bg)
            check_cpu_walk(b, t, pal, 3, bg, max_lines=40, starts=rng.integers(0, n, len(pal)))
            check_partials(gb, t, pal, rng.integers(0, n, len(pal)), 3, bg)
            g, cpu, gap = check_gpu_walk(gb, t, pal, 3, bg)
            check_gpu_walk(gb, t, pal, 3, bg, max_lines=40, starts=rng.integers(0, n, len(pal)))
            print(f"n={n} W={W} aa={aa} {'+'.join(p.name for p in pal)} on {bg}: ok "
                  f"({len(m)} moves, GPU same as CPU: {np.array_equal(g, cpu)})")

    t0 = time.perf_counter()
    b = Board(800, 1080)
    gb = GpuBoard(b)
    paths = sorted(glob.glob("images/*.jpg"))
    rgb = load_rgb(paths[0])
    check_partials(gb, target_for(rgb, "white"), cmyk(), [0, 101, 399, 650], 20)
    check_partials(gb, target_for(rgb, "white"), ODD, [37, 200, 799], 20)
    check_partials(gb, target_for(rgb, "black"), ODD, [37, 200, 799], 20, "black")
    print(f"n=800 W=1080: GPU scores ok ({time.perf_counter() - t0:.0f}s)")
    walks = [(p, "white", cmyk()) for p in paths[:3]] + [("images/portrait_sunglasses.jpg", "black", rgbw())]
    for path, bg, pal in walks:
        g, cpu, gap = check_gpu_walk(gb, target_for(load_rgb(path), bg), pal, 20, bg)
        print(f"  {path} on {bg}: GPU walk ok, {len(g)} moves (CPU {len(cpu)}), largest "
              f"float32 gain gap {gap:.1e}, identical to CPU for {same_prefix(g, cpu)} moves")

    def run(target, pal, bg):
        return gb.generate_color(target, pal, 20, background=bg)
    for name, want in (("portrait_sunglasses", "black"), ("nature_vulture", "white")):
        bg, res = choose_background(load_rgb(f"images/{name}.jpg"), run)
        assert bg == want, (name, {k: v[4] for k, v in res.items()})
        print(f"  {name}: automatic board choice {bg} (blur error white "
              f"{res['white'][4]:.4f}, black {res['black'][4]:.4f})")
    print("all colour checks passed")


if __name__ == "__main__":
    main()
