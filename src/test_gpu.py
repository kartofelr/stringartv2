"""Checks of the Metal version against the CPU. Run: python src/test_gpu.py

1. the compact chord format decodes to exactly the CPU's pixels and weights;
2. the score kernel matches the CPU's float64 scores from every nail;
3. every step of a GPU walk, replayed in float64, picked a best chord (up to
   float32 rounding), passed the x/2 threshold, and the walk stopped only when
   no chord from the last nail passed it; the GPU residual matches the replay.
"""

import glob
import time

import numpy as np
from numba import njit, prange

from stringart import WSCALE, Board, load_target, pair_id, pix_map
from stringart_gpu import GpuBoard, decode_chord

TOL = 1e-5      # float32 vs float64 score difference allowed (scores are O(0.1-1))


@njit(parallel=True, cache=True)
def _replay(seq, r, x, n, W, min_dist, line_canon, line_g, cptr, cpix, cwq, inv_len):
    """float64 replay of a nail sequence. Returns, for every step, the best
    candidate score and the score of the chord that was taken (r is updated)."""
    K = len(seq) - 1
    best = np.empty(K + 1)
    taken = np.full(K + 1, np.nan)
    sc = np.empty(n)
    for k in range(K + 1):
        c = seq[k]
        for b in prange(n):
            d = abs(b - c)
            d = min(d, n - d)
            if d < min_dist:
                sc[b] = -np.inf
            else:
                L = pair_id(c, b, n)
                C = line_canon[L]
                g = line_g[L]
                acc = 0.0
                for e in range(cptr[C], cptr[C + 1]):
                    acc += cwq[e] * r[pix_map(g, cpix[e], W)]
                sc[b] = acc * WSCALE * inv_len[L]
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


def check_encoding(gb):
    b = gb.board
    for C in range(len(b.ca)):
        p, q = decode_chord(gb, C)
        s, e = b.cptr[C], b.cptr[C + 1]
        o = np.argsort(b.cpix[s:e])
        assert np.array_equal(p, b.cpix[s:e][o]) and np.array_equal(q, b.cwq[s:e][o]), C


def check_scores(gb, target, nails, min_dist):
    b = gb.board
    ref = b.sums(target.ravel()) * b.inv_len
    for c in nails:
        s = gb.scores_for(c, target, min_dist)
        for k in range(b.n):
            d = min(abs(k - c), b.n - abs(k - c))
            if d < min_dist:
                assert s[k] == -np.inf
            else:
                assert abs(s[k] - ref[pair_id(c, k, b.n)]) < TOL, (c, k, s[k])


def check_walk(gb, target, x, min_dist, max_lines=30000, start=0):
    b = gb.board
    seq, r_gpu, _ = gb.generate(target, x, min_dist, max_lines, start)
    r = target.ravel().astype(np.float64).copy()
    best, taken = _replay(seq.astype(np.int64), r, x, b.n, b.W, min_dist, b.line_canon,
                          b.line_g, b.cptr, b.cpix, b.cwq, b.inv_len)
    K = len(seq) - 1
    if K:
        assert (best[:K] - taken[:K]).max() < TOL, "a step did not take a best chord"
        assert taken[:K].min() > x / 2 - TOL, "a step took a chord below x/2"
    if K < max_lines:
        assert best[K] < x / 2 + TOL, "stopped while a chord still scored above x/2"
    assert np.abs(r_gpu.ravel() - r).max() < 1e-4, "GPU residual differs from the replay"
    seq_cpu = b.generate(target, x, min_dist, max_lines, start)[0] if b.data is not None else None
    return seq, seq_cpu, (best[:K] - taken[:K]).max() if K else 0.0


def same_prefix(a, b):
    m = min(len(a), len(b))
    d = np.nonzero(a[:m] != b[:m])[0]
    return int(d[0]) if len(d) else m


def main():
    rng = np.random.default_rng(0)
    for n, W, aa in [(32, 48, True), (40, 61, True), (48, 50, False), (64, 96, True)]:
        b = Board(n, W, aa)
        gb = GpuBoard(b)
        check_encoding(gb)
        t = rng.random((W, W))
        check_scores(gb, t, range(n), 3)
        seq, cpu, gap = check_walk(gb, t, 0.1, 3)
        check_walk(gb, t, 0.1, 3, max_lines=50, start=n // 3)
        print(f"n={n} W={W} aa={aa}: ok ({len(seq) - 1} lines, {gb.n_explicit}/{len(b.ca)} "
              f"explicit chords, same nails as CPU: {np.array_equal(seq, cpu)})")

    t0 = time.perf_counter()
    b = Board(800, 1080)
    gb = GpuBoard(b)
    check_encoding(gb)
    img = load_target(sorted(glob.glob("images/*.jpg"))[0])
    check_scores(gb, img, [0, 37, 100, 199, 200, 401, 650, 799], 20)
    print(f"n=800 W=1080: encoding and scores ok ({time.perf_counter() - t0:.0f}s)")
    for path in sorted(glob.glob("images/*.jpg"))[:3]:
        img = load_target(path)
        seq, cpu, gap = check_walk(gb, img, 0.1, 20)
        print(f"  {path}: walk ok, {len(seq) - 1} lines (CPU {len(cpu) - 1}), largest "
              f"float32 pick gap {gap:.1e}, identical to CPU for {same_prefix(seq, cpu)} nails")
    print("all GPU checks passed")


if __name__ == "__main__":
    main()
