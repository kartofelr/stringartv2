"""Correctness checks on small boards. Run: python src/test_stringart.py"""

import itertools
from collections import defaultdict

import numpy as np

from stringart import MULT, WBITS, WSCALE, Board, nail_map, pair_id, pix_map


def check_board(n, W, aa, parts=None):
    b = Board(n, W, aa, parts)
    pairs = list(itertools.combinations(range(n), 2))

    def act(g, L):
        a, c = pairs[L]
        return pair_id(nail_map(g, a, n), nail_map(g, c, n), n)

    # 1. the pixel action and the nail action agree on nail positions,
    #    MULT is the group law for both, and chord slots are unique
    for g in range(8):
        for j in range(n):
            x, y, m = b.nx[j], b.ny[j], W - 1
            x2, y2 = [(x, y), (m - y, x), (m - x, m - y), (y, m - x),
                      (x, m - y), (y, x), (m - x, y), (m - y, m - x)][g]
            k = nail_map(g, j, n)
            assert abs(x2 - b.nx[k]) < 1e-9 and abs(y2 - b.ny[k]) < 1e-9, (g, j)
    for g, h, j in itertools.product(range(8), range(8), range(n)):
        assert nail_map(MULT[g, h], j, n) == nail_map(g, nail_map(h, j, n), n)
    assert len(set(b.line_slot.tolist())) == b.n_lines

    # 2. one canonical chord per orbit, first nail in [0, n/8] (closed)
    orbits = {min(tuple(sorted((nail_map(g, a, n), nail_map(g, c, n)))) for g in range(8))
              for a, c in pairs}
    assert len(orbits) == len(b.ca), (len(orbits), len(b.ca))
    assert b.ca.max() <= n // 8
    assert any(a == n // 8 for a in b.ca), "the 45 degree nail must start some canonical chords"

    # 3. forward lists are exactly equivariant: pixels(g.L) == g.pixels(L)
    fwd = []
    for a, c in pairs:
        p, w = b.chord_pixels(a, c)
        assert len(set(p.tolist())) == len(p)
        fwd.append(dict(zip(p.tolist(), w.tolist())))
    for L, d in enumerate(fwd):
        for g in range(8):
            assert {pix_map(g, p, W): w for p, w in d.items()} == fwd[act(g, L)], (L, g)

    # 4. pixel -> chords index (one octant + symmetry, split in parts)
    #    == transpose of the forward lists
    brute = defaultdict(dict)
    for L, d in enumerate(fwd):
        for p, w in d.items():
            brute[p][L] = w
    for p in range(W * W):
        f, g = b.pix_f[p], b.pix_g[p]
        got = {}
        for j in range(b.parts):
            for v in b.data[b.ptr2[j, f]:b.ptr2[j, f + 1]]:
                v = int(v)
                C, h, q = v >> (3 + WBITS), (v >> WBITS) & 7, v & ((1 << WBITS) - 1)
                assert b.cbound[j] <= C < b.cbound[j + 1]
                L = act(g, act(h, pair_id(int(b.ca[C]), int(b.cb[C]), n)))
                # the slot the greedy writes to is this chord's slot
                assert C * 8 + int(b.rep[C * 8 + MULT[g, h]]) == b.line_slot[L]
                assert L not in got
                got[L] = q * WSCALE
        assert got == brute.get(p, {}), p

    # 5. greedy with incremental updates == greedy that rescores from the residual
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[:W, :W]
    target = 0.5 + 0.4 * np.sin(xx / 5.0) * np.cos(yy / 7.0) + 0.1 * rng.random((W, W))
    x, md = 0.1, 2
    seq1, r1, _ = b.generate(target, x=x, min_dist=md, method="inverted")
    seq2, r2, _ = b.generate(target, x=x, min_dist=md, method="rescore")
    assert len(seq1) > 50
    assert np.array_equal(seq1, seq2), "inverted and rescoring greedies diverged"
    assert np.allclose(r1, r2)
    S_rec = b.sums(r1.ravel())
    assert np.abs(b.last_S - S_rec).max() < 1e-9 * max(1.0, np.abs(S_rec).max())
    # stopping rule: nothing reachable from the last nail scores above x/2
    last = seq1[-1]
    for k in range(n):
        d = min(abs(k - last), n - abs(k - last))
        if d >= md:
            L = pair_id(last, k, n)
            assert S_rec[L] * b.inv_len[L] <= x / 2 + 1e-12
    print(f"ok  n={n} W={W} aa={aa} parts={b.parts}: {b.n_lines} chords, "
          f"{len(b.ca)} canonical, {len(seq1) - 1} lines drawn, identical to rescoring baseline")


if __name__ == "__main__":
    check_board(32, 48, True)
    check_board(32, 48, True, parts=7)
    check_board(40, 61, True)
    check_board(48, 50, False)
    check_board(64, 96, True, parts=3)
