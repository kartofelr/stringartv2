"""Greyscale string-art generator (numba).

Board: the circle inscribed in a W x W image, with n nails evenly spaced
(n divisible by 8). Target: darkness t = 1 - grey/255.

Each chord L covers pixels p with an antialiased weight w(p, L) (the chord's
path length through the pixel, split between the two nearest pixels, quantised
to 12 bits). Drawing L with strength x subtracts x * w(p, L) from the residual r.

The algorithm keeps the full "sinogram" S[L] = sum_p w(p, L) * r(p) up to date.
The score of chord L is S[L] / len(L) with len(L) = sum_p w(p, L) (its length):
the mean residual darkness along the chord, i.e. the length-normalised Radon
value. The walk stops when no chord from the current nail scores above x / 2
(for unit weights that is exactly "drawing it would raise the squared error").

Drawing L walks its pixels and, through the pixel -> chords index, subtracts
x * w(p, L) * w(p, L2) from S[L2] for every chord L2 through each pixel.

Symmetry: the pixel grid and the nails share the dihedral group D4 (8 elements:
4 rotations, 4 reflections). Only one chord per orbit is rasterised (~n^2/16
chords, first nail in [0, n/8], closed), and the pixel -> chords index is
stored for one octant of the image only. The other chords and pixels are
obtained through the group action, which also makes the rasterisation exactly
symmetric by construction.

Parallel update: S is stored orbit-major (slot = orbit * 8 + coset). A chord
and its mirror images share an orbit, so splitting the orbits into P
contiguous ranges splits the update into P parts that write disjoint, contiguous
ranges of S: no races, no false sharing. The index is stored part-major so
each thread streams through its own memory.
"""

import math
import time

import numba
import numpy as np
from numba import njit, prange

# Group elements g = 0..7: identity, rot 90, rot 180, rot 270,
# then reflections about the x axis, the diagonal, the y axis, the anti-diagonal.
INV = np.array([0, 3, 2, 1, 4, 5, 6, 7], dtype=np.int64)
EPS = 1e-6
WBITS = 12                        # quantised chord weights: w = q * WSCALE
WMAX = (1 << WBITS) - 1
WSCALE = 1.5 / WMAX               # weights are at most sqrt(2)
CBITS = 32 - 3 - WBITS            # index entry: orbit << 15 | coset << 12 | q


@njit(inline="always", cache=True)
def nail_map(g, j, n):
    """Image of nail j under group element g (nail j sits at angle 2*pi*j/n)."""
    j = np.int64(j)  # prange indices are unsigned in numba: -j would wrap
    q = n // 4
    if g == 0:
        r = j
    elif g == 1:
        r = j + q
    elif g == 2:
        r = j + 2 * q
    elif g == 3:
        r = j + 3 * q
    elif g == 4:
        r = -j
    elif g == 5:
        r = q - j
    elif g == 6:
        r = 2 * q - j
    else:
        r = 3 * q - j
    return (r + n) % n


@njit(inline="always", cache=True)
def pix_map(g, p, W):
    """Image of linear pixel index p = y * W + x under group element g."""
    p = np.int64(p)
    y = p // W
    x = p - y * W
    m = W - 1
    if g == 0:
        return p
    elif g == 1:
        x2 = m - y
        y2 = x
    elif g == 2:
        x2 = m - x
        y2 = m - y
    elif g == 3:
        x2 = y
        y2 = m - x
    elif g == 4:
        x2 = x
        y2 = m - y
    elif g == 5:
        x2 = y
        y2 = x
    elif g == 6:
        x2 = m - x
        y2 = y
    else:
        x2 = m - y
        y2 = m - x
    return y2 * W + x2


def _group_table():
    """MULT[g, h] = the element acting as g after h (checked on a small grid)."""
    W = 7
    act = [[pix_map.py_func(k, p, W) for p in range(W * W)] for k in range(8)]
    mult = np.empty((8, 8), np.int64)
    for g in range(8):
        for h in range(8):
            comp = [act[g][act[h][p]] for p in range(W * W)]
            mult[g, h] = act.index(comp)
    return mult


MULT = _group_table()


@njit(inline="always", cache=True)
def line_id(a, b, n):
    """Index of the unordered nail pair (a, b), a < b, in 0 .. n(n-1)/2 - 1."""
    a = np.int64(a)
    b = np.int64(b)
    return a * (2 * n - a - 1) // 2 + (b - a - 1)


@njit(inline="always", cache=True)
def pair_id(a, b, n):
    if a < b:
        return line_id(a, b, n)
    return line_id(b, a, n)


# ----------------------------------------------------------------------------
# Chord orbits
# ----------------------------------------------------------------------------

@njit(parallel=True, cache=True)
def _orbit_min(n):
    NL = n * (n - 1) // 2
    key = np.empty(NL, np.int64)
    hbest = np.empty(NL, np.int8)
    for a in prange(n):
        for b in range(a + 1, n):
            best = n * n
            bh = 0
            for g in range(8):
                a2 = nail_map(g, a, n)
                b2 = nail_map(g, b, n)
                if a2 > b2:
                    a2, b2 = b2, a2
                k = a2 * n + b2
                if k < best:
                    best = k
                    bh = g
            L = line_id(a, b, n)
            key[L] = best
            hbest[L] = bh
    return key, hbest


@njit(cache=True)
def _chord_tables(n, key, hbest):
    NL = key.shape[0]
    canon_of = np.full(NL, -1, np.int32)
    NC = 0
    for a in range(n):
        for b in range(a + 1, n):
            L = line_id(a, b, n)
            if key[L] == a * n + b:
                canon_of[L] = NC
                NC += 1
    ca = np.empty(NC, np.int32)
    cb = np.empty(NC, np.int32)
    stab = np.zeros(NC, np.uint8)
    for a in range(n):
        for b in range(a + 1, n):
            i = canon_of[line_id(a, b, n)]
            if i < 0:
                continue
            ca[i] = a
            cb[i] = b
            for g in range(8):
                a2 = nail_map(g, a, n)
                b2 = nail_map(g, b, n)
                if (a2 == a and b2 == b) or (a2 == b and b2 == a):
                    stab[i] |= np.uint8(1 << g)
    # g . C == h . C iff g is in the coset h . Stab(C); the coset's
    # representative is its smallest element: rep[8 C + h]
    rep = np.empty(NC * 8, np.uint8)
    for i in range(NC):
        for h in range(8):
            r = 8
            for s in range(8):
                if (stab[i] >> s) & 1:
                    r = min(r, MULT[h, s])
            rep[i * 8 + h] = r
    # every chord L = g_L . canon(L), with g_L a coset representative
    line_canon = np.empty(NL, np.int32)
    line_g = np.empty(NL, np.int8)
    for L in range(NL):
        k = key[L]
        C = canon_of[line_id(k // n, k % n, n)]
        line_canon[L] = C
        line_g[L] = rep[C * 8 + INV[hbest[L]]]
    return ca, cb, stab, rep, line_canon, line_g


# ----------------------------------------------------------------------------
# Rasterisation of the canonical chords
# ----------------------------------------------------------------------------

@njit(cache=True)
def _raster(x0, y0, x1, y1, W, aa, pix, wts):
    """One sample per column (or row) along the major axis, weight = path
    length per step, split linearly between the 2 nearest pixels if aa."""
    k = 0
    if abs(x1 - x0) >= abs(y1 - y0):
        if x0 > x1:
            x0, y0, x1, y1 = x1, y1, x0, y0
        slope = (y1 - y0) / (x1 - x0)
        step = math.sqrt(1.0 + slope * slope)
        for xi in range(int(math.ceil(x0)), int(math.floor(x1)) + 1):
            y = y0 + (xi - x0) * slope
            if aa:
                yi = int(math.floor(y))
                f = y - yi
                if 1.0 - f > EPS and 0 <= yi < W:
                    pix[k] = yi * W + xi
                    wts[k] = (1.0 - f) * step
                    k += 1
                if f > EPS and 0 <= yi + 1 < W:
                    pix[k] = (yi + 1) * W + xi
                    wts[k] = f * step
                    k += 1
            else:
                yi = min(max(int(math.floor(y + 0.5)), 0), W - 1)
                pix[k] = yi * W + xi
                wts[k] = step
                k += 1
    else:
        if y0 > y1:
            x0, y0, x1, y1 = x1, y1, x0, y0
        slope = (x1 - x0) / (y1 - y0)
        step = math.sqrt(1.0 + slope * slope)
        for yi in range(int(math.ceil(y0)), int(math.floor(y1)) + 1):
            x = x0 + (yi - y0) * slope
            if aa:
                xi = int(math.floor(x))
                f = x - xi
                if 1.0 - f > EPS and 0 <= xi < W:
                    pix[k] = yi * W + xi
                    wts[k] = (1.0 - f) * step
                    k += 1
                if f > EPS and 0 <= xi + 1 < W:
                    pix[k] = yi * W + xi + 1
                    wts[k] = f * step
                    k += 1
            else:
                xi = min(max(int(math.floor(x + 0.5)), 0), W - 1)
                pix[k] = yi * W + xi
                wts[k] = step
                k += 1
    return k


@njit(cache=True)
def _raster_canon(a, b, stab, nx, ny, W, aa, tp, tw, op, oq):
    """Rasterise a canonical chord, average it over its stabiliser (so the
    pixel set is exactly invariant under the symmetries that fix the chord),
    quantise the weights. Returns the number of pixels written to op / oq."""
    k = _raster(nx[a], ny[a], nx[b], ny[b], W, aa, tp, tw)
    m = k
    ns = 1
    for s in range(1, 8):
        if (stab >> s) & 1:
            ns += 1
            for i in range(k):
                tp[m] = pix_map(s, tp[i], W)
                tw[m] = tw[i]
                m += 1
    order = np.argsort(tp[:m]) if ns > 1 else np.arange(m)
    out = 0
    last = -1
    for i in order:
        if tp[i] == last:
            tw[op[out - 1]] += tw[i]       # op holds the index of the first copy
        else:
            op[out] = i
            last = tp[i]
            out += 1
    k = 0
    for o in range(out):
        i = op[o]
        q = int(tw[i] / ns / WSCALE + 0.5)
        if q > 0:
            op[k] = tp[i]
            oq[k] = min(q, WMAX)
            k += 1
    return k


@njit(parallel=True, cache=True)
def _raster_all(ca, cb, stab, nx, ny, W, aa):
    NC = ca.shape[0]
    cap = 8 * (W + 2)
    cnt = np.empty(NC, np.int64)
    for i in prange(NC):
        tp = np.empty(cap, np.int64)
        tw = np.empty(cap, np.float64)
        op = np.empty(cap, np.int64)
        oq = np.empty(cap, np.int64)
        cnt[i] = _raster_canon(ca[i], cb[i], stab[i], nx, ny, W, aa, tp, tw, op, oq)
    ptr = np.zeros(NC + 1, np.int64)
    ptr[1:] = np.cumsum(cnt)
    pix = np.empty(ptr[NC], np.int32)
    wq = np.empty(ptr[NC], np.uint16)
    length = np.empty(NC, np.float64)
    for i in prange(NC):
        tp = np.empty(cap, np.int64)
        tw = np.empty(cap, np.float64)
        op = np.empty(cap, np.int64)
        oq = np.empty(cap, np.int64)
        k = _raster_canon(ca[i], cb[i], stab[i], nx, ny, W, aa, tp, tw, op, oq)
        s = 0
        for j in range(k):
            pix[ptr[i] + j] = op[j]
            wq[ptr[i] + j] = oq[j]
            s += oq[j]
        length[i] = s * WSCALE
    return ptr, pix, wq, length


# ----------------------------------------------------------------------------
# Pixel orbits and the pixel -> chords index (one octant only)
# ----------------------------------------------------------------------------

@njit(cache=True)
def _pixel_tables(W):
    """pix_f[p]: index of the fundamental pixel p0 of p's orbit.
    pix_g[p]: a group element with p = g . p0 (0 iff p is fundamental).
    generic[p]: p has a trivial stabiliser (orbit of size 8)."""
    N = W * W
    fund = np.empty(N, np.int64)
    nf = 0
    for p in range(N):
        p0 = p
        for g in range(1, 8):
            q = pix_map(g, p, W)
            if q < p0:
                p0 = q
        if p0 == p:
            fund[nf] = p
            nf += 1
    # number the fundamental pixels in Z (Morton) order: pixels that are close
    # on the board get index buckets that are close in memory
    code = np.empty(nf, np.int64)
    for i in range(nf):
        y = fund[i] // W
        x = fund[i] - y * W
        c = 0
        for bit in range(16):
            c |= ((x >> bit) & 1) << (2 * bit)
            c |= ((y >> bit) & 1) << (2 * bit + 1)
        code[i] = c
    order = np.argsort(code)
    fund_id = np.full(N, -1, np.int32)
    for i in range(nf):
        fund_id[fund[order[i]]] = i
    pix_g = np.empty(N, np.int8)
    pix_f = np.empty(N, np.int32)
    generic = np.empty(N, np.bool_)
    for p in range(N):
        p0 = p
        for g in range(1, 8):
            q = pix_map(g, p, W)
            if q < p0:
                p0 = q
        gg = -1
        cnt = 0
        for g in range(8):
            if pix_map(g, p0, W) == p:
                if gg < 0:
                    gg = g
                cnt += 1
        pix_g[p] = gg
        pix_f[p] = fund_id[p0]
        generic[p] = cnt == 1
    return pix_g, pix_f, generic, nf


@njit(cache=True)
def _inverted_pass(fill, n, W, ca, cb, cptr, cpix, cwq, line_g, pix_g, pix_f,
                   generic, counts, cursor, ent):
    """Every incidence (chord L, fundamental pixel p0) is visited exactly once:
    from canonical chord C = canon(L) and its pixel q = g_L^-1 . p0.
    It is stored as the entry C << 15 | g_L << 12 | weight."""
    rep = np.empty(8, np.bool_)
    for C in range(ca.shape[0]):
        a = ca[C]
        b = cb[C]
        for g in range(8):
            L = pair_id(nail_map(g, a, n), nail_map(g, b, n), n)
            rep[g] = line_g[L] == g
        for e in range(cptr[C], cptr[C + 1]):
            q = cpix[e]
            f = pix_f[q]
            if generic[q]:
                h = INV[pix_g[q]]
                if rep[h]:
                    if fill:
                        ent[cursor[f]] = (C << (3 + WBITS)) | (h << WBITS) | cwq[e]
                        cursor[f] += 1
                    else:
                        counts[f] += 1
            else:
                for g in range(8):
                    if rep[g] and pix_g[pix_map(g, q, W)] == 0:
                        if fill:
                            ent[cursor[f]] = (C << (3 + WBITS)) | (g << WBITS) | cwq[e]
                            cursor[f] += 1
                        else:
                            counts[f] += 1


@njit(parallel=True, cache=True)
def _sort_and_split(inv_ptr, ent, cbound):
    """Sort each pixel's entries (hence by orbit) and count them per part."""
    nf = inv_ptr.shape[0] - 1
    P = cbound.shape[0] - 1
    counts = np.zeros((P, nf), np.int64)
    for f in prange(nf):
        s = inv_ptr[f]
        e = inv_ptr[f + 1]
        ent[s:e] = np.sort(ent[s:e])
        j = 0
        for t in range(s, e):
            C = ent[t] >> (3 + WBITS)
            while C >= cbound[j + 1]:
                j += 1
            counts[j, f] += 1
    return counts


@njit(parallel=True, cache=True)
def _to_part_major(inv_ptr, ent, ptr2, data):
    P = ptr2.shape[0]
    for f in prange(inv_ptr.shape[0] - 1):
        t = inv_ptr[f]
        for j in range(P):
            for o in range(ptr2[j, f], ptr2[j, f + 1]):
                data[o] = ent[t]
                t += 1


def _build_inverted(n, W, ca, cb, cptr, cpix, cwq, line_g, pix_g, pix_f,
                    generic, nf, cbound):
    counts = np.zeros(nf, np.int64)
    dummy = np.empty(0, np.uint32)
    _inverted_pass(False, n, W, ca, cb, cptr, cpix, cwq, line_g, pix_g, pix_f,
                   generic, counts, counts, dummy)
    inv_ptr = np.zeros(nf + 1, np.int64)
    inv_ptr[1:] = np.cumsum(counts)
    ent = np.empty(inv_ptr[-1], np.uint32)
    _inverted_pass(True, n, W, ca, cb, cptr, cpix, cwq, line_g, pix_g, pix_f,
                   generic, counts, inv_ptr[:-1].copy(), ent)
    pcounts = _sort_and_split(inv_ptr, ent, cbound)
    P = pcounts.shape[0]
    starts = np.concatenate(([0], np.cumsum(pcounts.ravel())))
    ptr2 = starts[np.arange(P)[:, None] * nf + np.arange(nf + 1)[None, :]]
    data = np.empty_like(ent)
    _to_part_major(inv_ptr, ent, ptr2, data)
    return ptr2, data


# ----------------------------------------------------------------------------
# Scores and the greedy loop
# ----------------------------------------------------------------------------

@njit(parallel=True, cache=True)
def line_sums(r, W, line_canon, line_g, cptr, cpix, cwq):
    """S[L] = sum_p w(p, L) r(p) for every chord (the nail-pair Radon transform)."""
    NL = line_canon.shape[0]
    S = np.empty(NL, np.float64)
    for L in prange(NL):
        C = line_canon[L]
        g = line_g[L]
        acc = 0.0
        for e in range(cptr[C], cptr[C + 1]):
            acc += cwq[e] * r[pix_map(g, cpix[e], W)]
        S[L] = acc * WSCALE
    return S


@njit(parallel=True, cache=True)
def greedy_inverted(S, line_slot, inv_len, r, x, n, W, start, min_dist, max_lines,
                    line_canon, line_g, cptr, cpix, cwq, rep, pix_g, pix_f,
                    ptr2, data):
    """Greedy walk with incremental sinogram updates through the pixel index.
    S is orbit-major: chord L lives at S[line_slot[L]].
    Updates S and r in place; returns the nail sequence."""
    P = ptr2.shape[0]
    cap = 0
    for C in range(cptr.shape[0] - 1):
        cap = max(cap, cptr[C + 1] - cptr[C])
    d_f = np.empty(cap, np.int64)     # fundamental pixel of each drawn pixel
    d_g = np.empty(cap, np.int64)     # its symmetry: pixel = g . fundamental
    d_w = np.empty(cap, np.float64)   # x * w(p, L) * WSCALE
    touch = np.zeros(P, np.int64)     # keeps the prefetch loads alive
    seq = np.empty(max_lines + 1, np.int32)
    seq[0] = start
    c = start
    k = 0
    thr = 0.5 * x
    cmask = (1 << WBITS) - 1
    while k < max_lines:
        best = -1
        bs = thr
        for b in range(n):
            d = abs(b - c)
            if n - d < d:
                d = n - d
            if d < min_dist:
                continue
            L = pair_id(c, b, n)
            s = S[line_slot[L]] * inv_len[L]
            if s > bs:
                bs = s
                best = b
        if best < 0:
            break
        L = pair_id(c, best, n)
        C = line_canon[L]
        g = line_g[L]
        m = 0
        for e in range(cptr[C], cptr[C + 1]):
            p = pix_map(g, cpix[e], W)
            xw = x * WSCALE * cwq[e]
            r[p] -= xw
            d_f[m] = pix_f[p]
            d_g[m] = pix_g[p]
            d_w[m] = xw * WSCALE
            m += 1
        for j in prange(P):
            # Touch every cache line of this part's slices first: independent
            # loads, so the core overlaps the DRAM misses instead of paying
            # them one by one at the start of each slice in the update pass.
            acc = 0
            for i in range(m):
                f = d_f[i]
                for t in range(ptr2[j, f], ptr2[j, f + 1], 16):
                    acc += data[t]
            touch[j] = acc
            for i in range(m):
                f = d_f[i]
                gp = d_g[i]
                xw = d_w[i]
                for t in range(ptr2[j, f], ptr2[j, f + 1]):
                    e = np.int64(data[t])
                    C2 = e >> (3 + WBITS)
                    h = MULT[gp, (e >> WBITS) & 7]
                    S[C2 * 8 + rep[C2 * 8 + h]] -= xw * (e & cmask)
        k += 1
        seq[k] = best
        c = best
    return seq[:k + 1]


@njit(parallel=True, cache=True)
def greedy_rescore(r, inv_len, x, n, W, start, min_dist, max_lines,
                   line_canon, line_g, cptr, cpix, cwq):
    """Baseline: rescore the n-1 chords of the current nail from the residual
    at every step (parallel over candidates). Updates r in place."""
    seq = np.empty(max_lines + 1, np.int32)
    seq[0] = start
    scores = np.empty(n, np.float64)
    c = start
    k = 0
    thr = 0.5 * x
    while k < max_lines:
        for b in prange(n):
            d = abs(b - c)
            if n - d < d:
                d = n - d
            if d < min_dist:
                scores[b] = -np.inf
                continue
            L = pair_id(c, b, n)
            C = line_canon[L]
            g = line_g[L]
            acc = 0.0
            for e in range(cptr[C], cptr[C + 1]):
                acc += cwq[e] * r[pix_map(g, cpix[e], W)]
            scores[b] = acc * WSCALE * inv_len[L]
        best = np.argmax(scores)
        if not scores[best] > thr:
            break
        L = pair_id(c, best, n)
        C = line_canon[L]
        g = line_g[L]
        for e in range(cptr[C], cptr[C + 1]):
            r[pix_map(g, cpix[e], W)] -= x * WSCALE * cwq[e]
        k += 1
        seq[k] = best
        c = best
    return seq[:k + 1]


# ----------------------------------------------------------------------------
# Python API
# ----------------------------------------------------------------------------

class Board:
    """Everything that depends only on (n, W): chords, rasterisation, indexes.
    Build once and reuse for every image of that size."""

    def __init__(self, n, W, aa=True, parts=None, index=True):
        """parts: number of race-free parts of the sinogram update
        (default: one per numba thread). index=False skips the pixel -> chords
        index (only the "rescore" method and the GPU need no index)."""
        if n % 8:
            raise ValueError("n must be divisible by 8 for the D4 symmetry")
        parts = parts or numba.get_num_threads()
        self.n, self.W, self.aa, self.parts = n, W, aa, parts
        self.timings = {}
        t = time.perf_counter()
        c = (W - 1) / 2.0
        ang = 2.0 * np.pi * np.arange(n) / n
        self.nx = c + c * np.cos(ang)
        self.ny = c + c * np.sin(ang)
        key, hbest = _orbit_min(n)
        (self.ca, self.cb, self.stab, self.rep, self.line_canon,
         self.line_g) = _chord_tables(n, key, hbest)
        if len(self.ca) >= 1 << CBITS:
            raise ValueError("too many nails for the 32-bit index entries")
        self.line_slot = self.line_canon.astype(np.int64) * 8 + self.line_g
        self.timings["chord orbits"] = time.perf_counter() - t

        t = time.perf_counter()
        self.cptr, self.cpix, self.cwq, length = _raster_all(
            self.ca, self.cb, self.stab, self.nx, self.ny, W, aa)
        self.inv_len = (1.0 / length)[self.line_canon]
        self.timings["rasterise canonical chords"] = time.perf_counter() - t

        self.ptr2 = self.data = self.pix_g = self.pix_f = self.generic = None
        if not index:
            return
        t = time.perf_counter()
        self.pix_g, self.pix_f, self.generic, self.nf = _pixel_tables(W)
        self.timings["pixel orbits"] = time.perf_counter() - t

        t = time.perf_counter()
        # P contiguous orbit ranges with about the same number of incidences
        orbit_size = 8 // np.array([bin(s).count("1") for s in range(256)])[self.stab]
        work = np.cumsum(orbit_size * np.diff(self.cptr))
        self.cbound = np.searchsorted(work, work[-1] * np.arange(parts + 1) / parts)
        self.cbound[0], self.cbound[-1] = 0, len(self.ca)
        self.ptr2, self.data = _build_inverted(
            n, W, self.ca, self.cb, self.cptr, self.cpix, self.cwq, self.line_g,
            self.pix_g, self.pix_f, self.generic, self.nf, self.cbound)
        self.timings["pixel -> chords index"] = time.perf_counter() - t

    @property
    def n_lines(self):
        return self.line_canon.shape[0]

    def nbytes(self):
        arrs = [self.cptr, self.cpix, self.cwq, self.ptr2, self.data, self.rep,
                self.line_slot, self.line_canon, self.line_g, self.inv_len,
                self.pix_g, self.pix_f, self.generic]
        return sum(a.nbytes for a in arrs if a is not None)

    def chord_pixels(self, a, b):
        """(pixel indices, weights) of the chord between nails a and b."""
        L = pair_id(a, b, self.n)
        C, g = self.line_canon[L], self.line_g[L]
        s, e = self.cptr[C], self.cptr[C + 1]
        pix = np.array([pix_map(g, int(p), self.W) for p in self.cpix[s:e]])
        return pix, self.cwq[s:e] * WSCALE

    def sums(self, r):
        return line_sums(r, self.W, self.line_canon, self.line_g,
                         self.cptr, self.cpix, self.cwq)

    def generate(self, target, x=0.1, min_dist=20, max_lines=30000, start=0,
                 method="inverted"):
        """Run the greedy. target: W x W darkness in [0, 1].
        Returns (nail sequence, residual, timings)."""
        r = np.ascontiguousarray(target, dtype=np.float64).ravel().copy()
        timings = {}
        if method == "inverted":
            if self.data is None:
                raise ValueError("this board was built with index=False")
            t = time.perf_counter()
            S = np.zeros(len(self.ca) * 8)
            S[self.line_slot] = self.sums(r)
            timings["radon"] = time.perf_counter() - t
            t = time.perf_counter()
            seq = greedy_inverted(
                S, self.line_slot, self.inv_len, r, x, self.n, self.W, start,
                min_dist, max_lines, self.line_canon, self.line_g, self.cptr,
                self.cpix, self.cwq, self.rep, self.pix_g, self.pix_f,
                self.ptr2, self.data)
            timings["greedy"] = time.perf_counter() - t
            self.last_S = S[self.line_slot]
        elif method == "rescore":
            t = time.perf_counter()
            seq = greedy_rescore(
                r, self.inv_len, x, self.n, self.W, start, min_dist, max_lines,
                self.line_canon, self.line_g, self.cptr, self.cpix, self.cwq)
            timings["greedy"] = time.perf_counter() - t
        else:
            raise ValueError(method)
        return seq, r.reshape(self.W, self.W), timings


def load_target(path, W=None):
    """Centre square crop, greyscale, darkness = 1 - grey/255."""
    from PIL import Image
    im = Image.open(path).convert("L")
    w, h = im.size
    m = min(w, h)
    im = im.crop(((w - m) // 2, (h - m) // 2, (w - m) // 2 + m, (h - m) // 2 + m))
    if W is not None and W != m:
        im = im.resize((W, W), Image.LANCZOS)
    return 1.0 - np.asarray(im, dtype=np.float64) / 255.0


def render(target, residual):
    """Linear-model rendering: white board darkened by the drawn threads."""
    W = target.shape[0]
    img = 1.0 - np.clip(target - residual, 0.0, 1.0)
    yy, xx = np.mgrid[:W, :W]
    c = (W - 1) / 2.0
    img[(xx - c) ** 2 + (yy - c) ** 2 > (c + 0.5) ** 2] = 1.0
    return (img * 255 + 0.5).astype(np.uint8)


def main():
    import argparse
    from PIL import Image
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("image")
    ap.add_argument("-n", "--nails", type=int, default=800)
    ap.add_argument("-x", "--strength", type=float, default=0.1)
    ap.add_argument("--min-dist", type=int, default=20)
    ap.add_argument("--max-lines", type=int, default=30000)
    ap.add_argument("--size", type=int, default=None,
                    help="working resolution (default: shorter image side)")
    ap.add_argument("-o", "--out", default=None, help="output PNG")
    a = ap.parse_args()
    target = load_target(a.image, a.size)
    t = time.perf_counter()
    board = Board(a.nails, target.shape[0])
    print(f"board: {time.perf_counter() - t:.2f}s")
    seq, r, tm = board.generate(target, a.strength, a.min_dist, a.max_lines)
    print(f"{len(seq) - 1} lines, radon {tm['radon']:.2f}s, greedy {tm['greedy']:.2f}s")
    out = a.out or a.image.rsplit(".", 1)[0] + "_strings.png"
    Image.fromarray(render(target, r)).save(out)
    np.savetxt(out.rsplit(".", 1)[0] + "_nails.txt", seq, fmt="%d")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
