"""Greedy string art on the Apple GPU (Metal), same algorithm as stringart.py.

The CPU version keeps the whole sinogram up to date through the pixel ->
chords index (a scatter). On the GPU we rescore instead: every step scores the
~n candidate chords of the current nail directly from the residual image
(~1M independent multiply-adds: a gather, no write conflicts, no index), then
one threadgroup picks the best chord and subtracts it from the residual.

The whole walk stays on the GPU: the current nail, the step counter and the
"done" flag live in GPU memory, so the CPU only enqueues batches of identical
dispatches (2 per step) and never waits for a step's result. It checks the
done flag between batches; dispatches enqueued after the walk ended return
immediately.

Memory traffic is what limits a step, so:
  * chords are the canonical, symmetry-reduced lists of stringart.Board (the
    same quantised weights), mapped through the D4 symmetry on the fly;
  * they are stored compactly: one 32-bit word per raster step holds the
    minor coordinate, the 12-bit weight of the first pixel and the deviation
    of the second weight from the chord's per-step total (2 bytes per pixel
    instead of 6). The few chords averaged over a symmetry keep explicit lists;
  * the residual is stored in 8x8 tiles, so chords at any angle read few
    cache lines.

Colour mode (generate_color, model in stringart_color.py): up to 8 threads,
each with its own nail. Besides the C, M, Y planes the residual keeps one
plane per thread: its projection sum_ch v_ch r_ch, the only thing its scores
need. So a score reads one plane whatever the thread's colour, as in grey
(a step reads about the whole image: its cost follows the bytes read), and
drawing a chord updates the channels and the projections it changes. Each
step scores the chords of the thread that moved, from its new nail. The
other threads' cached scores of the chords passing within 2 px of the chord
just drawn (no shared pixel means an unchanged score) can only have gone
down: they are flagged stale and kept as upper bounds. One threadgroup then
picks the best (thread, chord) over all threads by squared-error drop,
rescoring a stale best and looking again until the best is fresh (lazy
greedy: a fresh best is the true best), draws it and moves the thread.

Live mode (stringart_live.py) compiles the same source with LIVE defined:
score / cselect add a bonus to the chords drawn in the previous frame (bit
sets) and select / cselect record every chord they draw.

Arithmetic is float32 (Metal has no float64): scores agree with the CPU to
~1e-7, so exact near-ties can resolve differently and the nail sequences can
diverge after a while. test_gpu.py and test_color.py replay every GPU step
in float64 and check it picked a best chord.
"""

import math
import struct
import time
from collections import deque

import Metal
import numpy as np
from numba import njit

from stringart import WSCALE, Board
from stringart_color import MAX_THREADS, default_palette, default_starts, palette_arrays

SRC = r"""
#include <metal_stdlib>
using namespace metal;

// LIVE (stringart_live.py, compiled with #define LIVE 1): a chord drawn in the
// previous frame (bit set `prev`) scores `bonus` more, and every chord drawn is
// recorded in the bit set `cur` (bit = pair_id).
#ifndef LIVE
#define LIVE 0
#endif

struct Params { int n; int W; int min_dist; int max_lines; float thr; float xw; int TW; };

static inline uint pair_id(int a, int b, int n) {
    if (a > b) { int t = a; a = b; b = t; }
    return uint(a * (2 * n - a - 1) / 2 + (b - a - 1));
}

// D4 element g acting on a pixel (x, y): optional x/y swap, then flips.
struct Sym { bool swap, fx, fy; };
static inline Sym sym(uint g) {
    // g:     0  1  2  3  4  5  6  7
    // swap:  .  s  .  s  .  s  .  s
    // fx:    .  f  f  .  .  .  f  f
    // fy:    .  .  f  f  f  .  .  f
    return Sym{ (g & 1u) != 0, ((0xC6u >> g) & 1u) != 0, ((0x9Cu >> g) & 1u) != 0 };
}
// image of canonical pixel (x, y) under s, as an index into the tiled residual
template <typename PT>
static inline uint pix(Sym s, int x, int y, constant PT& P) {
    int m = P.W - 1;
    int u = s.swap ? y : x, w = s.swap ? x : y;
    u = s.fx ? m - u : u;
    w = s.fy ? m - w : w;
    return uint((((w >> 3) * P.TW + (u >> 3)) << 6) | ((w & 7) << 3) | (u & 7));
}

// Chord header: x = offset, y = i0 | steps << 11 | ymajor << 22 | explicit << 23,
// z = per-step weight total Q (or entry count if explicit), w = 1 / sum(q) as float bits.
// Compact word: minor | q_lo << 11 | code << 23; q_hi = 0 if code == 511 else Q - q_lo + code - 256.
#define DECODE(h, j, w)                                                     \
    int mn = int(w & 0x7FFu), ql = int((w >> 11) & 0xFFFu), code = int(w >> 23); \
    int qh = code == 511 ? 0 : int(h.z) - ql + code - 256;                  \
    int mj = int(h.y & 0x7FFu) + j;

// One threadgroup per candidate nail b: score of chord (c, b) = mean residual.
kernel void score(device const uint4*  hdr      [[buffer(0)]],
                  device const uint*   words    [[buffer(1)]],
                  device const uint*   xpix     [[buffer(2)]],
                  device const uint*   lineinfo [[buffer(3)]],
                  device const ushort* xq       [[buffer(4)]],
                  device const float*  r        [[buffer(5)]],
                  device float*        scores   [[buffer(6)]],
                  device const int*    state    [[buffer(7)]],
                  constant Params&     P        [[buffer(9)]],
#if LIVE
                  device const uint*   prev     [[buffer(12)]],
                  constant float&      bonus    [[buffer(14)]],
#endif
                  uint b    [[threadgroup_position_in_grid]],
                  uint tid  [[thread_position_in_threadgroup]],
                  uint tsz  [[threads_per_threadgroup]],
                  uint lane [[thread_index_in_simdgroup]],
                  uint sg   [[simdgroup_index_in_threadgroup]],
                  uint nsg  [[simdgroups_per_threadgroup]])
{
    if (state[2] != 0) return;
    int c = state[0];
    int d = abs(int(b) - c);
    d = min(d, P.n - d);
    if (d < P.min_dist) {
        if (tid == 0) scores[b] = -INFINITY;
        return;
    }
    uint pid = pair_id(c, int(b), P.n);
    uint info = lineinfo[pid];
    uint4 h = hdr[info >> 3];
    Sym s = sym(info & 7u);
    float acc = 0.0f;
    if ((h.y >> 23) & 1u) {
        for (uint e = h.x + tid; e < h.x + h.z; e += tsz) {
            uint v = xpix[e];
            acc += float(xq[e]) * r[pix(s, int(v & 0xFFFFu), int(v >> 16), P)];
        }
    } else {
        s.swap = s.swap != (((h.y >> 22) & 1u) != 0);   // (major, minor) -> (x, y)
        int steps = int((h.y >> 11) & 0x7FFu);
        for (int j = int(tid); j < steps; j += int(tsz)) {
            uint w = words[h.x + uint(j)];
            DECODE(h, j, w)
            acc += float(ql) * r[pix(s, mj, mn, P)]
                 + float(qh) * r[pix(s, mj, min(mn + 1, P.W - 1), P)];
        }
    }
    acc = simd_sum(acc);
    threadgroup float part[32];
    if (lane == 0) part[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        acc = simd_sum(lane < nsg ? part[lane] : 0.0f);
        if (lane == 0) {
            acc *= as_type<float>(h.w);
#if LIVE
            if ((prev[pid >> 5] >> (pid & 31u)) & 1u) acc += bonus;
#endif
            scores[b] = acc;
        }
    }
}

// One threadgroup: argmax (ties -> smallest nail, as the CPU scan), stop test,
// subtract the chosen chord from the residual, advance the walk.
kernel void select(device const uint4*  hdr      [[buffer(0)]],
                   device const uint*   words    [[buffer(1)]],
                   device const uint*   xpix     [[buffer(2)]],
                   device const uint*   lineinfo [[buffer(3)]],
                   device const ushort* xq       [[buffer(4)]],
                   device float*        r        [[buffer(5)]],
                   device const float*  scores   [[buffer(6)]],
                   device int*          state    [[buffer(7)]],
                   device int*          seq      [[buffer(8)]],
                   constant Params&     P        [[buffer(9)]],
#if LIVE
                   device uint*         cur      [[buffer(13)]],
#endif
                   uint tid  [[thread_position_in_threadgroup]],
                   uint tsz  [[threads_per_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]],
                   uint sg   [[simdgroup_index_in_threadgroup]],
                   uint nsg  [[simdgroups_per_threadgroup]])
{
    if (state[2] != 0) return;
    int c = state[0], k = state[1];
    float bs = -INFINITY;
    int bb = 0x7fffffff;
    for (int b = int(tid); b < P.n; b += int(tsz)) {
        float v = scores[b];
        if (v > bs) { bs = v; bb = b; }
    }
    threadgroup float ts[32];
    threadgroup int tb[32];
    float m = simd_max(bs);
    int mb = simd_min(bs == m ? bb : 0x7fffffff);
    if (lane == 0) { ts[sg] = m; tb[sg] = mb; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float v = lane < nsg ? ts[lane] : -INFINITY;
        int vb = lane < nsg ? tb[lane] : 0x7fffffff;
        float m2 = simd_max(v);
        int mb2 = simd_min(v == m2 ? vb : 0x7fffffff);
        if (lane == 0) { ts[0] = m2; tb[0] = mb2; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float best_s = ts[0];
    int best = tb[0];
    if (!(best_s > P.thr) || k >= P.max_lines) {
        if (tid == 0) state[2] = 1;
        return;
    }
    // the pixels of a chord are distinct, so these updates do not race
    uint pid = pair_id(c, best, P.n);
    uint info = lineinfo[pid];
    uint4 h = hdr[info >> 3];
    Sym s = sym(info & 7u);
    if ((h.y >> 23) & 1u) {
        for (uint e = h.x + tid; e < h.x + h.z; e += tsz) {
            uint v = xpix[e];
            r[pix(s, int(v & 0xFFFFu), int(v >> 16), P)] -= P.xw * float(xq[e]);
        }
    } else {
        s.swap = s.swap != (((h.y >> 22) & 1u) != 0);
        int steps = int((h.y >> 11) & 0x7FFu);
        for (int j = int(tid); j < steps; j += int(tsz)) {
            uint w = words[h.x + uint(j)];
            DECODE(h, j, w)
            if (ql != 0) r[pix(s, mj, mn, P)] -= P.xw * float(ql);
            if (qh != 0) r[pix(s, mj, mn + 1, P)] -= P.xw * float(qh);
        }
    }
    if (tid == 0) {
#if LIVE
        cur[pid >> 5] |= 1u << (pid & 31u);
#endif
        seq[k + 1] = best;
        state[0] = best;
        state[1] = k + 1;
    }
}

// ---------------------------------------------------------------------------
// Colour mode (see stringart_color.py): T <= 8 threads, each with its own nail.
// Residual planes, tiled like the grey one, WW floats each: 0-2 the C, M, Y
// channels, then for each thread t its projection P_t = sum_ch v_t,ch r_ch.
// Thread t's score of a chord is the mean of P_t along it, so a score reads
// one plane whatever the thread's colour (a step reads about the whole
// image, and its cost follows the bytes read). Drawing a chord of thread u
// subtracts x_u v_u w from the channels and x_u (v_t . v_u) w from every
// projection it changes.
//
// Lazy scores: effects are >= 0, so another thread's chord can only lower
// thread t's scores. The cached score of a chord passing near it becomes an
// upper bound, flagged stale. cselect takes the best cached move; if it is
// stale it rescores it and looks again. A fresh best is the true best: every
// other true score is at most its cached one.
// ---------------------------------------------------------------------------
struct CParams { int n; int W; int min_dist; int max_lines; int TW; int T; int WW; };
// v.xyz: how much the thread changes each channel, v.w = x |v|^2;
// xw.xyz = x v WSCALE (channel decrement per unit of quantised weight), xw.w = x
struct CThread { float4 v; float4 xw; };
// state: [0] step, [1] done, [2], [3] nails of the last chord drawn,
// [ST_NAIL + t] nail of thread t, [ST_DIRTY + t] FULL if thread t moved (all
// its scores to compute), else 0
#define ST_NAIL 4
#define ST_DIRTY 12
#define FULL 8u
// A chord's pixel centres lie within 1 px of its segment, so two chords
// further apart than 2 px share no pixel; NEAR adds a margin for rounding.
#define NEAR 2.5f

static inline float seg_point(float2 p, float2 a, float2 b) {
    float2 ab = b - a;
    float u = clamp(dot(p - a, ab) / dot(ab, ab), 0.0f, 1.0f);
    return length(p - (a + u * ab));
}
static inline float cross2(float2 a, float2 b) { return a.x * b.y - a.y * b.x; }
static inline float seg_seg(float2 a, float2 b, float2 c, float2 d) {
    float d1 = cross2(b - a, c - a), d2 = cross2(b - a, d - a);
    float d3 = cross2(d - c, a - c), d4 = cross2(d - c, b - c);
    if (((d1 > 0) != (d2 > 0)) && ((d3 > 0) != (d4 > 0))) return 0.0f;
    return min(min(seg_point(a, c, d), seg_point(b, c, d)),
               min(seg_point(c, a, b), seg_point(d, a, b)));
}

// Sum of plane rp along chord (c, b) times 1 / len, over the threads of the
// calling group (each gets its own partial: reduce afterwards).
static inline float chord_part(device const uint4* hdr, device const uint* words,
                               device const uint* xpix, device const uint* lineinfo,
                               device const ushort* xq, device const float* rp,
                               int c, int b, constant CParams& P, uint tid, uint tsz,
                               thread float& inv)
{
    uint info = lineinfo[pair_id(c, b, P.n)];
    uint4 h = hdr[info >> 3];
    Sym s = sym(info & 7u);
    inv = as_type<float>(h.w);
    float acc = 0.0f;
    if ((h.y >> 23) & 1u) {
        for (uint e = h.x + tid; e < h.x + h.z; e += tsz) {
            uint v = xpix[e];
            acc += float(xq[e]) * rp[pix(s, int(v & 0xFFFFu), int(v >> 16), P)];
        }
    } else {
        s.swap = s.swap != (((h.y >> 22) & 1u) != 0);
        int steps = int((h.y >> 11) & 0x7FFu);
        for (int j = int(tid); j < steps; j += int(tsz)) {
            uint w = words[h.x + uint(j)];
            DECODE(h, j, w)
            acc += float(ql) * rp[pix(s, mj, mn, P)]
                 + float(qh) * rp[pix(s, mj, min(mn + 1, P.W - 1), P)];
        }
    }
    return acc;
}

// Threadgroup b: for every thread t that moved (all of them at the first
// step, then one), the mean of P_t along the chord (nail of t, b)
// -> part[t * n + b], fresh.
kernel void cscore(device const uint4*  hdr      [[buffer(0)]],
                   device const uint*   words    [[buffer(1)]],
                   device const uint*   xpix     [[buffer(2)]],
                   device const uint*   lineinfo [[buffer(3)]],
                   device const ushort* xq       [[buffer(4)]],
                   device const float*  r        [[buffer(5)]],
                   device float*        part     [[buffer(6)]],
                   device const int*    state    [[buffer(7)]],
                   constant CParams&    P        [[buffer(9)]],
                   device uchar*        stale    [[buffer(19)]],
                   uint b    [[threadgroup_position_in_grid]],
                   uint tid  [[thread_position_in_threadgroup]],
                   uint tsz  [[threads_per_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]],
                   uint sg   [[simdgroup_index_in_threadgroup]],
                   uint nsg  [[simdgroups_per_threadgroup]])
{
    if (state[1] != 0) return;
    threadgroup float tp[32];
    for (int t = 0; t < P.T; t++) {
        if ((uint(state[ST_DIRTY + t]) & FULL) == 0) continue;
        int c = state[ST_NAIL + t];
        int d = abs(int(b) - c);
        d = min(d, P.n - d);
        if (d < P.min_dist) continue;
        float inv;
        float acc = chord_part(hdr, words, xpix, lineinfo, xq, r + uint(3 + t) * uint(P.WW),
                               c, int(b), P, tid, tsz, inv);
        acc = simd_sum(acc);
        if (lane == 0) tp[sg] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            acc = simd_sum(lane < nsg ? tp[lane] : 0.0f);
            if (lane == 0) {
                uint i = uint(t) * uint(P.n) + b;
                part[i] = acc * inv;
                stale[i] = 0;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// One threadgroup: best (thread, nail) over all threads by squared-error drop
// per unit length G = x (2 mean(P_t) - x |v|^2) (ties -> lowest thread, then
// lowest nail; stale scores rescored first, see above), stop test G > 0, draw
// the chord, move the thread, flag the scores it made stale.
kernel void cselect(device const uint4*  hdr      [[buffer(0)]],
                    device const uint*   words    [[buffer(1)]],
                    device const uint*   xpix     [[buffer(2)]],
                    device const uint*   lineinfo [[buffer(3)]],
                    device const ushort* xq       [[buffer(4)]],
                    device float*        r        [[buffer(5)]],
                    device float*        part     [[buffer(6)]],
                    device int*          state    [[buffer(7)]],
                    device int*          seq      [[buffer(8)]],
                    constant CParams&    P        [[buffer(9)]],
                    constant CThread*    pal      [[buffer(10)]],
                    device const float2* nailxy   [[buffer(11)]],
#if LIVE
                    device const uint*   prev     [[buffer(12)]],   // T bit sets of NW words
                    device uint*         cur      [[buffer(13)]],
                    constant float&      bonus    [[buffer(14)]],
#endif
                    device uchar*        stale    [[buffer(19)]],
                    uint tid  [[thread_position_in_threadgroup]],
                    uint tsz  [[threads_per_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]],
                    uint sg   [[simdgroup_index_in_threadgroup]],
                    uint nsg  [[simdgroups_per_threadgroup]])
{
    if (state[1] != 0) return;
    int k = state[0];
    int N = P.T * P.n;
#if LIVE
    uint NW = (uint(P.n) * uint(P.n - 1) / 2u + 31u) >> 5;
#endif
    threadgroup float ts[32];
    threadgroup int tb[32];
    threadgroup float dt[8];           // projection decrements of the chord drawn
    float best_s;
    int bi;
    while (true) {
        float bs = -INFINITY;
        int bj = 0x7fffffff;
        for (int i = int(tid); i < N; i += int(tsz)) {
            int t = i / P.n, b = i - t * P.n;
            int c = state[ST_NAIL + t];
            int d = abs(b - c);
            d = min(d, P.n - d);
            if (d < P.min_dist) continue;
            float G = pal[t].xw.w * (2.0f * part[i] - pal[t].v.w);
#if LIVE
            uint pid = pair_id(c, b, P.n);   // a bonus on the mean: G + 2 x |v|^2 bonus
            if ((prev[uint(t) * NW + (pid >> 5)] >> (pid & 31u)) & 1u) G += 2.0f * pal[t].v.w * bonus;
#endif
            if (G > bs) { bs = G; bj = i; }
        }
        float mx = simd_max(bs);
        int mi = simd_min(bs == mx ? bj : 0x7fffffff);
        if (lane == 0) { ts[sg] = mx; tb[sg] = mi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            float v = lane < nsg ? ts[lane] : -INFINITY;
            int vi = lane < nsg ? tb[lane] : 0x7fffffff;
            float m2 = simd_max(v);
            int mi2 = simd_min(v == m2 ? vi : 0x7fffffff);
            if (lane == 0) { ts[0] = m2; tb[0] = mi2; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        best_s = ts[0];
        bi = tb[0];
        // a bound <= 0 means no gain anywhere; a fresh best is the true best
        if (!(best_s > 0.0f) || !stale[bi]) break;
        int t = bi / P.n, b = bi - t * P.n;
        float inv;
        float acc = chord_part(hdr, words, xpix, lineinfo, xq, r + uint(3 + t) * uint(P.WW),
                               state[ST_NAIL + t], b, P, tid, tsz, inv);
        acc = simd_sum(acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);   // ts is read above
        if (lane == 0) ts[sg] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float a = 0.0f;
            for (uint g = 0; g < nsg; g++) a += ts[g];
            part[bi] = a * inv;
            stale[bi] = 0;
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }
    if (!(best_s > 0.0f) || k >= P.max_lines) {
        if (tid == 0) state[1] = 1;
        return;
    }
    int t = bi / P.n, bb = bi - t * P.n, c = state[ST_NAIL + t];
    float3 dw = pal[t].xw.xyz;
    if (int(tid) < P.T) dt[tid] = dot(pal[tid].v.xyz, dw);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint pid = pair_id(c, bb, P.n);
    uint info = lineinfo[pid];
    uint4 h = hdr[info >> 3];
    Sym s = sym(info & 7u);
    uint WW = uint(P.WW);
    // the pixels of a chord are distinct, so these updates do not race
    if ((h.y >> 23) & 1u) {
        for (uint e = h.x + tid; e < h.x + h.z; e += tsz) {
            uint v = xpix[e];
            uint i = pix(s, int(v & 0xFFFFu), int(v >> 16), P);
            float q = float(xq[e]);
            for (int ch = 0; ch < 3; ch++)
                if (dw[ch] != 0.0f) r[uint(ch) * WW + i] -= dw[ch] * q;
            for (int u = 0; u < P.T; u++)
                if (dt[u] != 0.0f) r[uint(3 + u) * WW + i] -= dt[u] * q;
        }
    } else {
        s.swap = s.swap != (((h.y >> 22) & 1u) != 0);
        int steps = int((h.y >> 11) & 0x7FFu);
        for (int j = int(tid); j < steps; j += int(tsz)) {
            uint w = words[h.x + uint(j)];
            DECODE(h, j, w)
            for (int o = 0; o < 2; o++) {
                int qq = o == 0 ? ql : qh;
                if (qq == 0) continue;
                uint i = pix(s, mj, mn + o, P);
                float q = float(qq);
                for (int ch = 0; ch < 3; ch++)
                    if (dw[ch] != 0.0f) r[uint(ch) * WW + i] -= dw[ch] * q;
                for (int u = 0; u < P.T; u++)
                    if (dt[u] != 0.0f) r[uint(3 + u) * WW + i] -= dt[u] * q;
            }
        }
    }
    // other threads' scores of chords near this one went down: flag them
    float2 pa = nailxy[c], pb = nailxy[bb];
    for (int i = int(tid); i < N; i += int(tsz)) {
        int u = i / P.n, b = i - u * P.n;
        if (u == t || dt[u] == 0.0f) continue;
        int cu = state[ST_NAIL + u];
        if (cu != b && seg_seg(nailxy[cu], nailxy[b], pa, pb) <= NEAR) stale[i] = 1;
    }
    if (int(tid) < P.T)
        state[ST_DIRTY + tid] = int(tid) == t ? int(FULL) : 0;
    if (tid == 0) {
#if LIVE
        cur[uint(t) * NW + (pid >> 5)] |= 1u << (pid & 31u);
#endif
        state[2] = c;
        state[3] = bb;
        seq[2 * k] = t;
        seq[2 * k + 1] = bb;
        state[ST_NAIL + t] = bb;
        state[0] = k + 1;
    }
}
"""

EMPTY = 511          # code: no second pixel in this raster step
ST_NAIL, ST_DIRTY, FULL = 4, 12, 8   # colour state layout, as in the shader


@njit(cache=True)
def _major_axis(a, b, nx, ny):
    """(x is the major axis, per-step weight total Q) exactly as _raster does it."""
    x0, y0, x1, y1 = nx[a], ny[a], nx[b], ny[b]
    if abs(x1 - x0) >= abs(y1 - y0):
        slope = (y1 - y0) / (x1 - x0)
        xm = True
    else:
        slope = (x1 - x0) / (y1 - y0)
        xm = False
    return xm, int(math.sqrt(1.0 + slope * slope) / WSCALE + 0.5)


@njit(cache=True)
def _encode(ca, cb, stab, nx, ny, cptr, cpix, cwq, W):
    """Compact chord lists (see the module docstring). A chord is encoded
    compactly if its pixels come in raster steps of 1 or 2 adjacent pixels;
    otherwise (stabiliser-averaged chords) it keeps an explicit list."""
    NC = ca.shape[0]
    steps = np.zeros(NC, np.int64)
    i0 = np.zeros(NC, np.int64)
    Q = np.zeros(NC, np.int64)
    ymaj = np.zeros(NC, np.int64)
    compact = np.zeros(NC, np.bool_)
    for C in range(NC):
        xm, q = _major_axis(ca[C], cb[C], nx, ny)
        Q[C] = q
        ymaj[C] = 0 if xm else 1
        ok = (stab[C] & 0xFE) == 0
        pmj = -1
        pmn = -1
        cnt = 0
        e0 = cptr[C]
        for e in range(e0, cptr[C + 1]):
            if not ok:
                break
            p = cpix[e]
            y = p // W
            x = p - y * W
            mj = x if xm else y
            mn = y if xm else x
            if mj == pmj:
                cnt += 1
                d = np.int64(cwq[e]) - (Q[C] - np.int64(cwq[e - 1]))
                if cnt > 2 or mn != pmn + 1 or d < -256 or d >= EMPTY - 256:
                    ok = False
            elif mj > pmj:
                cnt = 1
                if e == e0:
                    i0[C] = mj
            else:
                ok = False
            pmj = mj
            pmn = mn
        if ok:
            steps[C] = pmj - i0[C] + 1
        compact[C] = ok

    woff = np.zeros(NC + 1, np.int64)
    xoff = np.zeros(NC + 1, np.int64)
    for C in range(NC):
        woff[C + 1] = woff[C] + (steps[C] if compact[C] else 0)
        xoff[C + 1] = xoff[C] + (0 if compact[C] else cptr[C + 1] - cptr[C])
    words = np.zeros(max(woff[NC], 1), np.uint32)
    xpix = np.zeros(max(xoff[NC], 1), np.uint32)
    xq = np.zeros(max(xoff[NC], 1), np.uint16)
    hdr = np.zeros((NC, 4), np.uint32)
    for C in range(NC):
        e0, e1 = cptr[C], cptr[C + 1]
        if compact[C]:
            base = woff[C]
            xm = ymaj[C] == 0
            last = -1
            for e in range(e0, e1):
                p = cpix[e]
                y = p // W
                x = p - y * W
                mj = x if xm else y
                mn = y if xm else x
                j = base + mj - i0[C]
                if mj != last:
                    words[j] = np.uint32(mn | (np.int64(cwq[e]) << 11) | (EMPTY << 23))
                else:
                    ql = (np.int64(words[j]) >> 11) & 0xFFF
                    d = np.int64(cwq[e]) - (Q[C] - ql)
                    words[j] = np.uint32((np.int64(words[j]) & 0x7FFFFF) | ((d + 256) << 23))
                last = mj
            mn_prev = 0                   # empty steps: repeat the previous minor
            for j in range(base, base + steps[C]):
                if words[j] == 0:
                    words[j] = np.uint32(mn_prev | (EMPTY << 23))
                mn_prev = np.int64(words[j]) & 0x7FF
            hdr[C, 0] = base
            hdr[C, 1] = i0[C] | (steps[C] << 11) | (ymaj[C] << 22)
            hdr[C, 2] = Q[C]
        else:
            for k in range(e1 - e0):
                p = cpix[e0 + k]
                y = p // W
                xpix[xoff[C] + k] = (p - y * W) | (y << 16)
                xq[xoff[C] + k] = cwq[e0 + k]
            hdr[C, 0] = xoff[C]
            hdr[C, 1] = 1 << 23
            hdr[C, 2] = e1 - e0
    return hdr, words, xpix, xq, compact


def decode_chord(gb, C):
    """CPU decoder of the GPU chord format (canonical chord C): (pixels, q)
    sorted by pixel, zero weights dropped. For tests."""
    h = gb.hdr[C]
    W = gb.W
    if h[1] >> 23 & 1:
        v = gb.xpix[h[0]:h[0] + h[2]].astype(np.int64)
        p, q = (v >> 16) * W + (v & 0xFFFF), gb.xq[h[0]:h[0] + h[2]].astype(np.int64)
    else:
        steps = int(h[1] >> 11 & 0x7FF)
        w = gb.words[h[0]:h[0] + steps].astype(np.int64)
        mn, ql, code = w & 0x7FF, w >> 11 & 0xFFF, w >> 23
        qh = np.where(code == EMPTY, 0, int(h[2]) - ql + code - 256)
        mj = (h[1] & 0x7FF) + np.arange(steps)
        if h[1] >> 22 & 1:
            p0, p1 = mj * W + mn, mj * W + mn + 1
        else:
            p0, p1 = mn * W + mj, (mn + 1) * W + mj
        p, q = np.concatenate([p0, p1]), np.concatenate([ql, qh])
    keep = q > 0
    p, q = p[keep], q[keep]
    o = np.argsort(p)
    return p[o], q[o]


def _check(obj_err, what):
    obj, err = obj_err
    if obj is None:
        raise RuntimeError(f"{what}: {err}")
    return obj


class GpuBoard:
    """GPU copy of a Board's chords. Pass a Board, or (n, W) to build one
    without the CPU-only index. Reuse it for every image of that size."""

    def __init__(self, board_or_n, W=None, aa=True, batch=256, score_threads=256,
                 color_threads=128):
        t = time.perf_counter()
        b = board_or_n if isinstance(board_or_n, Board) else Board(board_or_n, W, aa, index=False)
        self.board, self.n, self.W = b, b.n, b.W
        self.timings = {"board (CPU)": time.perf_counter() - t}
        if b.W > 2047:
            raise ValueError("the compact chord format needs W <= 2047")

        t = time.perf_counter()
        self.hdr, self.words, self.xpix, self.xq, compact = _encode(
            b.ca, b.cb, b.stab, b.nx, b.ny, b.cptr, b.cpix, b.cwq, b.W)
        qsum = np.add.reduceat(b.cwq.astype(np.int64), b.cptr[:-1])   # chords are non-empty
        self.hdr[:, 3] = (1.0 / qsum).astype(np.float32).view(np.uint32)
        self.n_explicit = int((~compact).sum())
        self.timings["encode"] = time.perf_counter() - t

        t = time.perf_counter()
        self.dev = Metal.MTLCreateSystemDefaultDevice()
        if self.dev is None:
            raise RuntimeError("no Metal device")
        lib = _check(self.dev.newLibraryWithSource_options_error_(SRC, None, None), "compile")
        self.ps_score = _check(self.dev.newComputePipelineStateWithFunction_error_(
            lib.newFunctionWithName_("score"), None), "score pipeline")
        self.ps_select = _check(self.dev.newComputePipelineStateWithFunction_error_(
            lib.newFunctionWithName_("select"), None), "select pipeline")
        self.ps_cscore = _check(self.dev.newComputePipelineStateWithFunction_error_(
            lib.newFunctionWithName_("cscore"), None), "cscore pipeline")
        self.ps_cselect = _check(self.dev.newComputePipelineStateWithFunction_error_(
            lib.newFunctionWithName_("cselect"), None), "cselect pipeline")
        self.queue = self.dev.newCommandQueue()
        self.timings["compile shaders"] = time.perf_counter() - t

        t = time.perf_counter()
        lineinfo = (b.line_canon.astype(np.int64) * 8 + b.line_g).astype(np.uint32)
        consts = [self.hdr, self.words, self.xpix, lineinfo, self.xq]   # buffers 0-4
        self.bufs = [self._upload(a) for a in consts]
        self.TW = -(-b.W // 8)                                         # 8x8 tiles per row
        WW = 64 * self.TW * self.TW
        self.r_buf, self.r = self._alloc(WW, np.float32)               # 5 tiled residual
        self.sc_buf, self.scores = self._alloc(self.n, np.float32)    # 6
        self.st_buf, self.state = self._alloc(4, np.int32)             # 7: nail, step, done
        self.seq_buf, self.seq = None, None                            # 8: sized per call
        self.bufs += [self.r_buf, self.sc_buf, self.st_buf, None]
        self.nbytes = sum(a.nbytes for a in consts) + 4 * (WW + self.n + 4)
        self.WW = WW
        self.cbufs = None                                              # colour mode, on first use
        self.timings["upload"] = time.perf_counter() - t

        self.batch = batch
        ts = min(score_threads, self.ps_score.maxTotalThreadsPerThreadgroup())
        tsel = min(1024, self.ps_select.maxTotalThreadsPerThreadgroup())
        self.grid_score = Metal.MTLSizeMake(self.n, 1, 1)
        self.tg_score = Metal.MTLSizeMake(ts, 1, 1)
        self.grid_one = Metal.MTLSizeMake(1, 1, 1)
        self.tg_select = Metal.MTLSizeMake(tsel, 1, 1)
        self.tg_cscore = Metal.MTLSizeMake(min(color_threads, self.ps_cscore.maxTotalThreadsPerThreadgroup()), 1, 1)
        self.tg_cselect = Metal.MTLSizeMake(min(1024, self.ps_cselect.maxTotalThreadsPerThreadgroup()), 1, 1)

    def _upload(self, a):
        a = np.ascontiguousarray(a)
        buf = self.dev.newBufferWithLength_options_(max(a.nbytes, 16), Metal.MTLResourceStorageModeShared)
        np.frombuffer(buf.contents().as_buffer(a.nbytes), a.dtype)[:] = a.ravel()
        return buf

    def _alloc(self, count, dtype):
        nb = count * np.dtype(dtype).itemsize
        buf = self.dev.newBufferWithLength_options_(nb, Metal.MTLResourceStorageModeShared)
        return buf, np.frombuffer(buf.contents().as_buffer(nb), dtype)

    def _tile(self, a):
        T, W = self.TW, self.W
        p = np.zeros((8 * T, 8 * T), np.float32)
        p[:W, :W] = a
        return p.reshape(T, 8, T, 8).transpose(0, 2, 1, 3).ravel()

    def _untile(self, t):
        T, W = self.TW, self.W
        return t.reshape(T, T, 8, 8).transpose(0, 2, 1, 3).reshape(8 * T, 8 * T)[:W, :W]

    def _encode_batch(self, steps, bufs, consts, kernels):
        """One command buffer: `steps` times the dispatches in `kernels`
        ((pipeline, grid, threadgroup) each). consts: {index: bytes}."""
        cb = self.queue.commandBufferWithUnretainedReferences()
        enc = cb.computeCommandEncoder()
        for i, buf in enumerate(bufs):
            if buf is not None:
                enc.setBuffer_offset_atIndex_(buf, 0, i)
        for i, data in consts.items():
            enc.setBytes_length_atIndex_(data, len(data), i)
        (ps1, g1, t1), (ps2, g2, t2) = kernels
        set_ps = enc.setComputePipelineState_
        dispatch = enc.dispatchThreadgroups_threadsPerThreadgroup_
        for _ in range(steps):
            set_ps(ps1)
            dispatch(g1, t1)
            set_ps(ps2)
            dispatch(g2, t2)
        enc.endEncoding()
        cb.commit()
        return cb

    def _run(self, total_steps, done, depth, *encode_args):
        """Enqueue up to total_steps steps in batches, keeping `depth` batches
        queued so the GPU never waits for the CPU, until done() (the walk's
        flag in GPU memory) is set. Returns the GPU busy time."""
        inflight = deque()
        enq = 0
        gpu = 0.0
        while True:
            while len(inflight) < depth and enq < total_steps:
                k = min(self.batch, total_steps - enq)
                inflight.append(self._encode_batch(k, *encode_args))
                enq += k
            if not inflight:
                break
            cb = inflight.popleft()
            cb.waitUntilCompleted()
            if cb.error() is not None:
                raise RuntimeError(f"GPU error: {cb.error()}")
            gpu += cb.GPUEndTime() - cb.GPUStartTime()
            if done():
                break
        for cb in inflight:
            cb.waitUntilCompleted()
            gpu += cb.GPUEndTime() - cb.GPUStartTime()
        return gpu

    def generate(self, target, x=0.1, min_dist=20, max_lines=30000, start=0, depth=3):
        """Same contract as Board.generate: target W x W darkness in [0, 1].
        Returns (nail sequence, residual (float64), timings)."""
        timings = {}
        t = time.perf_counter()
        if self.seq is None or len(self.seq) < max_lines + 1:
            self.seq_buf, self.seq = self._alloc(max_lines + 1, np.int32)
            self.bufs[8] = self.seq_buf
        self.r[:] = self._tile(np.asarray(target, dtype=np.float32))
        self.state[:] = (start, 0, 0, 0)
        self.seq[0] = start
        params = struct.pack("4i2fi", self.n, self.W, min_dist, max_lines,
                             0.5 * x, x * WSCALE, self.TW)
        timings["upload"] = time.perf_counter() - t

        t = time.perf_counter()
        kernels = [(self.ps_score, self.grid_score, self.tg_score),
                   (self.ps_select, self.grid_one, self.tg_select)]
        gpu = self._run(max_lines + 1, lambda: self.state[2], depth,
                        self.bufs, {9: params}, kernels)
        timings["greedy"] = time.perf_counter() - t
        timings["gpu busy"] = gpu
        assert self.state[2], "walk did not finish"
        k = int(self.state[1])
        return self.seq[:k + 1].copy(), self._untile(self.r).astype(np.float64), timings

    def scores_for(self, nail, target, min_dist=20):
        """Scores of every chord from `nail` for residual `target` (one score
        pass, no step taken): for testing the kernel against the CPU."""
        self.generate(target, 0.1, min_dist, max_lines=0, start=nail)
        return self.scores.astype(np.float64)

    # ------------------------------------------------------------------ colour

    def _color_buffers(self, max_lines):
        if self.cbufs is None:
            r3_buf, self.r3 = self._alloc((3 + MAX_THREADS) * self.WW, np.float32)  # 5: planes
            part_buf, self.part = self._alloc(MAX_THREADS * self.n, np.float32)      # 6
            cst_buf, self.cstate = self._alloc(32, np.int32)                         # 7
            nxy = np.stack([self.board.nx, self.board.ny], 1).astype(np.float32)
            stale_buf, self.stale = self._alloc(MAX_THREADS * self.n, np.uint8)      # 19
            self.cbufs = self.bufs[:5] + [r3_buf, part_buf, cst_buf, None,     # 8: seq
                                          None, None, self._upload(nxy)]      # 11: nail xy
            self.cbufs += [None] * 7 + [stale_buf]                             # 12-18 live
            self.cseq = None
        if self.cseq is None or len(self.cseq) < 2 * max_lines + 2:
            self.cseq_buf, self.cseq = self._alloc(2 * max_lines + 2, np.int32)  # 8: thread, nail
            self.cbufs[8] = self.cseq_buf

    def _color_planes(self, target, V):
        """Residual planes of a target: C, M, Y, then each thread's projection."""
        tgt = np.asarray(target, dtype=np.float64)
        WW = self.WW
        for ch in range(3):
            self.r3[ch * WW:(ch + 1) * WW] = self._tile(tgt[:, :, ch].astype(np.float32))
        for t in range(len(V)):
            self.r3[(3 + t) * WW:(4 + t) * WW] = self._tile((tgt @ V[t]).astype(np.float32))

    @staticmethod
    def _palette_bytes(V, X):
        pal = np.zeros((len(V), 8), np.float32)
        pal[:, :3] = V
        pal[:, 3] = X * (V * V).sum(1)
        pal[:, 4:7] = X[:, None] * V * WSCALE
        pal[:, 7] = X
        return pal.tobytes()

    def generate_color(self, target, palette=None, min_dist=20, max_lines=100000,
                       starts=None, depth=3, background="white"):
        """Same contract as stringart_color.generate_color: target (W, W, 3),
        darkness on a white background, brightness on a black one. Returns
        (moves (K, 2): thread, nail; start nails; residual (W, W, 3) float64;
        timings)."""
        palette = palette or default_palette(background)
        V, X = palette_arrays(palette, background)
        T = len(palette)
        starts = default_starts(self.n, T) if starts is None else np.asarray(starts, np.int64)
        timings = {}
        t = time.perf_counter()
        self._color_buffers(max_lines)
        self._color_planes(target, V)
        self.cstate[:] = 0
        self.cstate[ST_NAIL:ST_NAIL + T] = starts
        self.cstate[ST_DIRTY:ST_DIRTY + T] = FULL                     # all to compute at first
        self.stale[:] = 0
        params = struct.pack("7i", self.n, self.W, min_dist, max_lines, self.TW, T, self.WW)
        timings["upload"] = time.perf_counter() - t

        t = time.perf_counter()
        kernels = [(self.ps_cscore, self.grid_score, self.tg_cscore),
                   (self.ps_cselect, self.grid_one, self.tg_cselect)]
        gpu = self._run(max_lines + 1, lambda: self.cstate[1], depth,
                        self.cbufs, {9: params, 10: self._palette_bytes(V, X)}, kernels)
        timings["greedy"] = time.perf_counter() - t
        timings["gpu busy"] = gpu
        assert self.cstate[1], "walk did not finish"
        k = int(self.cstate[0])
        moves = self.cseq[:2 * k].reshape(k, 2).copy()
        res = np.stack([self._untile(self.r3[ch * self.WW:(ch + 1) * self.WW])
                        for ch in range(3)], axis=2).astype(np.float64)
        return moves, starts, res, timings

    def color_partials(self, target, palette, nails, min_dist=20, background="white"):
        """Mean of each thread's projection sum_ch v_ch r_ch along every chord
        from its nail, (T, n), from one score pass (no step taken). Entries
        within min_dist are not computed."""
        self.generate_color(target, palette, min_dist, max_lines=0, starts=nails,
                            background=background)
        return self.part[:len(palette) * self.n].reshape(len(palette), self.n).astype(np.float64)
