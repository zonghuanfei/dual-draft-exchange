"""Same product pair law, same output interface. No calls to language models."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from numba import njit
from flow_reference import solve


@njit(cache=True)
def prepare(q, p, proj):
    n = len(q)
    h0 = np.argmax(q)
    z = 0.0
    tail = 0.0
    for i in range(n):
        if i != h0:
            z += q[i] * (1.0 - q[i])
            tail += q[i]
    z += q[h0] * tail
    order = np.argsort(z * p / q + q, kind="mergesort")
    u = q[order]
    v = p[order]
    g = np.empty(n)
    before = np.empty(n)
    s = 0.0
    for i in range(n):
        before[i] = s
        g[i] = 2 * s * u[i] - z * v[i]
        s += u[i]
    rem = np.zeros(n)
    if proj == 2:
        total = 0.0
        L = 0.0
        P = 0.0
        for j in range(n):
            total += g[j]
            L = max(total, L)
            P += max(g[j], 0.0)
        need = max(0.0, P - L)
        for j in range(n):
            if g[j] > 0:
                keep = min(L, g[j])
                rem[j] = keep
                L -= keep
                g[j] -= keep
            elif g[j] < 0:
                match = min(need, -g[j])
                rem[j] = g[j] + match
                need -= match
                g[j] = -match
    elif proj == 1:
        # Decreasing weighted isotonic regression, i.e. slopes of the
        # least concave majorant of the cumulative excess.
        top = 0
        end = np.empty(n, np.int64)
        mass = np.empty(n)
        value = np.empty(n)
        for j in range(n):
            end[top] = j
            mass[top] = u[j]
            value[top] = g[j]
            top += 1
            while (
                top > 1
                and value[top - 2] * mass[top - 1] < value[top - 1] * mass[top - 2]
            ):
                value[top - 2] += value[top - 1]
                mass[top - 2] += mass[top - 1]
                end[top - 2] = j
                top -= 1
        first = 0
        for k in range(top):
            for j in range(first, end[k] + 1):
                rem[j] = g[j] if end[k] == first else u[j] * (value[k] / mass[k])
                g[j] -= rem[j]
            first = end[k] + 1
    head = 0
    last = 0
    k = 0
    wait = np.empty(n, np.int64)
    edges = np.empty((2 * n, 3))
    for j in range(n):
        if g[j] < 0:
            wait[last] = j
            last += 1
        while g[j] > 0 and head < last:
            i = wait[head]
            f = min(-g[i], g[j])
            den = u[j] + u[i] + 2 * max(0.0, before[j] - (before[i] + u[i]))
            edges[k, 0] = i
            edges[k, 1] = j
            edges[k, 2] = f / den
            k += 1
            g[i] += f
            g[j] -= f
            if g[i] >= 0:
                head += 1
    if not proj:
        rem = g
    return order, z, rem, edges[:k], before


@njit(cache=True)
def node(q, p, a, b, mode):
    n = len(q)
    if mode == 2:
        # Pair-contracted two-token max flow. The arc residual is the
        # unconditional mass assigned to each temporary winner for this pair.
        pair = np.empty((n, n))
        for i in range(n):
            for j in range(n):
                pair[i, j] = q[i] * q[j] if i != j else 0.0
        pair /= pair.sum()
        miss, _, r = solve(pair, p)
        rem = r.sum(1) - p
        win = r[a, b] / (pair[a, b] + pair[b, a])
    else:
        order, z, rr, e, pre = prepare(q, p, 2 if mode == 3 else mode)
        A = np.zeros(n)
        B = np.zeros(n)
        rem = np.empty(n)
        ia = 0
        ib = 0
        for k in range(n):
            i = order[k]
            rem[i] = rr[k] / z
            if i == a:
                ia = k
            if i == b:
                ib = k
        A[ia] = 1.0
        B[ib] = 1.0
        for l in range(len(e)):
            i = int(e[l, 0])
            j = int(e[l, 1])
            w = e[l, 2]
            if i == ia or j == ia:
                A[ia] -= w / q[a]
                A[i + j - ia] += w / q[a]
            if i == ib or j == ib:
                B[ib] -= w / q[b]
                B[i + j - ib] += w / q[b]
        s = 0.0
        win = 0.0
        for i in range(n):
            s += B[i]
            win += A[i] * s
    # Compute the same two conditional branch probabilities, residual
    # unnormalized mass including one outside slot, and expected acceptance.
    pa = win * (p[a] / (p[a] + rem[a]) if rem[a] > 0 else 1.0)
    pb = (1.0 - win) * (p[b] / (p[b] + rem[b]) if rem[b] > 0 else 1.0)
    residual = np.empty(n + 1)
    r = 0.0
    left = 1.0
    for i in range(n):
        residual[i] = max(0.0, -rem[i])
        r += max(0.0, rem[i])
        left -= p[i]
    residual[n] = max(0.0, left)
    return 1.0 - r, pa, pb, residual


@njit(cache=True)
def batch(q, p, a, b, mode):
    v = np.empty((len(q), q.shape[1] + 4))
    for i in range(len(q)):
        h, l, r, f = node(q[i], p[i], a[i], b[i], mode)
        v[i, 0] = h
        v[i, 1] = l
        v[i, 2] = r
        v[i, 3:] = f
    return v
