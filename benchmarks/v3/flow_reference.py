import numpy as np
from numba import njit


@njit(cache=True)
def solve(a, p):
    # a is symmetric with total sum one, each edge listed half in either direction.
    # r[i,j] becomes the probability routed to token i from pair {i,j}.
    n = len(p)
    s = n
    t = n + 1
    r = np.zeros((n + 2, n + 2))
    D = 0.0
    for i in range(n):
        z = -p[i]
        for j in range(n):
            r[i, j] = a[i, j]
            z += a[i, j]
        if z > 0:
            r[s, i] = z
            D += z
        else:
            r[i, t] = -z
    Q = np.empty(n + 2, np.int32)
    d = np.empty(n + 2, np.int32)
    ptr = np.empty(n + 2, np.int32)
    tol = 1e-14
    while True:
        Q[0] = s
        d[:] = -1
        d[s] = 0
        h = 0
        b = 1
        while h < b:
            u = Q[h]
            h += 1
            if u == t:
                continue
            for j in range(n + 2):
                if d[j] < 0 and r[u, j] > tol:
                    d[j] = d[u] + 1
                    Q[b] = j
                    b += 1
        if d[t] < 0:
            break
        ptr[:] = 0
        last = 0
        Q[0] = s
        while last >= 0:
            u = Q[last]
            if u == t:
                f = 1.0
                for h in range(last):
                    f = min(f, r[Q[h], Q[h + 1]])
                for h in range(last):
                    i = Q[h]
                    j = Q[h + 1]
                    r[i, j] -= f
                    r[j, i] += f
                D -= f
                last = 0
                continue
            j = ptr[u]
            while j < n + 2 and not (d[j] == d[u] + 1 and r[u, j] > tol):
                j += 1
            ptr[u] = j
            if j == n + 2:
                d[u] = -1
                last -= 1
            else:
                last += 1
                Q[last] = j
    return max(0.0, D), d[:n] >= 0, r[:n, :n]


@njit(cache=True)
def score(w, p):
    err = np.empty(len(w))
    for i in range(len(w)):
        err[i] = solve(w[i], p[i])[0]
    return err


def pair(q, method="pl"):
    # output a symmetric half-mass representation
    if method == "star":
        a = np.zeros((len(q), q.shape[1], q.shape[1]))
        a[:, 0, 1:] = q[:, 1:] / q[:, 1:].sum(1, keepdims=True)
    else:
        t = q[:, :, None] * q[:, None, :]
        if method == "iid":
            return t
        j = np.arange(q.shape[1])
        t[:, j, j] = 0.0
        if method == "pl":
            a = t * (q / np.maximum(t.sum(2), 1e-290))[:, :, None]
        elif method == "prod":
            a = t / t.sum((1, 2), keepdims=True)
        else:
            raise ValueError(method)
    return 0.5 * (a + a.transpose(0, 2, 1))
