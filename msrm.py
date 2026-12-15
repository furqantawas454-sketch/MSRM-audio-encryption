# The 4D discrete memristive sine ring map (4D-MSRM) and its numerical tools.
#   x' = sin(a*y + k*cos(w)*x)
#   y' = sin(b*z + k*cos(w)*y)
#   z' = sin(c*x + k*cos(w)*z)
#   w' = (w + x) mod 2*pi          (charge of a flux-controlled discrete memristor, memductance cos(w))
import numpy as np
from numba import njit, prange

TWO_PI = 2.0 * np.pi
DEFAULT = (12.0, 14.0, 16.0, 3.0)       # a, b, c, k used in the figures (inside the key domain)
X0 = (0.1, 0.2, 0.3, 0.4)               # default initial state


@njit(cache=True, inline="always")
def step(x, y, z, w, a, b, c, k):
    g = k * np.cos(w)
    xn = np.sin(a * y + g * x)
    yn = np.sin(b * z + g * y)
    zn = np.sin(c * x + g * z)
    wn = w + x
    if wn >= TWO_PI:
        wn -= TWO_PI
    elif wn < 0.0:
        wn += TWO_PI
    return xn, yn, zn, wn


@njit(cache=True)
def orbit(p, s0, n, skip=1000):
    a, b, c, k = p[0], p[1], p[2], p[3]
    x, y, z, w = s0[0], s0[1], s0[2], s0[3]
    for _ in range(skip):
        x, y, z, w = step(x, y, z, w, a, b, c, k)
    out = np.empty((n, 4))
    for i in range(n):
        x, y, z, w = step(x, y, z, w, a, b, c, k)
        out[i, 0] = x; out[i, 1] = y; out[i, 2] = z; out[i, 3] = w
    return out


@njit(cache=True, inline="always")
def jac(x, y, z, w, a, b, c, k, J):
    C = np.cos(w); S = np.sin(w); g = k * C
    c1 = np.cos(a * y + g * x); c2 = np.cos(b * z + g * y); c3 = np.cos(c * x + g * z)
    J[0, 0] = c1 * g; J[0, 1] = c1 * a; J[0, 2] = 0.0; J[0, 3] = -c1 * k * S * x
    J[1, 0] = 0.0; J[1, 1] = c2 * g; J[1, 2] = c2 * b; J[1, 3] = -c2 * k * S * y
    J[2, 0] = c3 * c; J[2, 1] = 0.0; J[2, 2] = c3 * g; J[2, 3] = -c3 * k * S * z
    J[3, 0] = 1.0; J[3, 1] = 0.0; J[3, 2] = 0.0; J[3, 3] = 1.0


@njit(cache=True)
def lyap(p, s0, n=20000, skip=1000):
    """All four Lyapunov exponents by the QR (Gram-Schmidt) method, sorted in decreasing order."""
    a, b, c, k = p[0], p[1], p[2], p[3]
    x, y, z, w = s0[0], s0[1], s0[2], s0[3]
    for _ in range(skip):
        x, y, z, w = step(x, y, z, w, a, b, c, k)
    Q = np.eye(4); J = np.empty((4, 4)); s = np.zeros(4)
    for _ in range(n):
        jac(x, y, z, w, a, b, c, k, J)
        x, y, z, w = step(x, y, z, w, a, b, c, k)
        V = J @ Q
        # modified Gram-Schmidt
        for j in range(4):
            for i in range(j):
                d = 0.0
                for r in range(4):
                    d += V[r, i] * V[r, j]
                for r in range(4):
                    V[r, j] -= d * V[r, i]
            nr = 0.0
            for r in range(4):
                nr += V[r, j] * V[r, j]
            nr = max(np.sqrt(nr), 1e-300)
            s[j] += np.log(nr)
            for r in range(4):
                V[r, j] /= nr
        Q = V
    return s / n


@njit(parallel=True, cache=True)
def lyap_sweep(P, s0, n=4000, skip=500):
    """P: (m, 4) parameter rows -> (m, 4) exponents."""
    m = P.shape[0]; out = np.empty((m, 4))
    for i in prange(m):
        out[i] = lyap(P[i], s0, n, skip)
    return out


@njit(parallel=True, cache=True)
def bif_sweep(P, s0, keep=300, skip=1500):
    """Last `keep` states for each parameter row: (m, keep, 4)."""
    m = P.shape[0]; out = np.empty((m, keep, 4))
    for i in prange(m):
        out[i] = orbit(P[i], s0, keep, skip)
    return out
