import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import diags, identity
from scipy.sparse.linalg import spsolve

L, alpha = 1.0, 0.01
f = lambda x: x * (L - x)          # same initial condition as before

def btcs(nx, dt, t_end):
    dx = L / nx
    x = np.linspace(0, L, nx + 1)
    r = alpha * dt / dx**2
    n = nx - 1                      # interior points
    A = diags([1, -2, 1], [-1, 0, 1], shape=(n, n))
    M = (identity(n) - r * A).tocsc()
    u = f(x)
    u[0] = u[-1] = 0
    for _ in range(int(round(t_end / dt))):
        u[1:-1] = spsolve(M, u[1:-1])
    return x, u, r

def exact(x, t, terms=50):
    # closed-form Fourier series for f = x(L-x), zero Dirichlet BCs
    s = np.zeros_like(x)
    for n in range(1, terms, 2):
        s += 8*L**2/(n**3*np.pi**3) * np.sin(n*np.pi*x/L) \
             * np.exp(-alpha*(n*np.pi/L)**2 * t)
    return s

t_end = 20
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for a, dt in zip(ax, [0.7, 5.0]):   # both unstable for FTCS, fine for BTCS
    x, u, r = btcs(nx=20, dt=dt, t_end=t_end)
    a.plot(x, u, "o-", label="BTCS")
    a.plot(x, exact(x, t_end), "--", label="Analytical")
    a.set_title(f"dt={dt}, r={r:.1f}")
    a.set_xlabel("x"); a.set_ylabel("u"); a.legend()
plt.tight_layout()
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "btcs_stability.png")
plt.savefig(out, dpi=150)
print("Saved to:", out)
plt.show()