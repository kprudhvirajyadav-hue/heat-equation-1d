import numpy as np
import matplotlib.pyplot as plt

L, alpha = 1.0, 0.01
f = lambda x: x * (L - x)          # same initial condition as analytical.py

def ftcs(nx, dt, t_end):
    dx = L / nx
    x = np.linspace(0, L, nx + 1)
    r = alpha * dt / dx**2
    u = f(x)
    u[0] = u[-1] = 0
    for _ in range(int(round(t_end / dt))):
        u[1:-1] = u[1:-1] + r * (u[2:] - 2*u[1:-1] + u[:-2])
    return x, u, r

# stable (r <= 0.5) vs unstable (r > 0.5)
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for a, dt in zip(ax, [0.2, 0.7]):
    x, u, r = ftcs(nx=20, dt=dt, t_end=20)
    a.plot(x, u)
    a.set_title(f"dt={dt}, r={r:.2f}")
    a.set_xlabel("x"); a.set_ylabel("u")
plt.tight_layout()
plt.savefig("ftcs_stability.png", dpi=150)
plt.show()