import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import diags, identity
from scipy.sparse.linalg import splu

L, alpha = 1.0, 0.01
f = lambda x: x * (L - x)

def exact(x, t, terms=50):
    s = np.zeros_like(x)
    for n in range(1, terms, 2):
        s += 8*L**2/(n**3*np.pi**3) * np.sin(n*np.pi*x/L) \
             * np.exp(-alpha*(n*np.pi/L)**2 * t)
    return s

def solve(nx, dt, t_end, theta):
    """theta=1: BTCS (implicit Euler), theta=0.5: Crank-Nicolson"""
    dx = L / nx
    x = np.linspace(0, L, nx + 1)
    r = alpha * dt / dx**2
    n = nx - 1
    A = diags([1, -2, 1], [-1, 0, 1], shape=(n, n)).tocsc()
    I = identity(n, format="csc")
    lhs = splu((I - theta * r * A).tocsc())
    rhs = I + (1 - theta) * r * A
    u = f(x); u[0] = u[-1] = 0
    for _ in range(int(round(t_end / dt))):
        u[1:-1] = lhs.solve(rhs @ u[1:-1])
    return x, u

t_end, nx = 20, 400            # fine grid so time error dominates
dts = np.array([4, 2, 1, 0.5, 0.25])

plt.figure(figsize=(6, 4.5))
for theta, name in [(1.0, "BTCS"), (0.5, "Crank-Nicolson")]:
    errs = []
    for dt in dts:
        x, u = solve(nx, dt, t_end, theta)
        errs.append(np.max(np.abs(u - exact(x, t_end))))
    slope = np.polyfit(np.log(dts), np.log(errs), 1)[0]
    print(f"{name}: order in time ~ {slope:.2f}")
    plt.loglog(dts, errs, "o-", label=f"{name} (slope {slope:.2f})")

plt.xlabel("dt"); plt.ylabel("max error at t=20")
plt.legend(); plt.grid(True, which="both", alpha=0.3)
plt.tight_layout()
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "convergence.png")
plt.savefig(out, dpi=150)
print("Saved to:", out)
plt.show()