import numpy as np
from scipy.integrate import quad
import matplotlib.pyplot as plt

L, alpha, N = 1.0, 0.01, 50
f = lambda x: x * (L - x)          # initial condition (change to yours)

def bn(n):
    val, _ = quad(lambda x: f(x) * np.sin(n*np.pi*x/L), 0, L)
    return 2/L * val

coeffs = [bn(n) for n in range(1, N+1)]

def u(x, t):
    return sum(c * np.sin(n*np.pi*x/L) * np.exp(-alpha*(n*np.pi/L)**2 * t)
               for n, c in enumerate(coeffs, start=1))

x = np.linspace(0, L, 200)
for t in [0, 5, 20, 50]:
    plt.plot(x, u(x, t), label=f"t={t}")
plt.xlabel("x"); plt.ylabel("u(x,t)"); plt.legend()
plt.savefig("analytical.png", dpi=150)
plt.show()