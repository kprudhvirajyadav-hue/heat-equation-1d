# 1D Heat Equation: Analytical and Numerical Solutions

Solving the 1D heat equation in Python and comparing numerical schemes against the exact Fourier series solution.

## Problem

u_t = α u_xx on 0 < x < L, with u(0,t) = u(L,t) = 0 and u(x,0) = x(L − x)

Parameters: L = 1, α = 0.01

## Methods

| File | Method |
|------|--------|
| `analytical.py` | Fourier series (separation of variables), coefficients by `scipy.integrate.quad` |
| `ftcs.py` | Explicit FTCS finite difference |
| `btcs.py` | Implicit BTCS, sparse solve with `scipy.sparse` |
| `convergence.py` | Crank-Nicolson and time-convergence study |

## Results

### Analytical solution
![analytical](analytical.png)

### FTCS stability
Stable for r = αΔt/Δx² ≤ 0.5 (r = 0.4 shown), blows up for r > 0.5 (r = 2.8 shown).
![ftcs](ftcs_stability.png)

### BTCS
Stable for any r, tested up to r = 20. Stability does not mean accuracy: at large dt (r = 20) the solution is smooth but visibly off the analytical curve, because time-stepping error grows with dt.
![btcs](btcs_stability.png)

### Convergence
Order in time: BTCS ≈ 0.98, Crank-Nicolson ≈ 2.07.
![convergence](convergence.png)

## Key findings
- FTCS is conditionally stable (r ≤ 0.5); the unstable run grows oscillations.
- BTCS is unconditionally stable but only first-order accurate in time.
- Crank-Nicolson is second-order in time and unconditionally stable.

## Run
```
pip install numpy scipy matplotlib
python analytical.py
python ftcs.py
python btcs.py
python convergence.py
```
