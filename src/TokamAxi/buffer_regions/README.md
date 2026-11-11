# KrookRadialBuffer

Numerical relaxation layer near the outer radial boundary, used to damp errors appearing close to the edge. It has no physical Scrape-Off Layer meaning.

## Equation

For each species $s$, a Krook-like term is added to the right-hand side of the Vlasov equation:

$$
\partial_t f_s = -\nu_s(\rho)\,\big(f_s - f_{eq,s}\big)
$$

with $f_s = f_s(\rho,\theta,v_\parallel,\mu,t)$ and the target $f_{eq,s} = f_{eq,s}(\rho,\theta,v_\parallel,\mu)$ fixed in time.

## Relaxation rate

$$
\nu_s(\rho) = \max\big(0,\ \nu_{0,s}\, M(\rho)\big)
$$
with the mask given by
$$
M(\rho) = \frac{1}{2}\left[1 + \tanh\left(\frac{\rho/a - \rho_c}{w}\right)\right]
$$

where $a$ is the minor radius, $\rho_c$ the normalised centre of the transition ($M = 1/2$) and $w > 0$ its width. $M \to 0$ in the core and $M \to 1$ at the edge.

The rate is uniform in $\theta$ and in velocity: all poloidal points at a given radius are damped at the same rate. Since $f_{eq}$ depends on $\theta$, its poloidal structure is preserved while fluctuations around it are damped.

## Time advance

Since $\nu_s$ and $f_{eq,s}$ do not depend on time, the equation is solved exactly over a step $\Delta t$:

$$
f_s(t+\Delta t) = e^{-\nu_s \Delta t}\, f_s(t) + \big(1 - e^{-\nu_s \Delta t}\big)\, f_{eq,s}
$$

The new value is a convex combination of $f_s(t)$ and $f_{eq,s}$ (since $0 < e^{-\nu_s \Delta t} \le 1$). In the core ($M \approx 0$) it leaves $f$ unchanged.

The operator does not conserve particles, momentum or energy: it relaxes $f$ toward $f_{eq}$.

## Parameters

| C++ | Symbol | Fortran equivalent |
|---|---|---|
| `buffer_krook_coeff` (per species) | $\nu_{0,s}$ | `SOL_krook_coeff` |
| `buffer_rho_centre` | $\rho_c$ | `SOL_separatrix` |
| `buffer_width` | $w$ | `SOL_stiffness` |
