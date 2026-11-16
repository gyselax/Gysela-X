# KrookRadialBuffer

Numerical relaxation layer near the outer radial boundary, used to damp errors appearing close to the edge. It has no physical Scrape-Off Layer meaning.

## Equation

For each species $s$, a Krook-like term is added to the right-hand side of the Vlasov equation:

$$
\partial_t f_s = -\nu_s(\rho,\theta,\varphi)\,\big(f_s - f_{eq,s}\big)
$$

with $f_s = f_s(\rho,\theta,\varphi,v_\parallel,\mu,t)$ and the target $f_{eq,s} = f_{eq,s}(\rho,\theta,v_\parallel,\mu)$ fixed in time.


## Time advance

Since $\nu_s$ and $f_{eq,s}$ do not depend on time, the equation is solved exactly over a step $\Delta t$:

$$
f_s(t+\Delta t) = e^{-\nu_s \Delta t}\, f_s(t) + \big(1 - e^{-\nu_s \Delta t}\big)\, f_{eq,s}
$$

The new value is a convex combination of $f_s(t)$ and $f_{eq,s}$ (since $0 < e^{-\nu_s \Delta t} \le 1$). In the core ($M \approx 0$) it leaves $f$ unchanged.

The operator does not conserve particles, momentum or energy: it relaxes $f$ toward $f_{eq}$.

