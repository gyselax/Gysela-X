# Spline Extrapolation

This folder contains extrapolation rules for matrix evaluation. These rules are used when trying to evaluate a spline outside its domain (e.g. outside the boundary).

## AcrossTheOriginExtrapolationRule

The `AcrossTheOriginExtrapolationRule` implements an extrapolation rule based on b-splines which traverse the origin. These b-splines form a spline basis in the disk traversing the origin.
The spline interpolation is constructed from poloidal basis splines and the first two b-splines from a closed knot sequence spline basis.
If the radial splines are defined on the domain $[-r_0, r_0]$, with breakpoints at $\{-r_0, r_0\}$, then we can leverage several properties to get a good representation.

The properties are:

-   $B_0(-r_0)=B_0'(-r_0)=0$
-   $B_1(-r_0)=B_1'(-r_0)=0$
-   $B_0(r)=1$
-   $B_1(r)=0$
-   On the domain $[0,r_0]$ the 4 basis splines $B_0(r)$, $B_1(r)$, $B_0(-r)$, $B_1(-r)$ form a polynomial basis

The derivatives at $r=r_0$ can be calculated from a 2D spline interpolation. It is therefore simple to calculate the coefficients in front of the b-splines in order to define a spline:

\begin{equation}
    S(r,\theta) = \sum_{i=0}^{1} \sum_j c_{ij} B_i(r) B_j(\theta) + \sum_{i=0}^{1} \sum_j c_{ij} B_i(-r) B_j(\theta)
\end{equation}

Such a spline is $\mathcal{C}^3$ at $r=0$ and $\mathcal{C}^1$ at $r=r_0$.

This means that the interpolation should give clean results near $r=r_0$. If $r_0$ is sufficiently small, the results should be usable across the whole domain.
