# Spline Extrapolation

This folder contains extrapolation rules for matrix evaluation. These rules are used when trying to evaluate a spline outside its domain (e.g. outside the boundary).

## AcrossTheOriginExtrapolationRule

The `AcrossTheOriginExtrapolationRule` implements an extrapolation rule for a polar domain which does not extend to $r=0$.

![A polar grid from r=r\_0 to r=r\_max with the zone r\<r\_0 highlighted in orange](../../docs/images/across_the_origin_zone.png)

The area in orange is not described by a 2D spline interpolation on $(r, \theta)$ created from the grid shown in blue and therefore requires an extrapolation rule. The class `AcrossTheOriginExtrapolationRule` implements a rule based on b-splines which traverse the origin in order to preserve good continuity properties.

The spline interpolation is constructed from poloidal basis splines and the first two b-splines from a closed knot sequence spline basis with breakpoints at $\{-r_0, r_0\}$:

![The first two cubic b-splines on the domain \[-r\_0, r\_0\]](../../docs/images/across_the_origin_bsplines.png)

These b-splines form a spline basis in the disk traversing the origin.
Let us note $B_i(r)$ the radial b-splines of the interpolation on the grid and $B_j'(r)$ the radial b-splines which cross the origin.
Note that, for an example with degree $d=3$, on the domain $[0,r_0]$ the 4 basis splines $B_0(r)$, $B_1(r)$, $B_0(-r)$, $B_1(-r)$ form a polynomial basis.
In the poloidal direction, the same b-splines are used throughout the domain.

It is simple to calculate the coefficients $c_{ij}'$ in front of the new b-splines in order to define a spline:

```math
S(r,\theta) = \sum_{i=0}^{\lfloor d/2 \rfloor} \sum_j c_{ij}' B_i'(-r) B_j(\theta+\pi) + \sum_{i=0}^{\lfloor d/2 \rfloor} \sum_j c_{ij}' B_i'(r) B_j(\theta)
```

Such a spline is $\mathcal{C}^d$ at $r=0$ and $\mathcal{C}^{\lfloor d/2\rfloor}$ at $r=r_0$.

This means that the interpolation should give clean results near $r=r_0$. If $r_0$ is sufficiently small, the results should be usable across the whole domain.

The coefficients $c_{ij}'$ are calculated from the coefficients of the spline representing the disk $c_{ij}$.

We must respect the following:

```math
\sum_i \sum_j c_{ij}' B_i'(r_0) B_j(\theta^\star) = \sum_k \sum_j c_{kl} B_k(r_0) B_j(\theta) = f(r_0, \theta^\star)
```
at a grid point $\theta^\star$

As a closed knot sequence is used for the basis splines which cross the origin : $B_i'(r_0) = 0 \forall i\ne 0$ and $B_0'(r_0) = 1$:

```math
\sum_j c_{0j}' B_j(\theta^\star) = \sum_k \sum_j c_{kj} B_k(r_0) B_j(\theta^\star) = f(r_0, \theta^\star)
```

Solving for the poloidal component we deduce:
 
```math
c_{0j}' = \sum_k c_{kj} B_k(r_0)
```

The subsequent coefficients can be computed recursively from the derivatives. Thanks to the closed knot sequence we have $(\partial_r)^k B_j'(r) = 0 \forall k > j$, therefore for the m-th derivative:
 
```math
\sum_i \sum_j c_{ij}' \partial_r^m B_i'(r_0) B_j(\theta^\star) = \sum_k \sum_j c_{kj} \partial_r^m B_k(r_0) B_j(\theta^\star) \\
```

By symmetry on the b-splines that traverse the origin we have:

```math
B_i(r) = B_{d-i}(-r) \forall 0 \leq i \leq d, \forall r \in [-r_0, r_0] \\
```

```math
\sum_{i=0}^{m} \sum_j c_{ij}' \partial_r^m B_i'(-r_0) B_j(\theta^\star) = \sum_k \sum_j c_{kj} \partial_r^m B_k(r_0) B_j(\theta^\star) \\
\sum_j c_{mj}' \partial_r^m B_m'(-r_0) B_j(\theta^\star) = \sum_j [\sum_k c_{kj} \partial_r^m B_k(r_0) - \sum_{i=0}^{m-1} c_{ij}' \partial_r^m B_i'(-r_0)] B_j(\theta^\star)
```

Solving for the poloidal component:

```math
c_{mj}' \partial_r^m B_m'(-r_0) = \sum_k c_{kj} \partial_r^m B_k(r_0) - \sum_{i=0}^{m-1} c_{ij}' \partial_r^m B_i'(r_0) \\
c_{mj}' = [\sum_k c_{kj} \partial_r^m B_k(r_0) - \sum_{i=0}^{m-1} \sum_j c_{ij}' \partial_r^m B_i'(-r_0)] / \partial_r^m B_m'(-r_0)
```

Note that this calculation can also be done at $r=r_0$ instead of $r=-r_0$. Here we use $r=-r_0$ simply to have sums which commence at 0 for readability.

Thus the evaluation of the spline itself can be written as:

```math
S(r,\theta^\star) = \sum_j \sum_{i=0}^{\lfloor d/2 \rfloor} [c_{i,j}' B_i'(r) B_j(\theta^\star) + c_{i,j}' B_{d-i}'(r) B_j(\theta^\star+\pi)]
```
