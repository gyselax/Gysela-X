// SPDX-License-Identifier: MIT

#pragma once
#include "charge_density_tokamak.hpp"
#include "ddc_aliases.hpp"
#include "geometry_tokamak.hpp"
#include "gradient_gyro.hpp"
#include "ipolar_poisson_like_solver.hpp"
#include "iqnsolver_tokamak.hpp"
#include "mpi_layout_tokamak.hpp"
#include "vector_field.hpp"

/**
 * @brief An operator which solves the Quasi-Neutrality equation
 *  for Full Kinetic Electrons (FKE)
 * 
 *   @f$  -\sum_s \hatAs \vecnabla_\perp\cdot\left(n_{s_0}\vecnabla_\perp \phi\right)
 *      = \sum_s \hatZs \int J_{0_s} f_s \dd^3v @f$
 *   with @f$ \phi @f$ the electrostatic potential
 *   i.e:
 *    @f$ L\phi = - \nabla \cdot (\alpha \nabla \phi) + \beta \phi = \rho @f$
 *   with @f$ \alpha = -\sum_s \hatAs n_s / B^2 @f$ and @f$ \beta = 0 @f$.
 */
class FKEQNSolverTokamak : public IQNSolverTokamak
{
    using GradientGyroType = GradientGyro<
            LayoutTor3DMu_Tor2DSplit,
            LayoutTor3DMu_MuSplit,
            SplineTor2DInterpolator>;

private:
    IPolarPoissonLikeSolver<IdxRangeTor2D, IdxRangeTor3D> const& m_poisson_solver;
    ChargeDensityTokamak const& m_compute_rhs;
    GradientGyroType const& m_gradient_gyro;
    IdxRangeTor3 m_idxrange_tor3_tor3split;
    MPI_Comm m_comm_musplit;
    int m_n_mu;

public:
    /**
     * Computation of alpha and beta coefficients for LHS of QN solver
     *  @param[inout] coeff_alpha Coefficient @f$ \apha @f$.
     *  @param[inout] coeff_beta Coefficient @f$ \beta @f$.
     *  @param[in] B_norm Norm of the magnetic field
     *  @param[in] density_sptor2d Density @f$ n_s(\rho,\theta) @f$ 
     */
    static void compute_alpha_beta(
            DFieldTor3D const coeff_alpha,
            DFieldTor3D const coeff_beta,
            DConstFieldTor2D B_norm,
            DConstFieldSpTor3D density_sptor2d);

    /**
     * Construct the FKEQNSolverTokamakTokamAxi operator.
     * @param[in] poisson_solver Operator which solves the Poisson solver.
     * @param[in] compute_rhs Operator which computes the charge density, the RHS of the equation.
     * @param[in] gradient_gyro Operator which computes the gradient of the gyroaveraged electrostatic potential.
     */
    FKEQNSolverTokamak(
            IPolarPoissonLikeSolver<IdxRangeTor2D, IdxRangeTor3D> const& poisson_solver,
            ChargeDensityTokamak const& compute_rhs,
            GradientGyroType const& gradient_gyro,
            MPITransposeAllToAll<LayoutTor3DMu_Tor2DSplit, LayoutTor3DMu_MuTor3Split>
                    transpose_tor2D_mutor3);

    /** @brief Compute the RHS, solve, and compute the gradient of the gyroaverage
     *
     * @param[out] electrostatic_potential Electrostatic potential, the result of the QN solver.
     * @param[out] grad_gyropotential_cov_tor2Dsplit Gradient of the gyroaveraged potential, distributed in space.
     * @param[out] grad_gyropotential_cov_v2Dsplit Gradient of the gyroaveraged potential, distributed in velocity.
     * @param[in] fdistribu_sptor2Dv2D_tor2Dsplit Distribution functions, distributed in space.
     * @param[in, out] timers Object containing timers.
     */
    void operator()(
            DFieldTor3D const& electrostatic_potential,
            DVectorField<IdxRangeSpTor3DMu, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>> const&
                    grad_gyropotential_cov_tor2Dsplit,
            DVectorField<IdxRangeSpMuTor3D, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>> const&
                    grad_gyropotential_cov_v2Dsplit,
            DConstFieldSpTor3DV2D const& fdistribu_sptor3Dv2D_tor2Dsplit,
            Timers& timers) const override;
};
