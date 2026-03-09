// SPDX-License-Identifier: MIT

#pragma once
#include "charge_density_calculator.hpp"
#include "ddc_aliases.hpp"
#include "geometry_tokamaxi.hpp"
#include "gradient_tokamaxi.hpp"
#include "iqnsolver.hpp"
#include "polarpoissonlikesolver.hpp"

using PoissonSolver = PolarSplineFEMPoissonLikeSolver<
        GridTor1,
        GridTor2,
        PolarBSplinesTor1Tor2,
        SplineTor1Tor2Evaluator>;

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
class FKEQNSolver : public IQNSolver
{
    SplineTor2DBuilder const& m_spline_builder_tor2d;
    SplineTor2DEvaluator const& m_spline_evaluator_tor2d;
    PoissonSolver const& m_poisson_solver;
    ChargeDensityCalculator const& m_compute_rhs;
    GradientCovTokamAxi const& m_gradient_cov;

public:
    /**
     * Computation of alpha and beta coefficients for LHS of QN solver
     *  @param[inout] coeff_alpha @f$ \apha @f$ coefficients.
     *  @param[inout] coeff_beta @f$ \beta @f$ coefficients.
     *  @param[in] B_norm Norm of the magnetic field
     *  @param[in] density_sptor2d Density @f$ n_s(\rho,\theta) @f$ 
     */
    static void compute_alpha_beta(
            DFieldTor2D const coeff_alpha,
            DFieldTor2D const coeff_beta,
            DConstFieldTor2D B_norm,
            DConstFieldSpTor2D density_sptor2d);

    /**
     * Computation of alpha and beta spline coefficients for LHS of QN solver
     *  @param[inout] coeff_alpha_spline @f$ \apha @f$ spline coefficients.
     *  @param[inout] coeff_beta_spline @f$ \beta @f$ spline coefficients.
     *  @param[in] B_norm Norm of the magnetic field
     *  @param[in] density_sptor2d Density @f$ n_s(\rho,\theta) @f$ 
     */
    static void compute_alpha_beta_spline(
            SplineTor2D const coeff_alpha_spline,
            SplineTor2D const coeff_beta_spline,
            SplineTor2DBuilder const& spline_builder_tor2d,
            DConstFieldTor2D B_norm,
            DConstFieldSpTor2D density_sptor2d);

    /**
     * Construct the FKEQNSolverTokamAxi operator.
     * @param[in] spline_builder_tor2d 2D Spline builder.
     * @param[in] spline_evaluator_tor2d Spline evaluator.
     * @param[in] poisson_solver The operator which solves the Poisson solver.
     * @param[in] compute_rhs The operator which computes the charge density, the RHS of the equation.
     * @param[in] gradient_cov The opraor which computes the gradient of the electrostatic potential.
     */
    FKEQNSolver(
            SplineTor2DBuilder const& spline_builder_tor2d,
            SplineTor2DEvaluator const& spline_evaluator_tor2d,
            PoissonSolver const& poisson_solver,
            ChargeDensityCalculator const& compute_rhs,
            GradientCovTokamAxi const& gradient_cov);

    ~FKEQNSolver() override = default;

    /** @brief A QN Solver which does nothing
     *
     * @param[out] electrostatic_potential The electrostatic potential, the result of the QN solver.
     * @param[out] grad_elecpot_cov The gradient of the electrostatic potential.
     * @param[in]  fdistribu_sptor2Dv2D_tor2Dsplit The kinetic distribution functions, distributed in space.
     */
    void operator()(
            DFieldTor2D electrostatic_potential,
            DVectorField<IdxRangeTor2D, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>>
                    grad_elecpot_cov,
            DConstFieldSpTor2DV2D const& fdistribu_sptor2Dv2D_tor2Dsplit) const override;
};
