#pragma once
#include <ddc/kernels/splines.hpp>

#include "discrete_poloidal_cs_spline_mapping.hpp"
#include "ipolar_poisson_like_solver.hpp"
#include "polar_spline_fem_poisson_like_solver.hpp"
#include "spline_definitions_tokamaxi.hpp"

/**
 * @brief A class to encapsulate the objects necessary for polar splines.
 *
 * The PolarSplineFEMPoissonLikeSolver uses polar splines which require radial splines which
 * begin at r=0. This choice is not ideal for the rest of the code. This class therefore
 * exists to handle any necessary interpolations between the simulation grid and the interpolation
 * grid relevant for the polar splines.
 */
class PolarSplineFEMAdapter : public IPolarPoissonLikeSolver<IdxRangeTor2D, IdxRangeTor2D>
{
public:
    /// The radial component of the polar bsplines.
    struct PolarBSplinesTor1 : ddc::NonUniformBSplines<Tor1, BSDegreeTor1>
    {
    };

    /// The polar bsplines.
    struct PolarBSplinesTor1Tor2 : PolarBSplines<PolarBSplinesTor1, BSplinesTor2, 1>
    {
    };

    /// The interpolation points used to build a spline on the PolarBSplinesTor1 basis.
    struct PolarGridTor1 : NonUniformGridBase<Tor1>
    {
    };

private:
    using PolarSplineTor2DBuilder = ddc::SplineBuilder2D<
            Kokkos::DefaultExecutionSpace,
            typename Kokkos::DefaultExecutionSpace::memory_space,
            PolarBSplinesTor1,
            BSplinesTor2,
            PolarGridTor1,
            GridTor2,
            ddc::SplineBuilderClosure::GREVILLE, // boundary at rho=rhomin
            ddc::SplineBuilderClosure::GREVILLE, // boundary at rho=rhomax
            SplineTor2Closure,
            SplineTor2Closure,
            ddc::SplineSolver::LAPACK>;
    using PolarSplineTor2DEvaluator = ddc::SplineEvaluator2D<
            Kokkos::DefaultExecutionSpace,
            typename Kokkos::DefaultExecutionSpace::memory_space,
            PolarBSplinesTor1,
            BSplinesTor2,
            PolarGridTor1,
            GridTor2,
            ddc::NullExtrapolationRule, // boundary at rho=rhomin
            ddc::ConstantExtrapolationRule<Tor1, Tor2>, // boundary at rho=rhomax
            ddc::PeriodicExtrapolationRule<Tor2>,
            ddc::PeriodicExtrapolationRule<Tor2>>;
    using PolarCurvilinear2DToRZ
            = DiscretePoloidalCSSplineMapping<R, Z, PolarSplineTor2DEvaluator, Tor1, Tor2>;
    using PoissonSolver = PolarSplineFEMPoissonLikeSolver<
            PolarGridTor1,
            GridTor2,
            PolarBSplinesTor1Tor2,
            PolarSplineTor2DBuilder,
            PolarSplineTor2DEvaluator,
            PolarCurvilinear2DToRZ>;

    using PolarSplineEval = PolarSplineEvaluator<
            Kokkos::DefaultExecutionSpace,
            Kokkos::DefaultExecutionSpace::memory_space,
            PolarBSplinesTor1Tor2,
            ddc::NullExtrapolationRule>;


private:
    ddc::NullExtrapolationRule m_centre_bound;
    SplineTor2DBuilder const& m_spline_builder_tor2d;
    SplineTor2DEvaluator const& m_spline_evaluator_tor2d;
    PolarSplineEval m_polar_spline_evaluator;
    std::unique_ptr<PolarSplineTor2DBuilder> m_polar_spline_builder_tor2d;
    PolarSplineTor2DEvaluator m_polar_spline_evaluator_tor2d;
    IdxRange<PolarGridTor1, GridTor2> m_idx_range_interpolation_grid;
    IdxRange<PolarGridTor1, GridTor2> m_idxrange_glob_singular_point;
    std::unique_ptr<PoissonSolver> m_poisson_solver;
    DVectorFieldMem<IdxRange<PolarBSplinesTor1, BSplinesTor2>, VectorIndexSet<R, Z>>
            m_RZ_spline_coord_alloc;


public:
    /**
     * @brief Build the PolarSplineFEMAdapter.
     *
     * @param[in] mapping
     *      The mapping from tor1/tor2 to R/Z.
     * @param[in] spline_builder_tor2d
     *      A spline builder on the simulation grid.
     * @param[in] spline_evaluator_tor2d
     *      A spline evaluator on the simulation grid.
     * @param[in] max_iter
     *      The maximum number of iterations possible for the batched CSR solver.
     * @param[in] res_tol
     *      The residual tolerance for the batched CSR solver. Be careful! the relative residual
     *      provided here, will be used as "implicit residual" in ginkgo solver.
     * @param[in] batch_solver_logger
     *      Indicates whether log information such as the residual and the number of iterations
     *      should be monitored.
     * @param[in] preconditioner_max_block_size
     *      The maximum size of the Jacobi preconditioner used by the batched CSR solver.
     */
    PolarSplineFEMAdapter(
            Curvilinear2DToRZ const& mapping,
            SplineTor2DBuilder const& spline_builder_tor2d,
            SplineTor2DEvaluator const& spline_evaluator_tor2d,
            std::optional<int> max_iter = std::nullopt,
            std::optional<double> res_tol = std::nullopt,
            std::optional<bool> batch_solver_logger = std::nullopt,
            std::optional<int> preconditioner_max_block_size = std::nullopt);

    /**
     * @brief Update the coefficients @f$ alpha @f$ and @f$ beta @f$ that define the equation.
     * @param[in] alpha
     *      The @f$ \alpha @f$ function in the definition of the Poisson-like equation defined
     *      at the grid points.
     * @param[in] beta
     *      The @f$ \beta @f$ function in the definition of the Poisson-like equation defined
     *      at the grid points.
     */
    void update_coefficients(DConstField<IdxRangeTor2D> alpha, DConstField<IdxRangeTor2D> beta);

    /**
     * @brief Solve the Poisson-like equation.
     *
     * This operator uses the other operator () and returns the values on
     * the grid of the solution @f$\phi@f$.
     *
     * @param[inout] phi
     *      The values of the solution @f$\phi@f$ on the grid.
     * @param[in] rhs
     *      The rhs @f$ \rho@f$ of the Poisson-like equation on the grid.
     */
    void operator()(DFieldTor2D phi, DConstFieldTor2D rhs) const;

    /**
     * @brief Private method to get R and Z on the extended grid used for the polar splines.
     *
     * @param[in] mapping
     *      The mapping describing R and Z.
     * @param[out] coords
     *      The values of R and Z on the extended grid used for the polar splines.
     */
    void get_RZ_on_polar_grid(
            Curvilinear2DToRZ const& mapping,
            DVectorField<IdxRange<PolarGridTor1, GridTor2>, VectorIndexSet<R, Z>> coords) const;
};
