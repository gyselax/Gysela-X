#pragma once
#include <array>
#include <cstddef>
#include <vector>

#include "ddc_alias_inline_functions.hpp"
#include "ddc_aliases.hpp"
#include "geometry_tokamaxi.hpp"
#include "view.hpp"

/**
 * @brief An extrapolation rule for the area surrounding the origin of a poloidal domain.
 *
 * An extrapolation rule that can be used to approximate a function defined on a
 * polar domain with no knots at the O-point. In this case the spline domain is
 * a ring and an extrapolation rule is used to evaluate the approximation inside
 * the ring (r<r_min). This rule uses basis splines which cross the O-point to
 * provide a solution with D well-defined derivatives at the origin (@f$C^D@f$),
 * and (D-1)/2 well-defined derivatives at r=r_min (@f$C^{\lfloor D/2
 * \rfloor}@f$).
 */
template <class BSplinesR, class BSplinesTheta>
struct AcrossTheOriginExtrapolationRule
{
    static_assert(BSplinesR::degree() % 2 == 1);
    static_assert(BSplinesTheta::is_periodic());

private:
    using R = typename BSplinesR::continuous_dimension_type;
    using Theta = typename BSplinesTheta::continuous_dimension_type;

public:
    /**
     * @brief The type of the basis spline elements which traverse the origin.
     *
     * This type should be private but isn't due to cuda restrictions.
     */
    struct BSplinesRAcrossOrigin : ddc::NonUniformBSplines<R, BSplinesR::degree()>
    {
    };

private:
    Coord<R> m_rmin;
    IdxRange<BSplinesRAcrossOrigin> m_idx_range_bspl_r;
    IdxRange<BSplinesTheta> m_idx_range_bspl_theta;

public:
    /**
     * @brief Construct an extrapolation rule to evaluate at r<rmin.
     *
     * @param[in] rmin The minimum radius of the ring where the spline is defined.
     */
    AcrossTheOriginExtrapolationRule(Coord<R> rmin) : m_rmin(rmin)
    {
        if (rmin != -rmin) {
            std::vector<Coord<R>> r_break_points({Coord<R>(-rmin), Coord<R>(rmin)});
            ddc::init_discrete_space<BSplinesRAcrossOrigin>(r_break_points);
            m_idx_range_bspl_r
                    = ddc::discrete_space<BSplinesRAcrossOrigin>().full_domain().take_first(
                            IdxStep<BSplinesRAcrossOrigin>((BSplinesR::degree() + 1) / 2));
            m_idx_range_bspl_theta = ddc::discrete_space<BSplinesTheta>().full_domain();
        }
    }

    /**
     * @brief Get the value of the function on B-splines at a coordinate outside
     * the domain.
     *
     * @param[in] coord_extrap The coordinate where we want to evaluate the
     * function on B-splines.
     * @param[in] spline_coef The coefficients of the function on B-splines.
     *
     * @return A double with the value of the function, approximated on B-splines,
     * evaluated at the coordinate.
     */
    template <class CoordType, class BSplines1, class BSplines2, class Layout, class MemorySpace>
    KOKKOS_FUNCTION double operator()(
            CoordType coord_extrap,
            ddc::ChunkSpan<
                    double const,
                    ddc::DiscreteDomain<BSplines1, BSplines2>,
                    Layout,
                    MemorySpace> const spline_coef) const
    {
        static_assert((ddc::in_tags_v<R, ddc::to_type_seq_t<CoordType>>)&&(
                ddc::in_tags_v<Theta, ddc::to_type_seq_t<CoordType>>));

        constexpr std::size_t n_derivs = BSplinesR::degree() / 2;

        // Initialise memory for radial bspline values at the boundary
        std::array<double, (BSplinesR::degree() + 1) * (n_derivs + 1)>
                across_the_origin_bspline_r_mem;
        std::array<double, (BSplinesR::degree() + 1) * (n_derivs + 1)> bspline_r_mem;

        Span2D<double> across_the_origin_bspline_r(
                across_the_origin_bspline_r_mem.data(),
                BSplinesR::degree() + 1,
                n_derivs + 1);
        Span2D<double> bspline_r(bspline_r_mem.data(), BSplinesR::degree() + 1, n_derivs + 1);

        // Evaluate radial bsplines at the boundary
        ddc::discrete_space<BSplinesRAcrossOrigin>()
                .eval_basis_and_n_derivs(across_the_origin_bspline_r, m_rmin, n_derivs);
        ddc::discrete_space<BSplinesR>().eval_basis_and_n_derivs(bspline_r, m_rmin, n_derivs);

        // Initialise memory for radial and poloidal bspline values at the
        // coordinate
        std::array<double, BSplinesR::degree() + 1> across_the_origin_bspline_r_at_coord_mem;
        std::array<double, BSplinesR::degree() + 1> across_the_origin_bspline_r_at_neg_coord_mem;
        std::array<double, BSplinesTheta::degree() + 1> bspline_theta_at_coord_mem;

        Span1D<double> across_the_origin_bspline_r_at_coord(
                across_the_origin_bspline_r_at_coord_mem.data(),
                BSplinesR::degree() + 1);
        Span1D<double> across_the_origin_bspline_r_at_neg_coord(
                across_the_origin_bspline_r_at_neg_coord_mem.data(),
                BSplinesR::degree() + 1);
        Span1D<double> bspline_theta_at_coord(
                bspline_theta_at_coord_mem.data(),
                BSplinesTheta::degree() + 1);

        // Evaluate radial and poloidal bsplines at the coordinate
        Idx<BSplinesRAcrossOrigin> iro0
                = ddc::discrete_space<BSplinesRAcrossOrigin>()
                          .eval_basis(across_the_origin_bspline_r_at_coord, Coord<R>(coord_extrap));
        ddc::discrete_space<BSplinesRAcrossOrigin>()
                .eval_basis(across_the_origin_bspline_r_at_neg_coord, Coord<R>(-coord_extrap));
        Idx<BSplinesTheta> itheta_min
                = ddc::discrete_space<BSplinesTheta>()
                          .eval_basis(bspline_theta_at_coord, Coord<Theta>(coord_extrap));

        // Initialise memory for spline coefficients
        std::array<double, (BSplinesR::degree() + 1) * (BSplinesTheta::degree() + 1)>
                across_the_origin_coeffs_mem;
        Span2D<double> across_the_origin_coeffs(
                across_the_origin_coeffs_mem.data(),
                BSplinesR::degree() + 1,
                BSplinesTheta::degree() + 1);

        KOKKOS_ASSERT(iro0 == m_idx_range_bspl_r.front());

        Idx<BSplinesR> ir0 = get_idx_range<BSplinesR>(spline_coef).front();
        IdxStep<BSplinesTheta> itheta_offset
                = itheta_min - get_idx_range<BSplinesTheta>(spline_coef).front();

        // Calculate the value by finding the coefficients for the B-Splines which
        // cross the origin and evaluating the associated splines
        double result = 0.;
        for (IdxStep<BSplinesTheta> itheta(0);
             itheta < IdxStep<BSplinesTheta>(BSplinesTheta::degree() + 1);
             ++itheta) {
            double radial_value(0.0);
            for (std::size_t ir(0); ir < n_derivs + 1; ++ir) {
                double new_coeff = 0.0;
                int bspl_max_r(BSplinesR::is_uniform() ? (BSplinesR::degree() + 1) : ir + 1);
                for (int j(0); j < bspl_max_r; ++j) {
                    new_coeff += bspline_r(j, ir)
                                 * spline_coef(IdxStep<BSplinesR>(j), itheta + itheta_offset);
                }
                // new_coeff = ir-th derivative of the spline in r
                for (int j(0); j < ir; ++j) {
                    new_coeff -= across_the_origin_bspline_r(BSplinesR::degree() - j, ir)
                                 * across_the_origin_coeffs(j, itheta);
                }
                // Get the new coeff in front of the across the origin B-Splines
                across_the_origin_coeffs(ir, itheta) = new_coeff;
                if (Kokkos::fabs(across_the_origin_bspline_r(BSplinesR::degree() - ir, ir))
                    > 1e-14) {
                    across_the_origin_coeffs(ir, itheta)
                            /= across_the_origin_bspline_r(BSplinesR::degree() - ir, ir);
                } else {
                    across_the_origin_coeffs(ir, itheta) = 0.0;
                }
                // Include information from both sides of O-point
                radial_value
                        += across_the_origin_coeffs(ir, itheta)
                           * (across_the_origin_bspline_r_at_coord(BSplinesR::degree() - ir)
                              + across_the_origin_bspline_r_at_neg_coord(BSplinesR::degree() - ir))
                           * bspline_theta_at_coord(itheta);
            }
            result += radial_value;
        }
        return result;
    }
};
