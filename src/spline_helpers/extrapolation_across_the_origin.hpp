#pragma once
#include <array>
#include <cstddef>
#include <vector>

#include "ddc_alias_inline_functions.hpp"
#include "ddc_aliases.hpp"
#include "geometry_tokamaxi.hpp"
#include "math_tools.hpp"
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
     */
    AcrossTheOriginExtrapolationRule() : m_rmin(ddc::discrete_space<BSplinesR>().rmin())
    {
        assert(m_rmin != -m_rmin);
        std::vector<Coord<R>> r_break_points({Coord<R>(-m_rmin), Coord<R>(m_rmin)});
        if (!ddc::is_discrete_space_initialized<BSplinesRAcrossOrigin>()) {
            ddc::init_discrete_space<BSplinesRAcrossOrigin>(r_break_points);
        } else {
            // Check that the class has not been used twice with incompatible interpolation domains.
            assert(Coord<R>(-m_rmin)
                   == ddc::coordinate(ddc::discrete_space<BSplinesRAcrossOrigin>()
                                              .break_point_domain()
                                              .front()));
            assert(Coord<R>(m_rmin)
                   == ddc::coordinate(
                           ddc::discrete_space<BSplinesRAcrossOrigin>().break_point_domain().front()
                           + 1));
        }
        m_idx_range_bspl_r = ddc::discrete_space<BSplinesRAcrossOrigin>().full_domain().take_first(
                IdxStep<BSplinesRAcrossOrigin>((BSplinesR::degree() + 1) / 2));
        m_idx_range_bspl_theta = ddc::discrete_space<BSplinesTheta>().full_domain();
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
    template <class CoordType, class IdxRangeBSplines, class Layout, class MemorySpace>
    KOKKOS_FUNCTION double operator()(
            CoordType coord_extrap,
            DConstField<IdxRangeBSplines, Layout, MemorySpace> const spline_coef) const
    {
        static_assert(ddc::in_tags_v<BSplinesR, ddc::to_type_seq_t<IdxRangeBSplines>>);
        static_assert(ddc::in_tags_v<BSplinesTheta, ddc::to_type_seq_t<IdxRangeBSplines>>);
        static_assert(ddc::in_tags_v<R, ddc::to_type_seq_t<CoordType>>);
        static_assert(ddc::in_tags_v<Theta, ddc::to_type_seq_t<CoordType>>);

        constexpr std::size_t n_derivs = BSplinesR::degree() / 2;
        constexpr std::size_t n_basis_r = BSplinesR::degree() + 1;

        // Initialise memory for radial bspline values at the boundary
        std::array<double, (BSplinesR::degree() + 1) * (n_derivs + 1)>
                across_the_origin_bspline_r_at_r0_mem;
        std::array<double, n_basis_r*(n_derivs + 1)> bspline_r_mem;

        Span2D<double> across_the_origin_bspline_r_at_r0(
                across_the_origin_bspline_r_at_r0_mem.data(),
                BSplinesR::degree() + 1,
                n_derivs + 1);
        Span2D<double> bspline_r(bspline_r_mem.data(), n_basis_r, n_derivs + 1);

        // Evaluate radial bsplines at the boundary
        ddc::discrete_space<BSplinesRAcrossOrigin>()
                .eval_basis_and_n_derivs(across_the_origin_bspline_r_at_r0, m_rmin, n_derivs);
        ddc::discrete_space<BSplinesR>().eval_basis_and_n_derivs(bspline_r, m_rmin, n_derivs);

        // Initialise memory for radial and poloidal bspline values at the
        // coordinate
        std::array<double, n_basis_r> across_the_origin_bspline_r_at_coord_mem;
        std::array<double, BSplinesTheta::degree() + 1> bspline_theta_at_coord_mem;
        Span1D<double> across_the_origin_bspline_r_at_coord(
                across_the_origin_bspline_r_at_coord_mem.data(),
                n_basis_r);
        Span1D<double> bspline_theta_at_coord(
                bspline_theta_at_coord_mem.data(),
                BSplinesTheta::degree() + 1);

        std::array<double, BSplinesTheta::degree() + 1> bspline_theta_at_neg_coord_mem;
        Span1D<double> bspline_theta_at_neg_coord(
                bspline_theta_at_neg_coord_mem.data(),
                BSplinesTheta::degree() + 1);

        // Evaluate radial and poloidal bsplines at the coordinate
        Coord<R> coord_extrap_r(coord_extrap);
        Coord<Theta> coord_extrap_theta(coord_extrap);
        [[maybe_unused]] Idx<BSplinesRAcrossOrigin> iro0
                = ddc::discrete_space<BSplinesRAcrossOrigin>()
                          .eval_basis(across_the_origin_bspline_r_at_coord, coord_extrap_r);
        Idx<BSplinesTheta> itheta_min
                = ddc::discrete_space<BSplinesTheta>()
                          .eval_basis(bspline_theta_at_coord, coord_extrap_theta);

        // Evaluate radial and poloidal bsplines at the equivalent coordinate from across the origin
        Coord<Theta> coord_extrap_theta_at_neg(
                coord_extrap_theta + ddc::discrete_space<BSplinesTheta>().length() * 0.5);
        ddcHelper::restrict_to_bspline_domain<BSplinesTheta>(coord_extrap_theta_at_neg);
        Idx<BSplinesTheta> itheta_min_at_neg_coord
                = ddc::discrete_space<BSplinesTheta>()
                          .eval_basis(bspline_theta_at_neg_coord, coord_extrap_theta_at_neg);

        // Initialise memory for spline coefficients
        std::array<double, n_basis_r*(BSplinesTheta::degree() + 1)> across_the_origin_coeffs_mem;
        Span2D<double> across_the_origin_coeffs(
                across_the_origin_coeffs_mem.data(),
                n_basis_r,
                BSplinesTheta::degree() + 1);

        KOKKOS_ASSERT(iro0 == m_idx_range_bspl_r.front());

        // Get offset to avoid mixing Idx and IdxStep indexing of spline_coef
        IdxStep<BSplinesTheta> itheta_offset
                = itheta_min - get_idx_range<BSplinesTheta>(spline_coef).front();
        IdxStep<BSplinesTheta> itheta_offset_at_neg_coord
                = itheta_min_at_neg_coord - get_idx_range<BSplinesTheta>(spline_coef).front();

        // Calculate the value by finding the coefficients for the B-Splines which
        // cross the origin and evaluating the associated splines
        double result = 0.;
        for (IdxStep<BSplinesTheta> itheta(0);
             itheta < IdxStep<BSplinesTheta>(BSplinesTheta::degree() + 1);
             ++itheta) {
            double radial_value(0.0);
            for (std::size_t ir(0); ir < n_derivs + 1; ++ir) {
                double new_coeff_local = 0.0; // c_ij calculated from (r_0, theta)
                double new_coeff_neg = 0.0; // c_ij calculated from (-r_0, theta+pi)
                int bspl_max_r(
                        BSplinesR::is_uniform()
                                ? n_basis_r // Open knot sequence
                                : ir + 1 // Closed knot sequence \partial^ir+n B_r(r_0) = 0
                );
                // c_{ir,itheta}' = [\sum_i\sum_j c_ij \partial_r^{ir} B_i(r_0)
                //                   - \sum_i c_ij' \partial_r^{ir} B_{i}'(r_0)) /
                for (int j(0); j < bspl_max_r; ++j) {
                    new_coeff_local += bspline_r(j, ir)
                                       * spline_coef(IdxStep<BSplinesR>(j), itheta + itheta_offset);
                    new_coeff_neg += bspline_r(j, ir)
                                     * spline_coef(
                                             IdxStep<BSplinesR>(j),
                                             itheta + itheta_offset_at_neg_coord);
                }
                for (int j(0); j < ir; ++j) {
                    // \partial_r^{ir} B_j'(r_0)
                    double ir_deriv_B_j_r0
                            = across_the_origin_bspline_r_at_r0(BSplinesR::degree() - j, ir);
                    // at (r_0, theta)
                    new_coeff_local -= ir_deriv_B_j_r0
                                       * across_the_origin_coeffs(BSplinesR::degree() - j, itheta);
                    // at (-r_0, theta)
                    new_coeff_neg -= ir_deriv_B_j_r0 * across_the_origin_coeffs(j, itheta);
                }
                // Get the new coeff in front of the across the origin B-Splines
                across_the_origin_coeffs(BSplinesR::degree() - ir, itheta) = new_coeff_local;
                across_the_origin_coeffs(ir, itheta) = new_coeff_neg;
                // \partial_r^{ir} B_ir'(r_0)
                double ir_deriv_B_ir_r0
                        = across_the_origin_bspline_r_at_r0(BSplinesR::degree() - ir, ir);
                if (Kokkos::fabs(ir_deriv_B_ir_r0) > 1e-14) {
                    across_the_origin_coeffs(BSplinesR::degree() - ir, itheta) /= ir_deriv_B_ir_r0;
                    across_the_origin_coeffs(ir, itheta) /= ir_deriv_B_ir_r0;
                } else {
                    across_the_origin_coeffs(BSplinesR::degree() - ir, itheta) = 0.0;
                    across_the_origin_coeffs(ir, itheta) = 0.0;
                }
                // Include information from both sides of O-point
                radial_value
                        += across_the_origin_coeffs(BSplinesR::degree() - ir, itheta)
                                   * across_the_origin_bspline_r_at_coord(BSplinesR::degree() - ir)
                                   * bspline_theta_at_coord(itheta)
                           + across_the_origin_coeffs(ir, itheta)
                                     * across_the_origin_bspline_r_at_coord(ir)
                                     * bspline_theta_at_neg_coord(itheta);
            }
            result += radial_value;
        }
        return result;
    }
};
