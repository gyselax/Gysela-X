// SPDX-License-Identifier: MIT
#pragma once

#include <ddc/ddc.hpp>

#include "geometry_tokamaxi.hpp"

/**
 * @brief Krook operator acting in an outer radial buffer region
 *        (Available for kinetic electrons only).
 *
 * Numerical relaxation layer near the outer radial boundary, used to damp
 * errors emerging close to the edge. It has no physical Scrape-Off Layer meaning.
 * In fortran code, it is activated using SOL = true. Here, no reference to SOL is
 * made to avoid confusing numerics with physics.
 *
 * Solves, at the RHS of the Vlasov equation,
 *   @f$ \partial_t f_s = -\nu_s(\rho) \ ( f_s - f_{eq,s} ) @f$
 * whose exact solution over a time step dt is
 *   @f$ f_s(t+dt) = e^{-\nu_s dt} f_s(t) + (1 - e^{-\nu_s dt}) f_{eq,s} @f$.
 *
 * The relaxation rate is localised radially by a tanh mask:
 *   @f$ \nu_s(\rho) = \max\left(0,\ \nu_{0,s} \, M(\rho)\right) @f$,
 *   @f$ M(\rho) = \frac{1}{2}\left[1 + \tanh\left(\frac{\rho/a - \rho_c}{w}\right)\right] @f$
 * with @f$ a @f$ the minor radius, @f$ \rho_c @f$ the (normalised) centre of the
 * buffer transition and @f$ w @f$ its width.
 *
 * The relaxation rate nu_s(rho) is uniform in theta (and in velocity):
 * all poloidal points at a given radius are damped at the same rate.
 * The target f_eq may still depend on theta, so its poloidal structure
 * is preserved while fluctuations around it are damped.
 *
 * Correspondence with the Fortran krook_operator_class (SOL = .true.):
 *  - buffer_krook_coeff <-> SOL_krook_coeff
 *  - buffer_rho_center  <-> SOL_separatrix
 *  - buffer_width       <-> SOL_stiffness
 *
 * Restrictions with respect to the Fortran version:
 *  - only the SOL-type mask (no LIM, no read_pulse_profile);
 *  - only kinetic electrons (electron_type = 1), hence f_target = f_eq
 *  - It assumes uniform mask in poloidal direction
 */
class KrookRadialBuffer
{
public:
    using IdxRangeSpTor1 = IdxRange<Species, GridTor1>;
    using IdxSpTor1 = Idx<Species, GridTor1>;
    using DFieldMemSpTor1 = DFieldMem<IdxRangeSpTor1>;
    using DFieldSpTor1 = DField<IdxRangeSpTor1>;
    using DConstFieldSpTor1 = DConstField<IdxRangeSpTor1>;

    using IdxRangeRho = IdxRange<GridTor1>;
    using IdxRho = Idx<GridTor1>;
    using DFieldMemRho = DFieldMem<IdxRangeRho>;
    using DFieldRho = DField<IdxRangeRho>;
    using DConstFieldRho = DConstField<IdxRangeRho>;

private:
    /// Radial tanh mask M(rho) (global radial range)
    DFieldMemRho m_buffer_mask_alloc;

    /// Krook coefficient nu_s(rho) = max(0, buffer_krook_coeff(s) * M(rho))
    DFieldMemSpTor1 m_krook_coef_alloc;

    /// Target distribution function f_eq 
    DConstFieldSpTor2DV2D m_fdistribu_eq;

public:
    /**
     * @brief Compute the radial buffer tanh mask
     *   M(rho) = 1 - 0.5 * (1 - tanh((rho - buffer_rho_center)/buffer_width)).
     * @param[out] buffer_mask       The radial mask.
     * @param[in]  buffer_rho_center Normalised centre of the tanh transition (M = 0.5).
     * @param[in]  buffer_width      Width of the tanh transition, > 0.
     */
    static void compute_buffer_mask(
            DFieldRho buffer_mask,
            double buffer_rho_center,
            double buffer_width);

    /**
     * @brief Compute nu_s(rho) = max(0, buffer_krook_coeff(s) * M(rho)).
     * @param[out] krook_coef         Krook coefficient on (Species, rho).
     * @param[in]  buffer_mask        Radial mask M(rho).
     * @param[in]  buffer_krook_coeff Amplitude of the Krook coefficient per species.
     */
    static void compute_krook_coef(
            DFieldSpTor1 krook_coef,
            DConstFieldRho buffer_mask,
            host_t<DConstFieldSp> buffer_krook_coeff);

    /**
     * @brief Construct the radial buffer Krook operator (equivalent of krook_init).
     * @param[in] idxrange_sp_rho    Global (Species, rho) index range.
     * @param[in] buffer_krook_coeff Amplitude of the Krook coefficient per species.
     * @param[in] buffer_rho_center  Normalised centre of the tanh transition.
     * @param[in] buffer_width       Width of the tanh transition (> 0).
     * @param[in] fdistribu_eq       Target distribution f_eq, on the same local
     *                               index range as the distributed f.
     */
    KrookRadialBuffer(
            IdxRangeSpTor1 idxrange_sp_rho,
            host_t<DConstFieldSp> buffer_krook_coeff,
            double buffer_rho_center,
            double buffer_width,
            DConstFieldSpTor2DV2D fdistribu_eq);

    ~KrookRadialBuffer() = default;

    /**
     * @brief Apply the Krook operator over dt (equivalent of krook_advance in fortran code):
     *   f <- exp(-nu dt) f + (1 - exp(-nu dt)) f_eq
     * @param[in,out] fdistribu_sptor2Dv2D_tor2Dsplit Distribution function (distributed in space).
     * @param[in]     dt Time step.
     */
    void operator()(DFieldSpTor2DV2D fdistribu_sptor2Dv2D_tor2Dsplit, double dt) const;

    /// Krook coefficient nu_s(rho), for diagnostics.
    DConstFieldSpTor1 get_krook_coef() const
    {
        return get_const_field(m_krook_coef_alloc);
    }

    /// Radial buffer mask M(rho), for diagnostics.
    DConstFieldRho get_buffer_mask() const
    {
        return get_const_field(m_buffer_mask_alloc);
    }
};
