// SPDX-License-Identifier: MIT

#pragma once

#include "advection_field_rhotheta.hpp"
#include "advection_field_vpar.hpp"
#include "bsl_advection_1d.hpp"
#include "bsl_advection_polar.hpp"
#include "euler.hpp"
#include "geometry.hpp"
#include "ivlasovsolver.hpp"
#include "mpitransposealltoall.hpp"
#include "rk4.hpp"
#include "spline_polar_foot_finder.hpp"

namespace vlasov_vpar2dvpar {
using Mapping2D = Curvilinear2DToRZ;
using IdxRangeB = IdxRangeTor2D;
using IdxRangeAdvecVpar = IdxRangeSpTor2DV2D;
using IdxRangeSpTor2DMuAdvecVpar
        = ddc::replace_dim_of_t<IdxRangeSpTor2DV2D, GridVpar, ddc::Deriv<Vpar>>;

using AdvecFieldVpar = AdvectionFieldVpar<Mapping2D, IdxRangeB, IdxRangeAdvecVpar>;
using AdvectionVpar = BslAdvection1D<
        GridVpar,
        IdxRangeSpTor2DV2D,
        IdxRangeSpTor2DV2D,
        SplineVparBuilder,
        SplineVparEvaluator,
        EulerBuilder>;

using IdxRangeAdvecTor2D = IdxRangeSpV2DTor2D;
using LogicalToPseudoPhysicalMapping = CircularToCartesian<Tor1, Tor2, X_pC, Y_pC>;
using SplineTor2DFootFinder = SplinePolarFootFinder<
        IdxRangeAdvecTor2D,
        RK4Builder,
        Mapping2D,
        LogicalToPseudoPhysicalMapping,
        SplineTor2DBuilder,
        SplineTor2DEvaluator>;
using AdvecFieldTor2D = AdvectionFieldRhoTheta<Mapping2D, IdxRangeB, IdxRangeAdvecTor2D>;
using AdvectionTor2D = BslAdvectionPolar<
        SplineTor2DFootFinder,
        Mapping2D,
        PreallocatableSplineInterpolator2D<
                SplineTor2DBuilder,
                SplineTor2DEvaluator,
                IdxRangeAdvecTor2D>>;
} // namespace vlasov_vpar2dvpar

/**
 * @brief A class that solves a Vlasov equation using Strang's splitting
 * on an MPI distributed mesh.
 *
 * The Vlasov equation is split into three steps
 *   - dt/2 vpar advection
 *   - dt tor2d (tor1,tor2) advection
 *   - dt/2 vpar advection
 */
class VparTor2DVparVlasovSolver : public IVlasovSolver
{
    vlasov_vpar2dvpar::Mapping2D const& m_mapping2d;
    vlasov_vpar2dvpar::AdvecFieldVpar const& m_advectionfield_vpar;
    DConstField<vlasov_vpar2dvpar::IdxRangeSpTor2DMuAdvecVpar> const&
            m_advecfield_vpar_deriv_vpar_min;
    DConstField<vlasov_vpar2dvpar::IdxRangeSpTor2DMuAdvecVpar> const&
            m_advecfield_vpar_deriv_vpar_max;
    vlasov_vpar2dvpar::AdvectionVpar const& m_advection_vpar;
    MPITransposeAllToAll<Tor2DSplit, V2DSplit> const& m_transpose;
    vlasov_vpar2dvpar::AdvecFieldTor2D const& m_advectionfield_tor2d;
    vlasov_vpar2dvpar::AdvectionTor2D const& m_advection_tor2d;

public:
    /**
     * @brief Creates an instance of the split vlasov solver class.
     * @param[in] mappin2d 2D mapping
     * @param[in] advectionfield_vpar Advection field operator in vpar direction.
     * @param[in] advection_vpar Advection operator in vpar direction.
     * @param[in] transpose A MPI transpose operator to move between layouts.
     * @param[in] advectionfield_tor2d Advection field operator in (tor1,tor2) direction.
     * @param[in] advection_tor2d Advection operator in (tor1,tor2) direction.
     */
    VparTor2DVparVlasovSolver(
            vlasov_vpar2dvpar::Mapping2D const& mapping2d,
            vlasov_vpar2dvpar::AdvecFieldVpar const& advectionfield_vpar,
            DConstField<vlasov_vpar2dvpar::IdxRangeSpTor2DMuAdvecVpar> const&
                    advecfield_vpar_deriv_vpar_min,
            DConstField<vlasov_vpar2dvpar::IdxRangeSpTor2DMuAdvecVpar> const&
                    advecfield_vpar_deriv_vpar_max,
            vlasov_vpar2dvpar::AdvectionVpar const& advection_vpar,
            MPITransposeAllToAll<Tor2DSplit, V2DSplit> const& transpose,
            vlasov_vpar2dvpar::AdvecFieldTor2D const& advectionfield_tor2d,
            vlasov_vpar2dvpar::AdvectionTor2D const& advection_tor2d);

    ~VparTor2DVparVlasovSolver() override = default;

    /**
     * @brief Solves a Vlasov equation on a timestep dt.
     *
     * @param[in, out] fdistribu_sptor2Dv2D_tor2Dsplit value of the distribution function distributed in tor2D direction.
     * @param[in] fdistribu_buffer_sptv2Dtor2D_v2Dsplit buffer used to temporary store the distribution function distributed in v2D direction.
     * @param[in] electrostatic_potential The electrostatic potential.
     * @param[in] gradPhi_cov The covariant component of the derivative of the electrostatic potential
     * @param[in] dt The timestep. 
     *
     */
    void operator()(
            DFieldSpTor2DV2D const fdistribu_sptor2Dv2D_tor2Dsplit,
            DFieldSpV2DTor2D const fdistribu_buffer_spv2Dtor2D_v2Dsplit,
            DConstFieldTor2D const electrostatic_potential,
            DVectorConstFieldTor2D_cov const gradPhi_cov,
            double dt) const override;
};
