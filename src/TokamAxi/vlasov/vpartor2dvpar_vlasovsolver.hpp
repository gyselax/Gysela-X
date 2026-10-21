// SPDX-License-Identifier: MIT

#pragma once

#include "advection_field_parallel.hpp"
#include "advection_field_tor2d.hpp"
#include "advection_field_vpar.hpp"
#include "aliases_coordtransform_tokamaxi.hpp"
#include "bsl_advection_1d.hpp"
#include "bsl_advection_polar.hpp"
#include "euler.hpp"
#include "ivlasovsolver.hpp"
#include "mpi_layout_tokamaxi.hpp"
#include "mpitransposealltoall.hpp"
#include "polar_foot_finder.hpp"
#include "rk2.hpp"

namespace vlasov_vpar2dvpar {
using Mapping2D = Curvilinear2DToRZ;
using IdxRangeB = IdxRangeTor2D;
using IdxRangeSpTor2DMuAdvecVpar
        = ddc::replace_dim_of_t<IdxRangeSpTor2DV2D, GridVpar, ddc::Deriv<Vpar>>;

using AdvecFieldVpar = AdvectionFieldVpar<
        ToroidalAxiToCartesianMapping,
        IdxRangeTor2D,
        IdxRangeSpTor2DV2D,
        IdxRangeTor2D>;

using AdvectionVpar = BslAdvection1D<
        GridVpar,
        IdxRangeSpTor2DV2D,
        IdxRangeSpTor2DV2D,
        SplineVparInterpolator,
        SplineVparInterpolator,
        EulerBuilder>;

using AdvecFieldTor2D = AdvectionFieldTor2D<
        ToroidalAxiToCartesianMapping,
        IdxRangeTor2D,
        IdxRangeSpV2DTor2D,
        IdxRangeTor2D>;

using IdxRangeAdvecTor2D = IdxRangeSpV2DTor2D;
using SplineTor2DFootFinder = PolarFootFinder<
        FootFindingSpace::LOGICAL,
        AdvectionFieldSpace::LOGICAL,
        Mapping2D,
        IdxRangeAdvecTor2D,
        RK2Builder,
        SplineTor2DInterpolator>;
using AdvectionTor2D
        = BslAdvectionPolar<SplineTor2DFootFinder, Mapping2D, SplineTor2DFDistribInterpolator>;

using AdvecFieldParallel = AdvectionFieldParallel<
        ToroidalAxiToCartesianMapping,
        IdxRangeTor2D,
        IdxRangeSpV2DTor2D,
        IdxRangeTor2D>;
using AdvectionParallel = BslAdvection1D<
        GridTor2,
        IdxRangeSpV2DTor2D,
        IdxRangeSpV2DTor2D,
        SplineTor2Interpolator,
        SplineTor2Interpolator,
        RK2Builder>;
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
    vlasov_vpar2dvpar::AdvecFieldVpar const& m_advectionfield_vpar;
    vlasov_vpar2dvpar::AdvectionVpar const& m_advection_vpar;
    MPITransposeAllToAll<Tor2DSplit, V2DSplit> const& m_transpose;
    vlasov_vpar2dvpar::AdvecFieldTor2D const& m_advectionfield_tor2d;
    vlasov_vpar2dvpar::AdvectionTor2D const& m_advection_tor2d;
    vlasov_vpar2dvpar::AdvecFieldParallel const& m_advectionfield_parallel;
    vlasov_vpar2dvpar::AdvectionParallel const& m_advection_parallel;
    Curvilinear2DToRZ m_mapping_tor2d_to_RZ;
    bool const& m_separated_parallel_advection;
    IdxRangeTor1 m_idx_range_tor1adv;

public:
    /**
     * @brief Creates an instance of the split vlasov solver class.
     * @param[in] mappin2d 2D mapping
     * @param[in] advectionfield_vpar Advection field operator in vpar direction.
     * @param[in] advection_vpar Advection operator in vpar direction.
     * @param[in] transpose A MPI transpose operator to move between layouts.
     * @param[in] advectionfield_tor2d Advection field operator in (tor1,tor2) direction.
     * @param[in] advection_tor2d Advection operator in (tor1,tor2) direction.
     * @param[in] advectionfield_parallel Advection field operator in parallel direction.
     * @param[in] advection_parallel Advection operator in parallel direction.
     * @param[in] idx_range_tor1adv The toroidal index range of the advected elements of the distribution function.
     */
    VparTor2DVparVlasovSolver(
            vlasov_vpar2dvpar::AdvecFieldVpar const& advectionfield_vpar,
            vlasov_vpar2dvpar::AdvectionVpar const& advection_vpar,
            MPITransposeAllToAll<Tor2DSplit, V2DSplit> const& transpose,
            vlasov_vpar2dvpar::AdvecFieldTor2D const& advectionfield_tor2d,
            vlasov_vpar2dvpar::AdvectionTor2D const& advection_tor2d,
            vlasov_vpar2dvpar::AdvecFieldParallel const& advectionfield_parallel,
            vlasov_vpar2dvpar::AdvectionParallel const& advection_parallel,
            Curvilinear2DToRZ const& mapping_tor2d_to_RZ,
            bool const& separated_parallel_advection,
            IdxRangeTor1 idx_range_tor1adv);

    ~VparTor2DVparVlasovSolver() override = default;

    /**
     * @brief Solves a Vlasov equation on a timestep dt.
     *
     * @param[in, out] fdistribu_sptor2Dv2D_tor2Dsplit value of the distribution function distributed in tor2D direction.
     * @param[in, out] fdistribu_buffer_sptv2Dtor2D_v2Dsplit buffer used to temporary store the distribution function distributed in v2D direction.
     * @param[in] gradPhi_cov_tor2Dsplit The gradient of the electrostatic potential, distributed in space.
     * @param[in] grad_gyroPhi_cov_v2Dsplit The gradient of the electrostatic potential, distributed in velocity.
     * @param[in] dt The timestep.
     * @param[in, out] timers An object containing timers.
     *
     */
    void operator()(
            DFieldSpTor2DV2D const fdistribu_sptor2Dv2D_tor2Dsplit,
            DFieldSpV2DTor2D const fdistribu_buffer_spv2Dtor2D_v2Dsplit,
            DVectorConstFieldSpTor2DMu_cov const gradPhi_cov_tor2Dsplit,
            DVectorConstFieldSpMuTor2D_cov const gradPhi_cov_v2Dsplit,
            double dt,
            Timers& timers) const override;
};
