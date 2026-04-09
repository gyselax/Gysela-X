// SPDX-License-Identifier: MIT

#include "vpartor2dvpar_vlasovsolver.hpp"

using namespace vlasov_vpar2dvpar;

VparTor2DVparVlasovSolver::VparTor2DVparVlasovSolver(
        AdvecFieldVpar const& advectionfield_vpar,
        AdvectionVpar const& advection_vpar,
        MPITransposeAllToAll<Tor2DSplit, V2DSplit> const& transpose,
        AdvecFieldTor2D const& advectionfield_tor2d,
        AdvectionTor2D const& advection_tor2d)
    : m_advectionfield_vpar(advectionfield_vpar)
    , m_advection_vpar(advection_vpar)
    , m_transpose(transpose)
    , m_advectionfield_tor2d(advectionfield_tor2d)
    , m_advection_tor2d(advection_tor2d)
{
}
void VparTor2DVparVlasovSolver::operator()(
        DFieldSpTor2DV2D const fdistribu_sptor2Dv2D_tor2Dsplit,
        DFieldSpV2DTor2D const fdistribu_buffer_spv2Dtor2D_v2Dsplit,
        DConstFieldTor2D const electrostatic_potential,
        DVectorConstFieldTor2D_cov const gradPhi_cov,
        double const dt) const
{
    IdxRange<Species> idxrange_sp(get_idx_range(fdistribu_sptor2Dv2D_tor2Dsplit));
    IdxRangeSpTor2DV2D idxrange_spv2Dtor2D_tor2Dsplit_sp0(
            IdxRange<Species>(idxrange_sp.take_first(IdxStep<Species>(1))),
            IdxRangeTor2DV2D(get_idx_range(fdistribu_sptor2Dv2D_tor2Dsplit)));

    DFieldMemSpTor2DV2D advecfield_tmp1_alloc(
            "advecfield_tmp1 (VparTor2DVparVlasovSolver::operator())",
            idxrange_spv2Dtor2D_tor2Dsplit_sp0);
    DFieldMemSpTor2DV2D advecfield_tmp2_alloc(
            "advecfield_tmp2 (VparTor2DVparVlasovSolver::operator())",
            idxrange_spv2Dtor2D_tor2Dsplit_sp0);

    //------------------------------------------------------
    //  Advection in vpar direction on dt/0.5
    //------------------------------------------------------
    ddc::host_for_each(idxrange_sp, [&](Idx<Species> const isp) {
        IdxRange<Species> idxrange_1sp(isp, IdxStep<Species>(1));

        // --> Cronstructing an advection field on the pre-allocated memory
        IdxRangeSpTor2DV2D idxrange_spv2Dtor2D_tor2Dsplit_1sp(
                idxrange_1sp,
                IdxRangeTor2DV2D(get_idx_range(fdistribu_sptor2Dv2D_tor2Dsplit)));
        DFieldSpTor2DV2D advecfield_vpar(
                advecfield_tmp1_alloc.data_handle(),
                idxrange_spv2Dtor2D_tor2Dsplit_1sp);

        // --> Computation of the advection field for vpar advection
        Kokkos::Profiling::pushRegion("AdvectionCoeffsVpar");
        m_advectionfield_vpar(advecfield_vpar, gradPhi_cov);
        Kokkos::Profiling::popRegion();

        // --> Advection in vpar direction on dt/0.5
        m_advection_vpar(fdistribu_sptor2Dv2D_tor2Dsplit[idxrange_1sp], advecfield_vpar, 0.5 * dt);
    });

    //---------------------------------------------------------------
    // Get the values of allfdistribu on the V2DDistributed layout
    //---------------------------------------------------------------
    MPI_Barrier(MPI_COMM_WORLD);
    ddc::host_for_each(idxrange_sp, [&](Idx<Species> const isp) {
        m_transpose(
                Kokkos::DefaultExecutionSpace(),
                fdistribu_buffer_spv2Dtor2D_v2Dsplit[isp],
                get_const_field(fdistribu_sptor2Dv2D_tor2Dsplit[isp]));
    });

    //---------------------------------------------------------------
    // Advection in (r,theta) direction on dt
    //---------------------------------------------------------------
    ddc::host_for_each(idxrange_sp, [&](Idx<Species> const isp) {
        IdxRange<Species> idxrange_1sp(isp, IdxStep<Species>(1));

        // --> Cronstructing an advection field on the pre-allocated memory
        IdxRangeSpV2DTor2D idxrange_spv2Dtor2D_v2Dsplit_1sp(
                idxrange_1sp,
                IdxRangeV2DTor2D(get_idx_range(fdistribu_buffer_spv2Dtor2D_v2Dsplit)));
        DVectorFieldSpV2DTor2D<Rho, Theta> advecfield_tor2d(
                idxrange_spv2Dtor2D_v2Dsplit_1sp,
                advecfield_tmp1_alloc.data_handle(),
                advecfield_tmp2_alloc.data_handle());

        //--> Computation of the advection field for (r,theta) advection
        Kokkos::Profiling::pushRegion("AdvectionCoeffs2D");
        m_advectionfield_tor2d(advecfield_tor2d, gradPhi_cov);
        Kokkos::Profiling::popRegion();

        // ---> Advection in (r,theta) direction on dt
        m_advection_tor2d(fdistribu_buffer_spv2Dtor2D_v2Dsplit[idxrange_1sp], advecfield_tor2d, dt);
    });

    //---------------------------------------------------------------
    // Get the values of allfdistribu on the Tor2DDistributed layout
    //---------------------------------------------------------------
    MPI_Barrier(MPI_COMM_WORLD);
    ddc::host_for_each(idxrange_sp, [&](Idx<Species> const isp) {
        m_transpose(
                Kokkos::DefaultExecutionSpace(),
                fdistribu_sptor2Dv2D_tor2Dsplit[isp],
                get_const_field(fdistribu_buffer_spv2Dtor2D_v2Dsplit[isp]));
    });

    //---------------------------------------------------------------
    // Advection in vpar direction on dt/0.5
    //---------------------------------------------------------------
    ddc::host_for_each(idxrange_sp, [&](Idx<Species> const isp) {
        IdxRange<Species> idxrange_1sp(isp, IdxStep<Species>(1));

        // --> Cronstructing an advection field on the pre-allocated memory
        IdxRangeSpTor2DV2D idxrange_spv2Dtor2D_tor2Dsplit_1sp(
                idxrange_1sp,
                IdxRangeTor2DV2D(get_idx_range(fdistribu_sptor2Dv2D_tor2Dsplit)));
        DFieldSpTor2DV2D advecfield_vpar(
                advecfield_tmp1_alloc.data_handle(),
                idxrange_spv2Dtor2D_tor2Dsplit_1sp);

        // --> Computation of the advection field for vpar advection
        Kokkos::Profiling::pushRegion("AdvectionCoeffsVpar");
        m_advectionfield_vpar(advecfield_vpar, gradPhi_cov);
        Kokkos::Profiling::popRegion();

        // --> Advection in vpar direction on dt/0.5
        m_advection_vpar(fdistribu_sptor2Dv2D_tor2Dsplit[idxrange_1sp], advecfield_vpar, 0.5 * dt);
    });
}
