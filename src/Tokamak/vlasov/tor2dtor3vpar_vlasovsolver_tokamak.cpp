// SPDX-License-Identifier: MIT

#include "tor2dtor3vpar_vlasovsolver_tokamak.hpp"

Tor2DTor3VparVlasovSolver::Tor2DTor3VparVlasovSolver(
        tokamak_operators::AdvecFieldVpar const& advectionfield_vpar,
        tokamak_operators::AdvectionVpar const& advection_vpar,
        MPITransposeAllToAll<Tor2DSplit, V2DSplit> const& transpose,
        tokamak_operators::AdvecFieldTor2D const& advectionfield_tor2d,
        tokamak_operators::AdvecFieldTor3 const& advectionfield_tor3,
        tokamak_operators::AdvectionTor2D const& advection_tor2d,
        tokamak_operators::AdvectionTor3 const& advection_tor3,
        IdxRangeTor1 idx_range_tor1adv)
    : m_advectionfield_vpar(advectionfield_vpar)
    , m_advection_vpar(advection_vpar)
    , m_transpose(transpose)
    , m_advectionfield_tor2d(advectionfield_tor2d)
    , m_advectionfield_tor3(advectionfield_tor3)
    , m_advection_tor2d(advection_tor2d)
    , m_advection_tor3(advection_tor3)
    , m_idx_range_tor1adv(idx_range_tor1adv)
{
}


void Tor2DTor3VparVlasovSolver::operator()(
        DFieldSpTor3DV2D const fdistribu_sptor3Dv2D_tor2Dsplit,
        DFieldSpV2DTor3D const fdistribu_buffer_spv2Dtor3D_v2Dsplit,
        DVectorConstFieldSpTor3DMu_cov const grad_gyroPhi_cov_tor2Dsplit,
        DVectorConstFieldSpMuTor3D_cov const grad_gyroPhi_cov_v2Dsplit,
        double dt,
        Timers& timers) const
{
    //-- Define the index ranges excluding the edge point in tor1
    IdxRangeTor1 idxrange_tor1glob(get_idx_range(fdistribu_buffer_spv2Dtor3D_v2Dsplit));
    IdxRangeTor1 idxrange_tor1split(get_idx_range(fdistribu_sptor3Dv2D_tor2Dsplit));
    IdxStepTor1 n_local_pts_to_remove_at_tor1min(
            max(m_idx_range_tor1adv.front(), idxrange_tor1split.front())
            - idxrange_tor1split.front());
    IdxStepTor1 n_local_pts_to_remove_at_tor1max(
            idxrange_tor1split.back() - min(m_idx_range_tor1adv.back(), idxrange_tor1split.back()));
    IdxRangeTor1 idxrange_tor1split_advect(
            idxrange_tor1split.remove_first(n_local_pts_to_remove_at_tor1min)
                    .remove_last(n_local_pts_to_remove_at_tor1max));

    IdxRangeSpTor3DV2D idxrange_sptor3Dv2D_tor2Dsplit(
            get_idx_range(fdistribu_sptor3Dv2D_tor2Dsplit));
    IdxRangeSpV2DTor3D idxrange_spv2Dtor3D_v2Dsplit(
            get_idx_range(fdistribu_buffer_spv2Dtor3D_v2Dsplit));

    // Allocate buffers for the advection coefficients
    // Warning: Recompute the coefficients if they were overwritten for another advection
    DFieldMemSpV2DTor3D advecfield_tmp1_alloc(
            "advecfield_tmp1 (Tor2DTor3VparVlasovSolver::operator())",
            idxrange_spv2Dtor3D_v2Dsplit);
    DFieldMemSpV2DTor3D advecfield_tmp2_alloc(
            "advecfield_tmp2 (Tor2DTor3VparVlasovSolver::operator())",
            idxrange_spv2Dtor3D_v2Dsplit);

    // Advection field for the advection in vpar direction does not need edge point in tor1
    // as distribution function is constant at tor1max
    IdxStepSpTor3DV2D npts_to_remove_tor2Dsplit_tor1min(0, 0, 0, 0, 0, 0);
    ddc::get<GridTor1>(npts_to_remove_tor2Dsplit_tor1min) = n_local_pts_to_remove_at_tor1min;
    IdxStepSpTor3DV2D npts_to_remove_tor2Dsplit_tor1max(0, 0, 0, 0, 0, 0);
    ddc::get<GridTor1>(npts_to_remove_tor2Dsplit_tor1max) = n_local_pts_to_remove_at_tor1max;
    DFieldSpTor3DV2D advecfield_vpar(
            advecfield_tmp1_alloc.data_handle(),
            idxrange_sptor3Dv2D_tor2Dsplit.remove_first(npts_to_remove_tor2Dsplit_tor1min)
                    .remove_last(npts_to_remove_tor2Dsplit_tor1max));

    // Advection field for the advection in tor2d direction needs edge point in tor1
    // to create a 2d interpolation of the advection field
    DVectorFieldSpV2DTor3D<Rho, Theta> advecfield_tor2d(
            idxrange_spv2Dtor3D_v2Dsplit,
            advecfield_tmp1_alloc.data_handle(),
            advecfield_tmp2_alloc.data_handle());

    // Advection field for the advection in tor3 direction
    DVectorFieldSpV2DTor3D<Phi>
            advecfield_tor3(idxrange_spv2Dtor3D_v2Dsplit, advecfield_tmp1_alloc.data_handle());
    IdxRangeSp idxrange_sp(get_idx_range(fdistribu_sptor3Dv2D_tor2Dsplit));

    auto wtime = Timers::get_time();

    //------------------------------------------------------
    //  Advection in vpar direction on dt/2
    //------------------------------------------------------
    // --> Computation of the advection field for vpar advection
    Kokkos::Profiling::pushRegion("(GX) Advection vpar coeffs");
    m_advectionfield_vpar(advecfield_vpar, grad_gyroPhi_cov_tor2Dsplit);
    timers.log("Vlasov equation/advection coeffs (vpar)", wtime);
    Kokkos::Profiling::popRegion();

    // --> Advection in vpar direction on dt/2
    Kokkos::Profiling::pushRegion("(GX) Advection vpar");
    m_advection_vpar(
            fdistribu_sptor3Dv2D_tor2Dsplit[idxrange_tor1split_advect],
            advecfield_vpar,
            0.5 * dt);
    timers.log("Vlasov equation/advection vpar", wtime);
    Kokkos::Profiling::popRegion();

    //---------------------------------------------------------------
    // Get the values of allfdistribu on the V2DDistributed layout
    //---------------------------------------------------------------
    Kokkos::Profiling::pushRegion("(GX) MPI Transpose");
    m_transpose(
            Kokkos::DefaultExecutionSpace(),
            fdistribu_buffer_spv2Dtor3D_v2Dsplit,
            get_const_field(fdistribu_sptor3Dv2D_tor2Dsplit));
    timers.log("Vlasov equation/MPI transposition", wtime);
    Kokkos::Profiling::popRegion();

    //---------------------------------------------------------------
    // Advection in phi direction on dt/2
    //---------------------------------------------------------------
    //--> Computation of the advection field for tor3 advection
    Kokkos::Profiling::pushRegion("(GX) Advection Phi coeffs");
    m_advectionfield_tor3(
            advecfield_tor3,
            grad_gyroPhi_cov_v2Dsplit,
            false); // separated_parallel_advection = false
    timers.log("Vlasov equation/advection coeffs (Tor3)", wtime);
    Kokkos::Profiling::popRegion();

    // ---> Advection in phi direction on dt
    Kokkos::Profiling::pushRegion("(GX) Advection in Phi");
    m_advection_tor3(
            fdistribu_buffer_spv2Dtor3D_v2Dsplit,
            ddcHelper::get<Phi>(advecfield_tor3),
            0.5 * dt);
    timers.log("Vlasov equation/advection in Phi", wtime);
    Kokkos::Profiling::popRegion();

    //---------------------------------------------------------------
    // Advection in (r,theta) direction on dt
    //---------------------------------------------------------------
    //--> Computation of the advection field for (r,theta) advection
    Kokkos::Profiling::pushRegion("(GX) Advection 2D coeffs");
    m_advectionfield_tor2d(
            advecfield_tor2d,
            grad_gyroPhi_cov_v2Dsplit,
            false); // separated_parallel_advection = false
    timers.log("Vlasov equation/advection coeffs (2D)", wtime);
    Kokkos::Profiling::popRegion();

    // ---> Advection in (r,theta) direction on dt
    Kokkos::Profiling::pushRegion("(GX) Advection 2D");
    m_advection_tor2d(fdistribu_buffer_spv2Dtor3D_v2Dsplit, advecfield_tor2d, dt);
    timers.log("Vlasov equation/advection 2D", wtime);
    Kokkos::Profiling::popRegion();

    //---------------------------------------------------------------
    // Advection in phi direction on dt/2
    //---------------------------------------------------------------
    //--> Computation of the advection field for tor3 advection
    Kokkos::Profiling::pushRegion("(GX) Advection Phi coeffs");
    m_advectionfield_tor3(
            advecfield_tor3,
            grad_gyroPhi_cov_v2Dsplit,
            false); // separated_parallel_advection = false
    timers.log("Vlasov equation/advection coeffs (Tor3)", wtime);
    Kokkos::Profiling::popRegion();

    // ---> Advection in phi direction on dt
    Kokkos::Profiling::pushRegion("(GX) Advection in Phi");
    m_advection_tor3(
            fdistribu_buffer_spv2Dtor3D_v2Dsplit,
            ddcHelper::get<Phi>(advecfield_tor3),
            0.5 * dt);
    timers.log("Vlasov equation/advection in Phi", wtime);
    Kokkos::Profiling::popRegion();

    //---------------------------------------------------------------
    // Get the values of allfdistribu on the Tor2DDistributed layout
    //---------------------------------------------------------------
    Kokkos::Profiling::pushRegion("(GX) MPI Transpose");
    m_transpose(
            Kokkos::DefaultExecutionSpace(),
            fdistribu_sptor3Dv2D_tor2Dsplit,
            get_const_field(fdistribu_buffer_spv2Dtor3D_v2Dsplit));
    timers.log("Vlasov equation/MPI transposition", wtime);
    Kokkos::Profiling::popRegion();

    //---------------------------------------------------------------
    // Advection in vpar direction on dt/2
    //---------------------------------------------------------------
    // --> Computation of the advection field for vpar advection
    Kokkos::Profiling::pushRegion("(GX) Advection vpar coeffs");
    m_advectionfield_vpar(advecfield_vpar, grad_gyroPhi_cov_tor2Dsplit);
    timers.log("Vlasov equation/advection coeffs (vpar)", wtime);
    Kokkos::Profiling::popRegion();

    // --> Advection in vpar direction on dt/2
    Kokkos::Profiling::pushRegion("(GX) Advection vpar");
    m_advection_vpar(
            fdistribu_sptor3Dv2D_tor2Dsplit[idxrange_tor1split_advect],
            advecfield_vpar,
            0.5 * dt);
    timers.log("Vlasov equation/advection vpar", wtime);
    Kokkos::Profiling::popRegion();
}
