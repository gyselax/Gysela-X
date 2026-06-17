// SPDX-License-Identifier: MIT

#include "vpartor2dvpar_splittor2d_vlasovsolver.hpp"

using namespace vlasov_vpar2dvpar;
using std::chrono::steady_clock;


VparTor2DVparSplitTor2DVlasovSolver::VparTor2DVparSplitTor2DVlasovSolver(
        AdvecFieldVpar const& advectionfield_vpar,
        AdvectionVpar const& advection_vpar,
        MPITransposeAllToAll<Tor2DSplit, V2DSplit> const& transpose,
        AdvecFieldTor2D const& advectionfield_tor2d,
        AdvectionTor2D const& advection_tor2d,
        AdvecFieldParallel const& advectionfield_parallel,
        AdvectionParallel const& advection_parallel)
    : m_advectionfield_vpar(advectionfield_vpar)
    , m_advection_vpar(advection_vpar)
    , m_transpose(transpose)
    , m_advectionfield_tor2d(advectionfield_tor2d)
    , m_advection_tor2d(advection_tor2d)
    , m_advectionfield_parallel(advectionfield_parallel)
    , m_advection_parallel(advection_parallel)
{
}

void VparTor2DVparSplitTor2DVlasovSolver::operator()(
        DFieldSpTor2DV2D const fdistribu_sptor2Dv2D_tor2Dsplit,
        DFieldSpV2DTor2D const fdistribu_buffer_spv2Dtor2D_v2Dsplit,
        DConstFieldTor2D const electrostatic_potential,
        DVectorConstFieldTor2D_cov const gradPhi_cov,
        double const dt,
        std::unordered_map<std::string, double>& timers) const
{
    steady_clock::time_point start_timer;

    IdxRangeSpTor2DV2D idxrange_sptor2Dv2D_tor2Dsplit(
            get_idx_range(fdistribu_sptor2Dv2D_tor2Dsplit));
    DFieldMemSpTor2DV2D advecfield_vpar_alloc(
            "advecfield_vpar (VparTor2DVparSplitTor2DVlasovSolver::operator())",
            idxrange_sptor2Dv2D_tor2Dsplit);
    DFieldSpTor2DV2D advecfield_vpar(get_field(advecfield_vpar_alloc));

    IdxRangeSpV2DTor2D idxrange_spv2Dtor2D_v2Dsplit(
            get_idx_range(fdistribu_buffer_spv2Dtor2D_v2Dsplit));
    DVectorFieldMemSpV2DTor2D<Rho, Theta> advecfield_tor2d_alloc(
            "advecfield_tor2d (VparTor2DVparSplitTor2DVlasovSolver::operator())",
            idxrange_spv2Dtor2D_v2Dsplit);
    DVectorFieldSpV2DTor2D<Rho, Theta> advecfield_tor2d(get_field(advecfield_tor2d_alloc));

    DFieldMemSpV2DTor2D advecfield_parallel_alloc(
            "advecfield_parallel (VparTor2DVparSplitTor2DVlasovSolver::operator())",
            idxrange_spv2Dtor2D_v2Dsplit);
    DFieldSpV2DTor2D advecfield_parallel(get_field(advecfield_parallel_alloc));

    //VG//    //------------------------------------------------------
    //VG//    //  Advection in vpar direction on dt/2
    //VG//    //------------------------------------------------------
    //VG//    // --> Computation of the advection field for vpar advection
    //VG//    Kokkos::Profiling::pushRegion("(GX) Advection vpar coeffs");
    //VG//    start_timer = steady_clock::now();
    //VG//    m_advectionfield_vpar(advecfield_vpar, gradPhi_cov);
    //VG//    timers["Vlasov equation/advection coeffs"]
    //VG//            += std::chrono::duration<double>(steady_clock::now() - start_timer).count();
    //VG//    Kokkos::Profiling::popRegion();
    //VG//
    //VG//    // --> Advection in vpar direction on dt/2
    //VG//    Kokkos::Profiling::pushRegion("(GX) Advection vpar");
    //VG//    start_timer = steady_clock::now();
    //VG//    m_advection_vpar(fdistribu_sptor2Dv2D_tor2Dsplit, advecfield_vpar, 0.5 * dt);
    //VG//    timers["Vlasov equation/advection vpar"]
    //VG//            += std::chrono::duration<double>(steady_clock::now() - start_timer).count();
    //VG//    Kokkos::Profiling::popRegion();

    //---------------------------------------------------------------
    // Get the values of allfdistribu on the V2DDistributed layout
    //---------------------------------------------------------------
    Kokkos::Profiling::pushRegion("(GX) MPI Transpose");
    start_timer = steady_clock::now();
    m_transpose(
            Kokkos::DefaultExecutionSpace(),
            fdistribu_buffer_spv2Dtor2D_v2Dsplit,
            get_const_field(fdistribu_sptor2Dv2D_tor2Dsplit));
    timers["Vlasov equation/MPI transposition"]
            += std::chrono::duration<double>(steady_clock::now() - start_timer).count();
    Kokkos::Profiling::popRegion();

    //------------------------------------------------------
    //  Advection in theta direction on dt/2 (only parallel advection)
    //------------------------------------------------------
    // --> Computation of the advection field for vpar advection
    Kokkos::Profiling::pushRegion("(GX) Advection parallel coeffs");
    start_timer = steady_clock::now();
    m_advectionfield_parallel(advecfield_parallel);
    timers["Vlasov equation/advection coeffs"]
            += std::chrono::duration<double>(steady_clock::now() - start_timer).count();
    Kokkos::Profiling::popRegion();

    // --> Advection in theta parallel direction on dt/2
    Kokkos::Profiling::pushRegion("(GX) Advection parallel");
    start_timer = steady_clock::now();
    m_advection_parallel(fdistribu_buffer_spv2Dtor2D_v2Dsplit, advecfield_parallel, 0.5 * dt);
    timers["Vlasov equation/advection parallel"]
            += std::chrono::duration<double>(steady_clock::now() - start_timer).count();
    Kokkos::Profiling::popRegion();

    //VG//    //---------------------------------------------------------------
    //VG//    // Advection in (r,theta) direction on dt
    //VG//    //---------------------------------------------------------------
    //VG//    //--> Computation of the advection field for (r,theta) advection
    //VG//    Kokkos::Profiling::pushRegion("(GX) Advection 2D coeffs");
    //VG//    start_timer = steady_clock::now();
    //VG//    m_advectionfield_tor2d(advecfield_tor2d, gradPhi_cov, separated_parallel_advection = true);
    //VG//    timers["Vlasov equation/advection coeffs"]
    //VG//            += std::chrono::duration<double>(steady_clock::now() - start_timer).count();
    //VG//    Kokkos::Profiling::popRegion();
    //VG//
    //VG//    // ---> Advection in (r,theta) direction on dt
    //VG//    Kokkos::Profiling::pushRegion("(GX) Advection 2D");
    //VG//    start_timer = steady_clock::now();
    //VG//    m_advection_tor2d(fdistribu_buffer_spv2Dtor2D_v2Dsplit, advecfield_tor2d, dt);
    //VG//    timers["Vlasov equation/advection 2D"]
    //VG//            += std::chrono::duration<double>(steady_clock::now() - start_timer).count();
    //VG//    Kokkos::Profiling::popRegion();

    //------------------------------------------------------
    //  Advection in theta direction on dt/2 (only parallel advection)
    //------------------------------------------------------
    // --> Computation of the advection field for vpar advection
    Kokkos::Profiling::pushRegion("(GX) Advection parallel coeffs");
    start_timer = steady_clock::now();
    m_advectionfield_parallel(advecfield_parallel);
    timers["Vlasov equation/advection coeffs"]
            += std::chrono::duration<double>(steady_clock::now() - start_timer).count();
    Kokkos::Profiling::popRegion();

    // --> Advection in theta parallel direction on dt/2
    Kokkos::Profiling::pushRegion("(GX) Advection parallel");
    start_timer = steady_clock::now();
    m_advection_parallel(fdistribu_buffer_spv2Dtor2D_v2Dsplit, advecfield_parallel, 0.5 * dt);
    timers["Vlasov equation/advection parallel"]
            += std::chrono::duration<double>(steady_clock::now() - start_timer).count();
    Kokkos::Profiling::popRegion();

    //---------------------------------------------------------------
    // Get the values of allfdistribu on the Tor2DDistributed layout
    //---------------------------------------------------------------
    Kokkos::Profiling::pushRegion("(GX) MPI Transpose");
    start_timer = steady_clock::now();
    m_transpose(
            Kokkos::DefaultExecutionSpace(),
            fdistribu_sptor2Dv2D_tor2Dsplit,
            get_const_field(fdistribu_buffer_spv2Dtor2D_v2Dsplit));
    timers["Vlasov equation/MPI transposition"]
            += std::chrono::duration<double>(steady_clock::now() - start_timer).count();
    Kokkos::Profiling::popRegion();

    //VG//    //---------------------------------------------------------------
    //VG//    // Advection in vpar direction on dt/2
    //VG//    //---------------------------------------------------------------
    //VG//    Kokkos::Profiling::pushRegion("(GX) Advection vpar");
    //VG//    start_timer = steady_clock::now();
    //VG//    m_advection_vpar(fdistribu_sptor2Dv2D_tor2Dsplit, advecfield_vpar, 0.5 * dt);
    //VG//    timers["Vlasov equation/advection vpar"]
    //VG//            += std::chrono::duration<double>(steady_clock::now() - start_timer).count();
    //VG//    Kokkos::Profiling::popRegion();
}
