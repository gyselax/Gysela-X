// SPDX-License-Identifier: MIT

#include "vpartor2dvpar_vlasovsolver.hpp"

using namespace vlasov_vpar2dvpar;
using std::chrono::steady_clock;

VparTor2DVparVlasovSolver::VparTor2DVparVlasovSolver(
        AdvecFieldVpar const& advectionfield_vpar,
        AdvectionVpar const& advection_vpar,
        MPITransposeAllToAll<Tor2DSplit, V2DSplit> const& transpose,
        AdvecFieldTor2D const& advectionfield_tor2d,
        AdvectionTor2D const& advection_tor2d,
        AdvecFieldParallel const& advectionfield_parallel,
        AdvectionParallel const& advection_parallel,
        Curvilinear2DToRZ const& mapping_tor2d_to_RZ,
        bool const& separated_parallel_advection)
    : m_advectionfield_vpar(advectionfield_vpar)
    , m_advection_vpar(advection_vpar)
    , m_transpose(transpose)
    , m_advectionfield_tor2d(advectionfield_tor2d)
    , m_advection_tor2d(advection_tor2d)
    , m_advectionfield_parallel(advectionfield_parallel)
    , m_advection_parallel(advection_parallel)
    , m_mapping_tor2d_to_RZ(mapping_tor2d_to_RZ)
    , m_separated_parallel_advection(separated_parallel_advection)
{
}


void VparTor2DVparVlasovSolver::operator()(
        DFieldSpTor2DV2D const fdistribu_sptor2Dv2D_tor2Dsplit,
        DFieldSpV2DTor2D const fdistribu_buffer_spv2Dtor2D_v2Dsplit,
        DConstFieldTor2D const electrostatic_potential,
        DVectorConstFieldTor2D_cov const gradPhi_cov,
        double const dt,
        std::unordered_map<std::string, double>& timers) const
{
    //-- Define the index ranges excluding the edge point in tor1
    IdxRangeTor1 idxrange_tor1glob(get_idx_range(fdistribu_buffer_spv2Dtor2D_v2Dsplit));
    IdxRangeTor1 idxrange_tor1split(get_idx_range(fdistribu_sptor2Dv2D_tor2Dsplit));
    IdxStepTor1 n_local_pts_to_remove_at_tor1max(
            idxrange_tor1glob.back() == idxrange_tor1split.back());
    IdxRangeTor1 idxrange_tor1split_without_tor1max(
            idxrange_tor1split.remove_last(n_local_pts_to_remove_at_tor1max));

    steady_clock::time_point start_timer;

    IdxRangeSpTor2DV2D idxrange_sptor2Dv2D_tor2Dsplit(
            get_idx_range(fdistribu_sptor2Dv2D_tor2Dsplit));
    IdxRangeSpV2DTor2D idxrange_spv2Dtor2D_v2Dsplit(
            get_idx_range(fdistribu_buffer_spv2Dtor2D_v2Dsplit));

    // Advection field for the advection in vpar direction does not need edge point in tor1
    // as distribution function is constant at tor1max
    IdxStepSpTor2DV2D npts_to_remove_tor2Dsplit(0, 0, 0, 0, 0);
    ddc::select<GridTor1>(npts_to_remove_tor2Dsplit) = n_local_pts_to_remove_at_tor1max;
    DFieldMemSpTor2DV2D advecfield_vpar_alloc(
            "advecfield_vpar (VparTor2DVparVlasovSolver::operator())",
            idxrange_sptor2Dv2D_tor2Dsplit.remove_last(npts_to_remove_tor2Dsplit));
    DFieldSpTor2DV2D advecfield_vpar(get_field(advecfield_vpar_alloc));

    // Advection field for the advection in tor2d direction needs edge point in tor1
    // to create a 2d interpolation of the advection field
    DVectorFieldMemSpV2DTor2D<Rho, Theta> advecfield_tor2d_alloc(
            "advecfield_tor2d (VparTor2DVparVlasovSolver::operator())",
            idxrange_spv2Dtor2D_v2Dsplit);
    DVectorFieldSpV2DTor2D<Rho, Theta> advecfield_tor2d(get_field(advecfield_tor2d_alloc));

    IdxRangeSp idxrange_sp(get_idx_range(fdistribu_sptor2Dv2D_tor2Dsplit));

    //------------------------------------------------------
    //  Advection in vpar direction on dt/2
    //------------------------------------------------------
    // --> Computation of the advection field for vpar advection
    Kokkos::Profiling::pushRegion("(GX) Advection vpar coeffs");
    start_timer = steady_clock::now();
    m_advectionfield_vpar(advecfield_vpar, gradPhi_cov);
    timers["Vlasov equation/advection coeffs"]
            += std::chrono::duration<double>(steady_clock::now() - start_timer).count();
    Kokkos::Profiling::popRegion();

    // --> Advection in vpar direction on dt/2
    Kokkos::Profiling::pushRegion("(GX) Advection vpar");
    start_timer = steady_clock::now();
    m_advection_vpar(
            fdistribu_sptor2Dv2D_tor2Dsplit[idxrange_tor1split_without_tor1max],
            advecfield_vpar,
            0.5 * dt);
    timers["Vlasov equation/advection vpar"]
            += std::chrono::duration<double>(steady_clock::now() - start_timer).count();
    Kokkos::Profiling::popRegion();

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

    if (m_separated_parallel_advection) {
        //------------------------------------------------------
        //  Advection in theta direction on dt/2 (only parallel advection)
        //------------------------------------------------------
        // Advection field for the advection in parallel direction does not need edge point in tor1
        // as distribution function is constant at tor1max
        IdxStepSpV2DTor2D npts_to_remove_v2dsplit(0, 0, 0, 0, 0);
        ddc::select<GridTor1>(npts_to_remove_v2dsplit) = IdxStepTor1(1);
        DFieldMemSpV2DTor2D advecfield_parallel_alloc(
                "advecfield_parallel (VparTor2DVparVlasovSolver::operator())",
                idxrange_spv2Dtor2D_v2Dsplit.remove_last(npts_to_remove_v2dsplit));
        DFieldSpV2DTor2D advecfield_parallel(get_field(advecfield_parallel_alloc));

        // --> Computation of the advection field for the theta parallel advection
        Kokkos::Profiling::pushRegion("(GX) Advection parallel coeffs");
        start_timer = steady_clock::now();
        m_advectionfield_parallel(advecfield_parallel);
        timers["Vlasov equation/advection coeffs"]
                += std::chrono::duration<double>(steady_clock::now() - start_timer).count();
        Kokkos::Profiling::popRegion();

        // --> Advection in theta parallel direction on dt/2
        Kokkos::Profiling::pushRegion("(GX) Advection parallel");
        start_timer = steady_clock::now();
        m_advection_parallel(
                fdistribu_buffer_spv2Dtor2D_v2Dsplit[idxrange_tor1split_without_tor1max],
                advecfield_parallel,
                0.5 * dt);
        timers["Vlasov equation/advection parallel"]
                += std::chrono::duration<double>(steady_clock::now() - start_timer).count();
        Kokkos::Profiling::popRegion();

        //---------------------------------------------------------------
        // Advection in (r,theta) direction on dt
        //---------------------------------------------------------------
        //--> Computation of the advection field for (r,theta) advection
        Kokkos::Profiling::pushRegion("(GX) Advection 2D coeffs");
        start_timer = steady_clock::now();
        m_advectionfield_tor2d(
                advecfield_tor2d,
                gradPhi_cov,
                false); // false: parallel drift is not included
        timers["Vlasov equation/advection coeffs"]
                += std::chrono::duration<double>(steady_clock::now() - start_timer).count();
        Kokkos::Profiling::popRegion();

        // ---> Advection in (r,theta) direction on dt
        Kokkos::Profiling::pushRegion("(GX) Advection 2D");
        start_timer = steady_clock::now();
        m_advection_tor2d(fdistribu_buffer_spv2Dtor2D_v2Dsplit, advecfield_tor2d, dt);
        timers["Vlasov equation/advection 2D"]
                += std::chrono::duration<double>(steady_clock::now() - start_timer).count();
        Kokkos::Profiling::popRegion();

        //------------------------------------------------------
        //  Advection in theta direction on dt/2 (only parallel advection)
        //------------------------------------------------------
        Kokkos::Profiling::pushRegion("(GX) Advection parallel");
        start_timer = steady_clock::now();
        m_advection_parallel(
                fdistribu_buffer_spv2Dtor2D_v2Dsplit[idxrange_tor1split_without_tor1max],
                advecfield_parallel,
                0.5 * dt);
        timers["Vlasov equation/advection parallel"]
                += std::chrono::duration<double>(steady_clock::now() - start_timer).count();
        Kokkos::Profiling::popRegion();
    } else {
        //---------------------------------------------------------------
        // Advection in (r,theta) direction on dt
        //---------------------------------------------------------------
        //--> Computation of the advection field for (r,theta) advection
        Kokkos::Profiling::pushRegion("(GX) Advection 2D coeffs");
        start_timer = steady_clock::now();
        m_advectionfield_tor2d(
                advecfield_tor2d,
                gradPhi_cov,
                true); // true: parallel drift is included
        timers["Vlasov equation/advection coeffs"]
                += std::chrono::duration<double>(steady_clock::now() - start_timer).count();
        Kokkos::Profiling::popRegion();

        // ---> Advection in (r,theta) direction on dt
        Kokkos::Profiling::pushRegion("(GX) Advection 2D");
        start_timer = steady_clock::now();
        m_advection_tor2d(fdistribu_buffer_spv2Dtor2D_v2Dsplit, advecfield_tor2d, dt);
        timers["Vlasov equation/advection 2D"]
                += std::chrono::duration<double>(steady_clock::now() - start_timer).count();
        Kokkos::Profiling::popRegion();
    }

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

    //---------------------------------------------------------------
    // Advection in vpar direction on dt/2
    //---------------------------------------------------------------
    Kokkos::Profiling::pushRegion("(GX) Advection vpar");
    start_timer = steady_clock::now();
    m_advection_vpar(
            fdistribu_sptor2Dv2D_tor2Dsplit[idxrange_tor1split_without_tor1max],
            advecfield_vpar,
            0.5 * dt);
    timers["Vlasov equation/advection vpar"]
            += std::chrono::duration<double>(steady_clock::now() - start_timer).count();
    Kokkos::Profiling::popRegion();
}
