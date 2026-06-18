// SPDX-License-Identifier: MIT

#include "vector_mapper.hpp"
#include "vpartor2dvpar_vlasovsolver_pseudo_physical.hpp"

using namespace vlasov_vpar2dvpar;
using std::chrono::steady_clock;


VparTor2DVparVlasovSolverPseudoPhysical::VparTor2DVparVlasovSolverPseudoPhysical(
        AdvecFieldVpar const& advectionfield_vpar,
        AdvectionVpar const& advection_vpar,
        MPITransposeAllToAll<Tor2DSplit, V2DSplit> const& transpose,
        AdvecFieldTor2D const& advectionfield_tor2d,
        AdvectionTor2D const& advection_tor2d,
        Curvilinear2DToRZ const& mapping_tor2d_to_RZ)
    : m_advectionfield_vpar(advectionfield_vpar)
    , m_advection_vpar(advection_vpar)
    , m_transpose(transpose)
    , m_advectionfield_tor2d(advectionfield_tor2d)
    , m_advection_tor2d(advection_tor2d)
    , m_mapping_tor2d_to_RZ(mapping_tor2d_to_RZ)
{
}


void VparTor2DVparVlasovSolverPseudoPhysical::operator()(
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
            "advecfield_vpar (VparTor2DVparVlasovSolverPseudoPhysical::operator())",
            idxrange_sptor2Dv2D_tor2Dsplit);
    DFieldSpTor2DV2D advecfield_vpar(get_field(advecfield_vpar_alloc));

    IdxRangeSpV2DTor2D idxrange_spv2Dtor2D_v2Dsplit(
            get_idx_range(fdistribu_buffer_spv2Dtor2D_v2Dsplit));
    DVectorFieldMemSpV2DTor2D<Rho, Theta> advecfield_tor2d_alloc(
            "advecfield_tor2d (VparTor2DVparVlasovSolverPseudoPhysical::operator())",
            idxrange_spv2Dtor2D_v2Dsplit);
    DVectorFieldSpV2DTor2D<Rho, Theta> advecfield_tor2d(get_field(advecfield_tor2d_alloc));
    DVectorFieldMemSpV2DTor2D<R, Z> advecfield_RZ_alloc(
            "advecfield_RZ (VparTor2DVparVlasovSolverPseudoPhysical::operator())",
            idxrange_spv2Dtor2D_v2Dsplit);
    DVectorFieldSpV2DTor2D<R, Z> advecfield_RZ(get_field(advecfield_RZ_alloc));

    DFieldMemSpV2DTor2D advecfield_parallel_alloc(
            "advecfield_parallel (VparTor2DVparVlasovSolverPseudoPhysical::operator())",
            idxrange_spv2Dtor2D_v2Dsplit);
    DFieldSpV2DTor2D advecfield_parallel(get_field(advecfield_parallel_alloc));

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
    m_advection_vpar(fdistribu_sptor2Dv2D_tor2Dsplit, advecfield_vpar, 0.5 * dt);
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

    //---------------------------------------------------------------
    // Advection in (r,theta) direction on dt
    //---------------------------------------------------------------
    //--> Computation of the advection field for (r,theta) advection
    Kokkos::Profiling::pushRegion("(GX) Advection 2D coeffs");
    start_timer = steady_clock::now();
    m_advectionfield_tor2d(advecfield_tor2d, gradPhi_cov, false); //parallel_drift = false
    timers["Vlasov equation/advection coeffs"]
            += std::chrono::duration<double>(steady_clock::now() - start_timer).count();
    Kokkos::Profiling::popRegion();

    // ---> Advection in (r,theta) direction on dt
    Kokkos::Profiling::pushRegion("(GX) Advection 2D");
    start_timer = steady_clock::now();
    copy_to_vector_space(
            Kokkos::DefaultExecutionSpace(),
            advecfield_RZ,
            m_mapping_tor2d_to_RZ,
            get_const_field(advecfield_tor2d));
    m_advection_tor2d(fdistribu_buffer_spv2Dtor2D_v2Dsplit, advecfield_RZ, dt);
    timers["Vlasov equation/advection 2D"]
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

    //---------------------------------------------------------------
    // Advection in vpar direction on dt/2
    //---------------------------------------------------------------
    Kokkos::Profiling::pushRegion("(GX) Advection vpar");
    start_timer = steady_clock::now();
    m_advection_vpar(fdistribu_sptor2Dv2D_tor2Dsplit, advecfield_vpar, 0.5 * dt);
    timers["Vlasov equation/advection vpar"]
            += std::chrono::duration<double>(steady_clock::now() - start_timer).count();
    Kokkos::Profiling::popRegion();
}
