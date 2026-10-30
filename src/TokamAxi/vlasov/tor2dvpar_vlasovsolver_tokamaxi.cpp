// SPDX-License-Identifier: MIT

#include "tor2dvpar_vlasovsolver_tokamaxi.hpp"

using namespace tokamaxi_operators;

Tor2DVparVlasovSolverTokamAxi::Tor2DVparVlasovSolverTokamAxi(
        AdvecFieldVpar const& advectionfield_vpar,
        AdvectionVpar const& advection_vpar,
        MPITransposeAllToAll<Tor2DSplit, V2DSplit> const& transpose,
        AdvecFieldTor2D const& advectionfield_tor2d,
        AdvectionTor2D const& advection_tor2d,
        AdvecFieldParallel const& advectionfield_parallel,
        AdvectionParallel const& advection_parallel,
        Curvilinear2DToRZ const& mapping_tor2d_to_RZ,
        bool const& separated_parallel_advection,
        IdxRangeTor1 idx_range_tor1adv)
    : m_advectionfield_vpar(advectionfield_vpar)
    , m_advection_vpar(advection_vpar)
    , m_transpose(transpose)
    , m_advectionfield_tor2d(advectionfield_tor2d)
    , m_advection_tor2d(advection_tor2d)
    , m_advectionfield_parallel(advectionfield_parallel)
    , m_advection_parallel(advection_parallel)
    , m_mapping_tor2d_to_RZ(mapping_tor2d_to_RZ)
    , m_separated_parallel_advection(separated_parallel_advection)
    , m_idx_range_tor1adv(idx_range_tor1adv)
{
}


void Tor2DVparVlasovSolverTokamAxi::operator()(
        DFieldSpTor2DV2D const fdistribu_sptor2Dv2D_tor2Dsplit,
        DFieldSpV2DTor2D const fdistribu_buffer_spv2Dtor2D_v2Dsplit,
        DVectorConstFieldSpTor2DMu_cov const grad_gyroPhi_cov_tor2Dsplit,
        DVectorConstFieldSpMuTor2D_cov const grad_gyroPhi_cov_v2Dsplit,
        double const dt,
        Timers& timers) const
{
    //-- Define the index ranges excluding the edge point in tor1
    IdxRangeTor1 idxrange_tor1glob(get_idx_range(fdistribu_buffer_spv2Dtor2D_v2Dsplit));
    IdxRangeTor1 idxrange_tor1split(get_idx_range(fdistribu_sptor2Dv2D_tor2Dsplit));
    IdxStepTor1 n_local_pts_to_remove_at_tor1min(
            max(m_idx_range_tor1adv.front(), idxrange_tor1split.front())
            - idxrange_tor1split.front());
    IdxStepTor1 n_local_pts_to_remove_at_tor1max(
            idxrange_tor1split.back() - min(m_idx_range_tor1adv.back(), idxrange_tor1split.back()));
    IdxRangeTor1 idxrange_tor1split_advect(
            idxrange_tor1split.remove_first(n_local_pts_to_remove_at_tor1min)
                    .remove_last(n_local_pts_to_remove_at_tor1max));

    IdxRangeSpTor2DV2D idxrange_sptor2Dv2D_tor2Dsplit(
            get_idx_range(fdistribu_sptor2Dv2D_tor2Dsplit));
    IdxRangeSpV2DTor2D idxrange_spv2Dtor2D_v2Dsplit(
            get_idx_range(fdistribu_buffer_spv2Dtor2D_v2Dsplit));

    // Allocate buffers for the advection coefficients
    // Warning: Recompute the coefficients if they were overwritten for another advection
    DFieldMemSpV2DTor2D advecfield_tmp1_alloc(
            "advecfield_tmp1 (Tor2DVparVlasovSolverTokamAxi::operator())",
            idxrange_spv2Dtor2D_v2Dsplit);
    DFieldMemSpV2DTor2D advecfield_tmp2_alloc(
            "advecfield_tmp2 (Tor2DVparVlasovSolverTokamAxi::operator())",
            idxrange_spv2Dtor2D_v2Dsplit);

    // Advection field for the advection in vpar direction does not need edge point in tor1
    // as distribution function is constant at tor1max
    IdxStepSpTor2DV2D npts_to_remove_tor2Dsplit_tor1min(0, 0, 0, 0, 0);
    ddc::get<GridTor1>(npts_to_remove_tor2Dsplit_tor1min) = n_local_pts_to_remove_at_tor1min;
    IdxStepSpTor2DV2D npts_to_remove_tor2Dsplit_tor1max(0, 0, 0, 0, 0);
    ddc::get<GridTor1>(npts_to_remove_tor2Dsplit_tor1max) = n_local_pts_to_remove_at_tor1max;
    DFieldSpTor2DV2D advecfield_vpar(
            advecfield_tmp1_alloc.data_handle(),
            idxrange_sptor2Dv2D_tor2Dsplit.remove_first(npts_to_remove_tor2Dsplit_tor1min)
                    .remove_last(npts_to_remove_tor2Dsplit_tor1max));

    // Advection field for the advection in tor2d direction needs edge point in tor1
    // to create a 2d interpolation of the advection field
    DVectorFieldSpV2DTor2D<Rho, Theta> advecfield_tor2d(
            idxrange_spv2Dtor2D_v2Dsplit,
            advecfield_tmp1_alloc.data_handle(),
            advecfield_tmp2_alloc.data_handle());

    IdxRangeSp idxrange_sp(get_idx_range(fdistribu_sptor2Dv2D_tor2Dsplit));

    auto wtime = Timers::get_time();
    size_t mem_free, mem_total, line;

    //------------------------------------------------------
    //  Advection in vpar direction on dt/2
    //------------------------------------------------------
    // --> Computation of the advection field for vpar advection
    Kokkos::Profiling::pushRegion("(GX) Advection vpar coeffs");
    Kokkos::fence(); hipMemGetInfo(&mem_free, &mem_total); std::cout << "Vlasov equation/advection coeffs (vpar) " << (line = __LINE__) << " before " << ((mem_total-mem_free)/1024/1024) << std::endl;
    m_advectionfield_vpar(advecfield_vpar, grad_gyroPhi_cov_tor2Dsplit);
    timers.log("Vlasov equation/advection coeffs (vpar)", wtime);
    Kokkos::fence(); hipMemGetInfo(&mem_free, &mem_total); std::cout << "Vlasov equation/advection coeffs (vpar) " << line << " after " << ((mem_total-mem_free)/1024/1024) << std::endl;
    Kokkos::Profiling::popRegion();

    // --> Advection in vpar direction on dt/2
    Kokkos::Profiling::pushRegion("(GX) Advection vpar");
    Kokkos::fence(); hipMemGetInfo(&mem_free, &mem_total); std::cout << "Vlasov equation/advection vpar " << (line = __LINE__) << " before " << ((mem_total-mem_free)/1024/1024) << std::endl;
    m_advection_vpar(
            fdistribu_sptor2Dv2D_tor2Dsplit[idxrange_tor1split_advect],
            advecfield_vpar,
            0.5 * dt);
    timers.log("Vlasov equation/advection vpar", wtime);
    Kokkos::fence(); hipMemGetInfo(&mem_free, &mem_total); std::cout << "Vlasov equation/advection vpar " << line << " after " << ((mem_total-mem_free)/1024/1024) << std::endl;
    Kokkos::Profiling::popRegion();

    //---------------------------------------------------------------
    // Get the values of allfdistribu on the V2DDistributed layout
    //---------------------------------------------------------------
    Kokkos::Profiling::pushRegion("(GX) MPI Transpose");
    Kokkos::fence(); hipMemGetInfo(&mem_free, &mem_total); std::cout << "Vlasov equation/MPI transposition " << (line = __LINE__) << " before " << ((mem_total-mem_free)/1024/1024) << std::endl;
    m_transpose(
            Kokkos::DefaultExecutionSpace(),
            fdistribu_buffer_spv2Dtor2D_v2Dsplit,
            get_const_field(fdistribu_sptor2Dv2D_tor2Dsplit));
    timers.log("Vlasov equation/MPI transposition", wtime);
    Kokkos::fence(); hipMemGetInfo(&mem_free, &mem_total); std::cout << "Vlasov equation/MPI transposition " << line << " after " << ((mem_total-mem_free)/1024/1024) << std::endl;
    Kokkos::Profiling::popRegion();

    if (m_separated_parallel_advection) {
        //------------------------------------------------------
        //  Advection in theta direction on dt/2 (only parallel advection)
        //------------------------------------------------------
        // Advection field for the advection in parallel direction does not need edge point in tor1
        // as distribution function is constant at tor1max
        IdxRangeSpV2DTor2D idxrange_spv2Dtor2D_v2Dsplit_adv(
                ddc::remove_dims_of(idxrange_spv2Dtor2D_v2Dsplit, idxrange_tor1glob),
                m_idx_range_tor1adv);
        DFieldMemSpV2DTor2D advecfield_parallel_alloc(
                "advecfield_parallel (Tor2DVparVlasovSolverTokamAxi::operator())",
                idxrange_spv2Dtor2D_v2Dsplit_adv);
        DFieldSpV2DTor2D advecfield_parallel(get_field(advecfield_parallel_alloc));

        // --> Computation of the advection field for the theta parallel advection
        Kokkos::Profiling::pushRegion("(GX) Advection parallel coeffs");
        Kokkos::fence(); hipMemGetInfo(&mem_free, &mem_total); std::cout << "Vlasov equation/advection coeffs " << (line = __LINE__) << " before " << ((mem_total-mem_free)/1024/1024) << std::endl;
        m_advectionfield_parallel(advecfield_parallel);
        timers.log("Vlasov equation/advection coeffs", wtime);
        Kokkos::fence(); hipMemGetInfo(&mem_free, &mem_total); std::cout << "Vlasov equation/advection coeffs " << line << " after " << ((mem_total-mem_free)/1024/1024) << std::endl;
        Kokkos::Profiling::popRegion();

        // --> Advection in theta parallel direction on dt/2
        Kokkos::Profiling::pushRegion("(GX) Advection parallel");
        Kokkos::fence(); hipMemGetInfo(&mem_free, &mem_total); std::cout << "Vlasov equation/advection parallel " << (line = __LINE__) << " before " << ((mem_total-mem_free)/1024/1024) << std::endl;
        m_advection_parallel(
                fdistribu_buffer_spv2Dtor2D_v2Dsplit[m_idx_range_tor1adv],
                advecfield_parallel,
                0.5 * dt);
        timers.log("Vlasov equation/advection parallel", wtime);
        Kokkos::fence(); hipMemGetInfo(&mem_free, &mem_total); std::cout << "Vlasov equation/advection parallel " << line << " after " << ((mem_total-mem_free)/1024/1024) << std::endl;
        Kokkos::Profiling::popRegion();

        //---------------------------------------------------------------
        // Advection in (r,theta) direction on dt
        //---------------------------------------------------------------
        //--> Computation of the advection field for (r,theta) advection
        Kokkos::Profiling::pushRegion("(GX) Advection 2D coeffs");
        Kokkos::fence(); hipMemGetInfo(&mem_free, &mem_total); std::cout << "Vlasov equation/advection coeffs " << (line = __LINE__) << " before " << ((mem_total-mem_free)/1024/1024) << std::endl;
        m_advectionfield_tor2d(
                advecfield_tor2d,
                grad_gyroPhi_cov_v2Dsplit,
                m_separated_parallel_advection);
        timers.log("Vlasov equation/advection coeffs", wtime);
        Kokkos::fence(); hipMemGetInfo(&mem_free, &mem_total); std::cout << "Vlasov equation/advection coeffs " << line << " after " << ((mem_total-mem_free)/1024/1024) << std::endl;
        Kokkos::Profiling::popRegion();

        // ---> Advection in (r,theta) direction on dt
        Kokkos::Profiling::pushRegion("(GX) Advection 2D");
        Kokkos::fence(); hipMemGetInfo(&mem_free, &mem_total); std::cout << "Vlasov equation/advection 2D " << (line = __LINE__) << " before " << ((mem_total-mem_free)/1024/1024) << std::endl;
        m_advection_tor2d(fdistribu_buffer_spv2Dtor2D_v2Dsplit, advecfield_tor2d, dt);
        timers.log("Vlasov equation/advection 2D", wtime);
        Kokkos::fence(); hipMemGetInfo(&mem_free, &mem_total); std::cout << "Vlasov equation/advection 2D " << line << " after " << ((mem_total-mem_free)/1024/1024) << std::endl;
        Kokkos::Profiling::popRegion();

        //------------------------------------------------------
        //  Advection in theta direction on dt/2 (only parallel advection)
        //------------------------------------------------------
        // --> Computation of the advection field for the theta parallel advection
        Kokkos::Profiling::pushRegion("(GX) Advection parallel coeffs");
        m_advectionfield_parallel(advecfield_parallel);
        timers.log("Vlasov equation/advection coeffs", wtime);
        Kokkos::Profiling::popRegion();

        // --> Advection in theta parallel direction on dt/2
        Kokkos::Profiling::pushRegion("(GX) Advection parallel");
        Kokkos::fence(); hipMemGetInfo(&mem_free, &mem_total); std::cout << "Vlasov equation/advection parallel " << (line = __LINE__) << " before " << ((mem_total-mem_free)/1024/1024) << std::endl;
        m_advection_parallel(
                fdistribu_buffer_spv2Dtor2D_v2Dsplit[m_idx_range_tor1adv],
                advecfield_parallel,
                0.5 * dt);
        timers.log("Vlasov equation/advection parallel", wtime);
        Kokkos::fence(); hipMemGetInfo(&mem_free, &mem_total); std::cout << "Vlasov equation/advection parallel " << line << " after " << ((mem_total-mem_free)/1024/1024) << std::endl;
        Kokkos::Profiling::popRegion();
    } else {
        //---------------------------------------------------------------
        // Advection in (r,theta) direction on dt
        //---------------------------------------------------------------
        //--> Computation of the advection field for (r,theta) advection
        Kokkos::Profiling::pushRegion("(GX) Advection 2D coeffs");
        Kokkos::fence(); hipMemGetInfo(&mem_free, &mem_total); std::cout << "Vlasov equation/advection coeffs (2D) " << (line = __LINE__) << " before " << ((mem_total-mem_free)/1024/1024) << std::endl;
        m_advectionfield_tor2d(
                advecfield_tor2d,
                grad_gyroPhi_cov_v2Dsplit,
                m_separated_parallel_advection);
        timers.log("Vlasov equation/advection coeffs (2D)", wtime);
        Kokkos::fence(); hipMemGetInfo(&mem_free, &mem_total); std::cout << "Vlasov equation/advection coeffs (2D) " << line << " after " << ((mem_total-mem_free)/1024/1024) << std::endl;
        Kokkos::Profiling::popRegion();

        // ---> Advection in (r,theta) direction on dt
        Kokkos::Profiling::pushRegion("(GX) Advection 2D");
        Kokkos::fence(); hipMemGetInfo(&mem_free, &mem_total); std::cout << "Vlasov equation/advection 2D " << (line = __LINE__) << " before " << ((mem_total-mem_free)/1024/1024) << std::endl;
        m_advection_tor2d(fdistribu_buffer_spv2Dtor2D_v2Dsplit, advecfield_tor2d, dt);
        timers.log("Vlasov equation/advection 2D", wtime);
        Kokkos::fence(); hipMemGetInfo(&mem_free, &mem_total); std::cout << "Vlasov equation/advection 2D " << line << " after " << ((mem_total-mem_free)/1024/1024) << std::endl;
        Kokkos::Profiling::popRegion();
    }

    //---------------------------------------------------------------
    // Get the values of allfdistribu on the Tor2DDistributed layout
    //---------------------------------------------------------------
    Kokkos::Profiling::pushRegion("(GX) MPI Transpose");
    Kokkos::fence(); hipMemGetInfo(&mem_free, &mem_total); std::cout << "Vlasov equation/MPI transposition " << (line = __LINE__) << " before " << ((mem_total-mem_free)/1024/1024) << std::endl;
    m_transpose(
            Kokkos::DefaultExecutionSpace(),
            fdistribu_sptor2Dv2D_tor2Dsplit,
            get_const_field(fdistribu_buffer_spv2Dtor2D_v2Dsplit));
    timers.log("Vlasov equation/MPI transposition", wtime);
    Kokkos::fence(); hipMemGetInfo(&mem_free, &mem_total); std::cout << "Vlasov equation/MPI transposition " << line << " after " << ((mem_total-mem_free)/1024/1024) << std::endl;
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
    Kokkos::fence(); hipMemGetInfo(&mem_free, &mem_total); std::cout << "Vlasov equation/advection vpar " << (line = __LINE__) << " before " << ((mem_total-mem_free)/1024/1024) << std::endl;
    m_advection_vpar(
            fdistribu_sptor2Dv2D_tor2Dsplit[idxrange_tor1split_advect],
            advecfield_vpar,
            0.5 * dt);
    timers.log("Vlasov equation/advection vpar", wtime);
    Kokkos::fence(); hipMemGetInfo(&mem_free, &mem_total); std::cout << "Vlasov equation/advection " << line << " after " << ((mem_total-mem_free)/1024/1024) << std::endl;
    Kokkos::Profiling::popRegion();
}
