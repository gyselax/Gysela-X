// SPDX-License-Identifier: MIT
#include <ddc/pdi.hpp>

#include <pdi.h>

#include "pred_corr.hpp"

using std::cerr;
using std::cout;
using std::endl;
using std::chrono::steady_clock;

PredCorr::PredCorr(
        std::unique_ptr<CollisionOperatorType> const& collision_operator,
        IVlasovSolver const& vlasov_solver,
        IQNSolver const& qn_solver,
        MPITransposeAllToAll<Tor2DSplit, V2DSplit> const& transpose,
        FluidMoments<BstarTokamAxi, IdxRangeSpTor2DV2D> fluid_moments_op,
        double deltat,
        int32_t nbstep_collisions,
        int32_t nb_restart,
        int32_t max_iter_pred_corr)
    : m_max_iter_pred_corr(max_iter_pred_corr)
    , m_nbstep_collisions(nbstep_collisions)
    , m_nb_restart(nb_restart)
    , m_deltat(deltat)
    , m_collision_operator(collision_operator)
    , m_vlasov_solver(vlasov_solver)
    , m_qn_solver(qn_solver)
    , m_transpose(transpose)
    , m_fluid_moments_op(fluid_moments_op)
{
    assert((collision_operator == nullptr) || (m_nbstep_collisions != -1));
}

void PredCorr::operator()(
        DFieldSpTor2DV2D fdistribu_tn_sptor2Dv2D_tor2Dsplit,
        DFieldSpTor2DV2D fdistribu_tnp1_sptor2Dv2D_tor2Dsplit,
        DFieldSpV2DTor2D fdistribu_buffer_spv2Dtor2D_v2Dsplit,
        DFieldTor2D electrostatic_potential,
        int64_t& iter_globsimu,
        int64_t& iter_fdistribu,
        int64_t& iter_diags,
        double& time_globsimu,
        int32_t const nbiter,
        int32_t const nbstep_fdistribu,
        int32_t const nbstep_diag,
        std::unordered_map<std::string, double>& timers_timestepper,
        std::unordered_map<std::string, double>& timers_diagnostics)
{
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    IdxRangeSpTor2DV2D idx_range_sptor2Dv2D_tor2Dsplit(
            get_idx_range(fdistribu_tn_sptor2Dv2D_tor2Dsplit));
    IdxRangeSpV2DTor2D idxrange_spv2Dtor2D_v2Dsplit(
            get_idx_range(fdistribu_buffer_spv2Dtor2D_v2Dsplit));
    IdxRangeTor2D idxrange_tor2D(idxrange_spv2Dtor2D_v2Dsplit);
    IdxRangeSpTor2D idxrange_glob_sptor2d(idxrange_spv2Dtor2D_v2Dsplit);

    //---------------------------------------------------------------------
    //-- Allocate data
    //---------------------------------------------------------------------
    DVectorFieldMem<IdxRangeTor2D, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>> gradPhi_cov_alloc(
            idxrange_tor2D);
    DVectorField<IdxRangeTor2D, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>> gradPhi_cov
            = get_field(gradPhi_cov_alloc);

    // TODO: Move diagnostics to their own class
    DFieldMemSpTor2D
            density_sptor2D_alloc("density_sptor2D (PredCorr::operator())", idxrange_glob_sptor2d);
    DFieldMemSpTor2D temperature_sptor2D_alloc(
            "temperature_sptor2D (PredCorr::operator())",
            idxrange_glob_sptor2d);
    DFieldMemSpTor2D
            Upar_sptor2D_alloc("Upar_sptor2D (PredCorr::operator())", idxrange_glob_sptor2d);
    DFieldSpTor2D density_sptor2D(density_sptor2D_alloc);
    DFieldSpTor2D temperature_sptor2D(temperature_sptor2D_alloc);
    DFieldSpTor2D Upar_sptor2D(Upar_sptor2D_alloc);

    //---------------------------------------------------------------------
    //-- Step 0 : Compute electrostatic potential and its derivatives
    //---------------------------------------------------------------------

    //--> Poisson solver
    steady_clock::time_point start_timer = steady_clock::now();
    m_qn_solver(
            electrostatic_potential,
            gradPhi_cov,
            get_const_field(fdistribu_tn_sptor2Dv2D_tor2Dsplit),
            timers_timestepper);
    timers_timestepper["QN equation"]
            += std::chrono::duration<double>(steady_clock::now() - start_timer).count();

    for (int iter_run = 0; iter_run < nbiter + 1; ++iter_run) {
        if (rank == 0) {
            cout << "iter_run = " << iter_run << " / " << nbiter
                 << " ; iter_simu = " << iter_globsimu << "; time_simu = " << time_globsimu << endl;
        }

        // --> Predictor-corrector iteration
        for (int iter_predcorr = m_max_iter_pred_corr; iter_predcorr >= 1; --iter_predcorr) {
            int is_final_substep = (iter_predcorr == 1);
            double const predratio = 1. / pow(2., (iter_predcorr - 1));
            double const effectivedt = predratio * m_deltat;

            //--> Copy f(tn) into f(tn+1)
            start_timer = steady_clock::now();
            ddc::parallel_deepcopy(
                    fdistribu_tnp1_sptor2Dv2D_tor2Dsplit,
                    fdistribu_tn_sptor2Dv2D_tor2Dsplit);
            timers_timestepper["Copy of f"]
                    += std::chrono::duration<double>(steady_clock::now() - start_timer).count();

            // --> Collision operator on nbstep_collision * dt
            if (m_nbstep_collisions != -1) {
                if (is_final_substep && iter_run % m_nbstep_collisions == 0) {
                    if (rank == 0) {
                        std::cout << iter_run << "- Collision operator" << std::endl;
                    }
                    start_timer = steady_clock::now();
                    (*m_collision_operator)(
                            fdistribu_tnp1_sptor2Dv2D_tor2Dsplit,
                            m_nbstep_collisions * m_deltat);
                    timers_timestepper["Collisions"]
                            += std::chrono::duration<double>(steady_clock::now() - start_timer)
                                       .count();
                }
            }

            // --> Solve Vlasov
            start_timer = steady_clock::now();
            m_vlasov_solver(
                    fdistribu_tnp1_sptor2Dv2D_tor2Dsplit,
                    fdistribu_buffer_spv2Dtor2D_v2Dsplit,
                    get_const_field(electrostatic_potential),
                    get_const_field(gradPhi_cov),
                    effectivedt,
                    timers_timestepper);
            timers_timestepper["Vlasov equation"]
                    += std::chrono::duration<double>(steady_clock::now() - start_timer).count();

            //--> Poisson solver
            start_timer = steady_clock::now();
            m_qn_solver(
                    electrostatic_potential,
                    gradPhi_cov,
                    get_const_field(fdistribu_tnp1_sptor2Dv2D_tor2Dsplit),
                    timers_timestepper);
            timers_timestepper["QN equation"]
                    += std::chrono::duration<double>(steady_clock::now() - start_timer).count();
        }

        //--> Copy f(tn) into f(tn+1)
        start_timer = steady_clock::now();
        ddc::parallel_deepcopy(
                fdistribu_tn_sptor2Dv2D_tor2Dsplit,
                fdistribu_tnp1_sptor2Dv2D_tor2Dsplit);
        timers_timestepper["Copy of f"]
                += std::chrono::duration<double>(steady_clock::now() - start_timer).count();

        //----------------------------------------------
        // Save in I/O file
        //----------------------------------------------

        if ((iter_run % nbstep_diag == 0) && (iter_run > 0)) {
            iter_diags = iter_diags + 1;
            ddc::expose_to_pdi("iter_glob", iter_globsimu);
            ddc::expose_to_pdi("nb_restart", m_nb_restart);
            if (iter_run < nbiter + 1) {
                steady_clock::time_point const start_diag_moments = steady_clock::now();

                Kokkos::Profiling::pushRegion("(GX) ComputeDiagnostics");
                start_timer = steady_clock::now();
                // --> Compute Fluid moments and transfer them to Host
                m_fluid_moments_op.compute_all_moments(
                        MPI_COMM_WORLD,
                        density_sptor2D,
                        Upar_sptor2D,
                        temperature_sptor2D,
                        get_const_field(fdistribu_tnp1_sptor2Dv2D_tor2Dsplit));
                timers_diagnostics["Moments/computation"]
                        += std::chrono::duration<double>(steady_clock::now() - start_timer).count();

                // --> Transfer the fluid moments
                start_timer = steady_clock::now();
                auto density_sptor2D_host_alloc = ddc::create_mirror_view(density_sptor2D);
                auto temperature_sptor2D_host_alloc = ddc::create_mirror_view(temperature_sptor2D);
                auto Upar_sptor2D_host_alloc = ddc::create_mirror_view(Upar_sptor2D);
                DFieldSpTor2D_host density_sptor2D_host(density_sptor2D_host_alloc);
                DFieldSpTor2D_host temperature_sptor2D_host(temperature_sptor2D_host_alloc);
                DFieldSpTor2D_host Upar_sptor2D_host(Upar_sptor2D_host_alloc);
                ddc::parallel_deepcopy(density_sptor2D_host, density_sptor2D);
                ddc::parallel_deepcopy(Upar_sptor2D_host, Upar_sptor2D);
                ddc::parallel_deepcopy(temperature_sptor2D_host, temperature_sptor2D);

                // --> Transfer the electrostatic potential
                auto electrostatic_potential_host_alloc
                        = ddc::create_mirror_view(electrostatic_potential);
                DFieldTor2D_host electrostatic_potential_host(electrostatic_potential_host_alloc);
                ddc::parallel_deepcopy(electrostatic_potential_host, electrostatic_potential);

                timers_diagnostics["Moments/GPU-CPU transfers"]
                        += std::chrono::duration<double>(steady_clock::now() - start_timer).count();
                Kokkos::Profiling::popRegion();

                Kokkos::Profiling::pushRegion("(GX) WriteDiagnostics");
                start_timer = steady_clock::now();

                if (rank == 0) {
                    std::cout << " ---> Save diagnostic " << iter_diags << " at iteration "
                              << iter_globsimu << " for time " << time_globsimu << std::endl;
                    std::cout << " -----> Not distributed quantities " << std::endl;
                    ddc::PdiEvent("write_notdistrib_changed_quantities")
                            .with("iter_diags", iter_diags)
                            .with("time_diags", time_globsimu)
                            .with("density", density_sptor2D_host)
                            .with("temperature", temperature_sptor2D_host)
                            .with("Upar", Upar_sptor2D_host)
                            .with("electrostatic_potential", electrostatic_potential_host);
                }

                timers_diagnostics["Moments/file writing"]
                        += std::chrono::duration<double>(steady_clock::now() - start_timer).count();
                Kokkos::Profiling::popRegion();

                timers_diagnostics["Moments"]
                        += std::chrono::duration<double>(steady_clock::now() - start_diag_moments)
                                   .count();
            }
            if ((iter_run % nbstep_fdistribu == 0) || (iter_run == nbiter)) {
                steady_clock::time_point const start_diag_restart = steady_clock::now();

                iter_fdistribu = iter_fdistribu + 1;

                // --> Transfer the distribution function
                Kokkos::Profiling::pushRegion("(GX) ComputeCheckpointing");
                start_timer = steady_clock::now();
                auto fdistribu_sptor2Dv2D_tor2Dsplit_host_alloc
                        = ddc::create_mirror_view(fdistribu_tn_sptor2Dv2D_tor2Dsplit);
                DFieldSpTor2DV2D_host fdistribu_sptor2Dv2D_tor2Dsplit_host(
                        fdistribu_sptor2Dv2D_tor2Dsplit_host_alloc);
                ddc::parallel_deepcopy(
                        fdistribu_sptor2Dv2D_tor2Dsplit_host,
                        fdistribu_tnp1_sptor2Dv2D_tor2Dsplit);

                timers_diagnostics["Checkpointing/GPU-CPU transfers"]
                        += std::chrono::duration<double>(steady_clock::now() - start_timer).count();
                Kokkos::Profiling::popRegion();

                if (rank == 0) {
                    std::cout << " ---> Save distribution function at iteration " << iter_globsimu
                              << " for time " << time_globsimu << std::endl;
                }
                Kokkos::Profiling::pushRegion("(GX) WriteCheckpointing");
                start_timer = steady_clock::now();

                ddc::PdiEvent("write_changed_quantities")
                        .with("iter_fdistribu", iter_fdistribu)
                        .with("time_fdistribu", time_globsimu)
                        .with("fdistribu", fdistribu_sptor2Dv2D_tor2Dsplit_host);

                timers_diagnostics["Checkpointing/file writing"]
                        += std::chrono::duration<double>(steady_clock::now() - start_timer).count();
                Kokkos::Profiling::popRegion();

                timers_diagnostics["Checkpointing"]
                        += std::chrono::duration<double>(steady_clock::now() - start_diag_restart)
                                   .count();
            }
        }
        time_globsimu = time_globsimu + m_deltat;
        iter_globsimu = iter_globsimu + 1;
    }
}
