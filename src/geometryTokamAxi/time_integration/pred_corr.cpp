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
        FluidMoments<BstarTokamAxi> fluid_moments_op,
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
        DFieldTor2D electrostatic_potential,
        int64_t& iter_globsimu,
        int64_t& iter_fdistribu,
        int64_t& iter_diags,
        double& time_globsimu,
        double& time_algo,
        double& time_write,
        int32_t const nbiter,
        int32_t const nbstep_fdistribu,
        int32_t const nbstep_diag)
{
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    IdxRangeSpTor2DV2D idx_range_sptor2Dv2D_tor2Dsplit(
            m_transpose.get_local_idx_range<Tor2DSplit>());
    IdxRangeSpV2DTor2D idxrange_spv2Dtor2D_v2Dsplit(m_transpose.get_local_idx_range<V2DSplit>());

    //---------------------------------------------------------------------
    //-- Allocate data
    //---------------------------------------------------------------------

    // fdistribu at time tn+1 on the Tor2DDistributed layout
    DFieldMemSpTor2DV2D fdistribu_tnp1_sptor2Dv2D_tor2Dsplit_alloc(idx_range_sptor2Dv2D_tor2Dsplit);
    DFieldSpTor2DV2D fdistribu_tnp1_sptor2Dv2D_tor2Dsplit
            = get_field(fdistribu_tnp1_sptor2Dv2D_tor2Dsplit_alloc);

    // temporary fdistribu on the V2DDistributed layout
    DFieldMemSpV2DTor2D fdistribu_buffer_spv2Dtor2D_v2Dsplit_alloc(idxrange_spv2Dtor2D_v2Dsplit);
    DFieldSpV2DTor2D fdistribu_buffer_spv2Dtor2D_v2Dsplit
            = get_field(fdistribu_buffer_spv2Dtor2D_v2Dsplit_alloc);

    auto fdistribu_sptor2Dv2D_tor2Dsplit_host_alloc
            = ddc::create_mirror_view(fdistribu_tn_sptor2Dv2D_tor2Dsplit);
    DFieldSpTor2DV2D_host fdistribu_sptor2Dv2D_tor2Dsplit_host(
            fdistribu_sptor2Dv2D_tor2Dsplit_host_alloc);

    auto electrostatic_potential_host_alloc = ddc::create_mirror_view(electrostatic_potential);
    DFieldTor2D_host electrostatic_potential_host(electrostatic_potential_host_alloc);

    IdxRangeTor2D idxrange_tor2D(idxrange_spv2Dtor2D_v2Dsplit);
    DVectorFieldMem<IdxRangeTor2D, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>> gradPhi_cov_alloc(
            idxrange_tor2D);
    DVectorField<IdxRangeTor2D, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>> gradPhi_cov
            = get_field(gradPhi_cov_alloc);


    IdxRangeSpTor2D idxrange_glob_sptor2d(idxrange_spv2Dtor2D_v2Dsplit);
    // TODO: Move diagnostics to their own class
    DFieldMemSpTor2D density_sptor2D_alloc(idxrange_glob_sptor2d);
    DFieldMemSpTor2D temperature_sptor2D_alloc(idxrange_glob_sptor2d);
    DFieldMemSpTor2D flux_rho_sptor2D_alloc(idxrange_glob_sptor2d);
    DFieldMemSpTor2D flux_theta_sptor2D_alloc(idxrange_glob_sptor2d);
    DFieldMemSpTor2D Upar_sptor2D_alloc(idxrange_glob_sptor2d);
    DFieldSpTor2D density_sptor2D(density_sptor2D_alloc);
    DFieldSpTor2D temperature_sptor2D(temperature_sptor2D_alloc);
    DFieldSpTor2D flux_rho_sptor2D(flux_rho_sptor2D_alloc);
    DFieldSpTor2D flux_theta_sptor2D(flux_theta_sptor2D_alloc);
    DFieldSpTor2D Upar_sptor2D(Upar_sptor2D_alloc);

    auto density_sptor2D_host_alloc = ddc::create_mirror_view(density_sptor2D);
    auto temperature_sptor2D_host_alloc = ddc::create_mirror_view(temperature_sptor2D);
    auto flux_rho_sptor2D_host_alloc = ddc::create_mirror_view(flux_rho_sptor2D);
    auto flux_theta_sptor2D_host_alloc = ddc::create_mirror_view(flux_theta_sptor2D);
    auto Upar_sptor2D_host_alloc = ddc::create_mirror_view(Upar_sptor2D);
    DFieldSpTor2D_host density_sptor2D_host(density_sptor2D_host_alloc);
    DFieldSpTor2D_host temperature_sptor2D_host(temperature_sptor2D_host_alloc);
    DFieldSpTor2D_host flux_rho_sptor2D_host(flux_rho_sptor2D_host_alloc);
    DFieldSpTor2D_host flux_theta_sptor2D_host(flux_theta_sptor2D_host_alloc);
    DFieldSpTor2D_host Upar_sptor2D_host(Upar_sptor2D_host_alloc);

    //---------------------------------------------------------------------
    //-- Step 0 : Compute electrostatic potential and its derivatives
    //---------------------------------------------------------------------
    //VG// [TODO] See if we keep this first because redundant with the
    //VG//  fact to read the electrostatic potential
    //--> Get the values of f(tn) on the V2DDistributed layout
    m_transpose(
            Kokkos::DefaultExecutionSpace(),
            fdistribu_buffer_spv2Dtor2D_v2Dsplit,
            get_const_field(fdistribu_tn_sptor2Dv2D_tor2Dsplit));

    //--> Poisson solver
    m_qn_solver(
            electrostatic_potential,
            gradPhi_cov,
            get_const_field(fdistribu_buffer_spv2Dtor2D_v2Dsplit));

    for (int iter_run = 0; iter_run < nbiter + 1; ++iter_run) {
        steady_clock::time_point const start_algo = steady_clock::now();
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
            ddc::parallel_deepcopy(
                    fdistribu_tnp1_sptor2Dv2D_tor2Dsplit,
                    fdistribu_tn_sptor2Dv2D_tor2Dsplit);

            // --> Collision operator on nbstep_collision * dt
            if (m_nbstep_collisions != -1) {
                if (is_final_substep && iter_run % m_nbstep_collisions == 0) {
                    if (rank == 0) {
                        std::cout << iter_run << "- Collision operator" << std::endl;
                    }
                    (*m_collision_operator)(
                            fdistribu_tnp1_sptor2Dv2D_tor2Dsplit,
                            m_nbstep_collisions * m_deltat);
                }
            }
            // --> Solve Vlasov
            m_vlasov_solver(
                    fdistribu_tnp1_sptor2Dv2D_tor2Dsplit,
                    fdistribu_buffer_spv2Dtor2D_v2Dsplit,
                    get_const_field(electrostatic_potential),
                    get_const_field(gradPhi_cov),
                    effectivedt);

            //--> Get the values of allfdistribu on the V2DDistributed layout
            m_transpose(
                    Kokkos::DefaultExecutionSpace(),
                    fdistribu_buffer_spv2Dtor2D_v2Dsplit,
                    get_const_field(fdistribu_tnp1_sptor2Dv2D_tor2Dsplit));

            //--> Poisson solver
            m_qn_solver(
                    electrostatic_potential,
                    gradPhi_cov,
                    get_const_field(fdistribu_buffer_spv2Dtor2D_v2Dsplit));
        }

        //--> Copy f(tn) into f(tn+1)
        ddc::parallel_deepcopy(
                fdistribu_tn_sptor2Dv2D_tor2Dsplit,
                fdistribu_tnp1_sptor2Dv2D_tor2Dsplit);

        steady_clock::time_point const end_algo = steady_clock::now();
        time_algo += std::chrono::duration<double>(end_algo - start_algo).count();

        //----------------------------------------------
        // Save in I/O file
        //----------------------------------------------
        steady_clock::time_point const start_write = steady_clock::now();
        if ((iter_run % nbstep_diag == 0) && (iter_run > 0)) {
            iter_diags = iter_diags + 1;
            ddc::expose_to_pdi("iter_glob", iter_globsimu);
            ddc::expose_to_pdi("nb_restart", m_nb_restart);
            if (iter_run < nbiter + 1) {
                // --> Compute Fluid moments and transfer them to Host
                m_fluid_moments_op.compute_all_moments(
                        MPI_COMM_WORLD,
                        density_sptor2D,
                        Upar_sptor2D,
                        temperature_sptor2D,
                        flux_rho_sptor2D,
                        flux_theta_sptor2D,
                        get_const_field(fdistribu_buffer_spv2Dtor2D_v2Dsplit),
                        get_const_field(gradPhi_cov));
                ddc::parallel_deepcopy(density_sptor2D_host, density_sptor2D);
                ddc::parallel_deepcopy(Upar_sptor2D_host, Upar_sptor2D);
                ddc::parallel_deepcopy(temperature_sptor2D_host, temperature_sptor2D);
                ddc::parallel_deepcopy(flux_rho_sptor2D_host, flux_rho_sptor2D);
                ddc::parallel_deepcopy(flux_theta_sptor2D_host, flux_theta_sptor2D);
                // --> Transfer electrostatic potential
                ddc::parallel_deepcopy(electrostatic_potential_host, electrostatic_potential);
                if (rank == 0) {
                    std::cout << " ---> Save diagnostic " << iter_diags << " at iteration "
                              << iter_globsimu << " for time " << time_globsimu << std::endl;
                    std::cout << " -----> Not distributed quantities " << std::endl;
                    ddc::PdiEvent("write_notdistrib_changed_quantities")
                            .with("iter_diags", iter_diags)
                            .with("time_diags", time_globsimu)
                            .with("density", density_sptor2D_host)
                            .with("temperature", temperature_sptor2D_host)
                            .with("flux_rho", flux_rho_sptor2D_host)
                            .with("flux_theta", flux_theta_sptor2D_host)
                            .with("Upar", Upar_sptor2D_host)
                            .with("electrostatic_potential", electrostatic_potential_host);
                }
            }
            if ((iter_run % nbstep_fdistribu == 0) || (iter_run == nbiter)) {
                iter_fdistribu = iter_fdistribu + 1;
                ddc::parallel_deepcopy(
                        fdistribu_sptor2Dv2D_tor2Dsplit_host,
                        fdistribu_tnp1_sptor2Dv2D_tor2Dsplit);
                if (rank == 0) {
                    std::cout << " ---> Save distribution function at iteration " << iter_globsimu
                              << " for time " << time_globsimu << std::endl;
                }
                ddc::PdiEvent("write_changed_quantities")
                        .with("iter_fdistribu", iter_fdistribu)
                        .with("time_fdistribu", time_globsimu)
                        .with("fdistribu", fdistribu_sptor2Dv2D_tor2Dsplit_host);
            }

            steady_clock::time_point const end_write = steady_clock::now();
            time_write += std::chrono::duration<double>(end_write - start_write).count();
        }
        time_globsimu = time_globsimu + m_deltat;
        iter_globsimu = iter_globsimu + 1;
    }
}

