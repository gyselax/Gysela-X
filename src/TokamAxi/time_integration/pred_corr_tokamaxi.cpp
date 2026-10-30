// SPDX-License-Identifier: MIT
#include <ddc/pdi.hpp>

#include <pdi.h>

#include "pred_corr_tokamaxi.hpp"
#include "timers.hpp"

using std::cout;
using std::endl;

PredCorrTokamAxi::PredCorrTokamAxi(
        std::unique_ptr<CollisionOperatorType> const& collision_operator,
        std::unique_ptr<KrookOp> const& krook_operator,
        IVlasovSolverTokamAxi const& vlasov_solver,
        IQNSolverTokamAxi const& qn_solver,
        Diagnostics<BstarOp, AdvecFieldSpatialOp, IdxRangeSpTor2DV2D>& diagnostics,
        double deltat,
        int64_t nbstep_collisions,
        int64_t max_iter_pred_corr)
    : m_max_iter_pred_corr(max_iter_pred_corr)
    , m_nbstep_collisions(nbstep_collisions)
    , m_deltat(deltat)
    , m_collision_operator(collision_operator)
    , m_krook_operator(krook_operator)
    , m_vlasov_solver(vlasov_solver)
    , m_qn_solver(qn_solver)
    , m_diagnostics(diagnostics)
{
    assert((collision_operator == nullptr) || (m_nbstep_collisions != -1));
}

void PredCorrTokamAxi::operator()(
        DFieldSpTor2DV2D fdistribu_tn_sptor2Dv2D_tor2Dsplit,
        DFieldSpTor2DV2D fdistribu_tnp1_sptor2Dv2D_tor2Dsplit,
        DFieldSpV2DTor2D fdistribu_buffer_spv2Dtor2D_v2Dsplit,
        DFieldTor2D electrostatic_potential,
        int64_t& iter_globsimu,
        double& time_globsimu,
        int64_t const nbiter,
        Timers& timers_timestepper,
        Timers& timers_diagnostics)
{
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    size_t mem_free, mem_total, line;

    IdxRangeSpV2DTor2D idxrange_spv2Dtor2D_v2Dsplit(
            get_idx_range(fdistribu_buffer_spv2Dtor2D_v2Dsplit));
    IdxRangeTor2D idxrange_tor2D(idxrange_spv2Dtor2D_v2Dsplit);
    IdxRangeSpTor2D idxrange_glob_sptor2d(idxrange_spv2Dtor2D_v2Dsplit);

    //---------------------------------------------------------------------
    //-- Allocate data
    //---------------------------------------------------------------------
    // Electric potential distributed in space
    IdxRangeSpTor2DMu idxrange_sptor2dmu_tor2Dsplit(
            get_idx_range(fdistribu_tn_sptor2Dv2D_tor2Dsplit));
    DVectorFieldMem<IdxRangeSpTor2DMu, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>>
            gradPhi_cov_tor2Dsplit_alloc("gradPhi_cov_tor2Dsplit", idxrange_sptor2dmu_tor2Dsplit);
    DVectorField<IdxRangeSpTor2DMu, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>>
            gradPhi_cov_tor2Dsplit = get_field(gradPhi_cov_tor2Dsplit_alloc);
    // Electric potential distributed in velocity
    IdxRangeSpMuTor2D idxrange_spmutor2d_v2Dsplit(
            get_idx_range(fdistribu_buffer_spv2Dtor2D_v2Dsplit));
    DVectorFieldMem<IdxRangeSpMuTor2D, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>>
            gradPhi_cov_v2Dsplit_alloc("gradPhi_cov_v2Dsplit", idxrange_spmutor2d_v2Dsplit);
    DVectorField<IdxRangeSpMuTor2D, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>>
            gradPhi_cov_v2Dsplit = get_field(gradPhi_cov_v2Dsplit_alloc);

    //---------------------------------------------------------------------
    //-- Step 0 : Compute electrostatic potential and its derivatives
    //---------------------------------------------------------------------

    //--> Poisson solver
    auto wtime = Timers::get_time();
    Kokkos::fence(); hipMemGetInfo(&mem_free, &mem_total); std::cout << "QN equation " << (line = __LINE__) << " before " << ((mem_total-mem_free)/1024/1024) << std::endl;
    m_qn_solver(
            electrostatic_potential,
            gradPhi_cov_tor2Dsplit,
            gradPhi_cov_v2Dsplit,
            get_const_field(fdistribu_tn_sptor2Dv2D_tor2Dsplit),
            timers_timestepper);
    timers_timestepper.log("QN equation", wtime);
    Kokkos::fence(); hipMemGetInfo(&mem_free, &mem_total); std::cout << "QN equation " << line << " after " << ((mem_total-mem_free)/1024/1024) << std::endl;

    //--> Diagnostics which do not write restart data
    Kokkos::fence(); hipMemGetInfo(&mem_free, &mem_total); std::cout << "Diagnostics " << (line = __LINE__) << " before " << ((mem_total-mem_free)/1024/1024) << std::endl;
    m_diagnostics(
            0,
            iter_globsimu,
            time_globsimu,
            get_const_field(fdistribu_tn_sptor2Dv2D_tor2Dsplit),
            get_const_field(electrostatic_potential),
            get_const_field(gradPhi_cov_tor2Dsplit),
            false,
            timers_diagnostics);
    Kokkos::fence(); hipMemGetInfo(&mem_free, &mem_total); std::cout << "Diagnostics " << line << " after " << ((mem_total-mem_free)/1024/1024) << std::endl;

    for (int64_t iter_run = 1; iter_run < nbiter + 1; ++iter_run) {
        time_globsimu = time_globsimu + m_deltat;
        iter_globsimu = iter_globsimu + 1;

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
            Kokkos::fence(); hipMemGetInfo(&mem_free, &mem_total); std::cout << "Copy of f " << (line = __LINE__) << " before " << ((mem_total-mem_free)/1024/1024) << std::endl;
            ddc::parallel_deepcopy(
                    fdistribu_tnp1_sptor2Dv2D_tor2Dsplit,
                    fdistribu_tn_sptor2Dv2D_tor2Dsplit);
            timers_timestepper.log("Copy of f", wtime);
            Kokkos::fence(); hipMemGetInfo(&mem_free, &mem_total); std::cout << "Copy of f " << line << " after " << ((mem_total-mem_free)/1024/1024) << std::endl;

            // --> Collision operator on nbstep_collision * dt
            if (m_nbstep_collisions != -1) {
                if (is_final_substep && iter_run % m_nbstep_collisions == 0) {
                    if (rank == 0) {
                        std::cout << iter_run << "- Collision operator" << std::endl;
                    }
                    Kokkos::fence(); hipMemGetInfo(&mem_free, &mem_total); std::cout << "Collisions " << (line = __LINE__) << " before " << ((mem_total-mem_free)/1024/1024) << std::endl;
                    (*m_collision_operator)(
                            fdistribu_tnp1_sptor2Dv2D_tor2Dsplit,
                            m_nbstep_collisions * m_deltat);
                    timers_timestepper.log("Collisions", wtime);
                    Kokkos::fence(); hipMemGetInfo(&mem_free, &mem_total); std::cout << "Collisions " << line << " after " << ((mem_total-mem_free)/1024/1024) << std::endl;
                }
            }

            // --> Krook relaxation for damping numerical errors
            if (m_krook_operator) {
                (*m_krook_operator)(fdistribu_tnp1_sptor2Dv2D_tor2Dsplit, effectivedt);
                timers_timestepper.log("Krook relaxation", wtime);
            }

            // --> Solve Vlasov
            Kokkos::fence(); hipMemGetInfo(&mem_free, &mem_total); std::cout << "Vlasov equation " << (line = __LINE__) << " before " << ((mem_total-mem_free)/1024/1024) << std::endl;
            m_vlasov_solver(
                    fdistribu_tnp1_sptor2Dv2D_tor2Dsplit,
                    fdistribu_buffer_spv2Dtor2D_v2Dsplit,
                    get_const_field(gradPhi_cov_tor2Dsplit),
                    get_const_field(gradPhi_cov_v2Dsplit),
                    effectivedt,
                    timers_timestepper);
            timers_timestepper.log("Vlasov equation", wtime);
            Kokkos::fence(); hipMemGetInfo(&mem_free, &mem_total); std::cout << "Vlasov equation " << line << " after " << ((mem_total-mem_free)/1024/1024) << std::endl;

            //--> Poisson solver
            Kokkos::fence(); hipMemGetInfo(&mem_free, &mem_total); std::cout << "QN equation " << (line = __LINE__) << " before " << ((mem_total-mem_free)/1024/1024) << std::endl;
            m_qn_solver(
                    electrostatic_potential,
                    gradPhi_cov_tor2Dsplit,
                    gradPhi_cov_v2Dsplit,
                    get_const_field(fdistribu_tnp1_sptor2Dv2D_tor2Dsplit),
                    timers_timestepper);
            timers_timestepper.log("QN equation", wtime);
            Kokkos::fence(); hipMemGetInfo(&mem_free, &mem_total); std::cout << "QN equation " << line << " after " << ((mem_total-mem_free)/1024/1024) << std::endl;
        }

        //--> Copy f(tn) into f(tn+1)
        Kokkos::fence(); hipMemGetInfo(&mem_free, &mem_total); std::cout << "Copy of f " << (line = __LINE__) << " before " << ((mem_total-mem_free)/1024/1024) << std::endl;
        ddc::parallel_deepcopy(
                fdistribu_tn_sptor2Dv2D_tor2Dsplit,
                fdistribu_tnp1_sptor2Dv2D_tor2Dsplit);
        timers_timestepper.log("Copy of f", wtime);
        Kokkos::fence(); hipMemGetInfo(&mem_free, &mem_total); std::cout << "Copy of f " << line << " after " << ((mem_total-mem_free)/1024/1024) << std::endl;

        //----------------------------------------------
        // Save in I/O file
        //----------------------------------------------

        //--> Diagnostics (forcing restart data if `iter_run == nbiter`)
        Kokkos::fence(); hipMemGetInfo(&mem_free, &mem_total); std::cout << "Diagnostics " << (line = __LINE__) << " before " << ((mem_total-mem_free)/1024/1024) << std::endl;
        m_diagnostics(
                iter_run,
                iter_globsimu,
                time_globsimu,
                get_const_field(fdistribu_tn_sptor2Dv2D_tor2Dsplit),
                get_const_field(electrostatic_potential),
                get_const_field(gradPhi_cov_tor2Dsplit),
                (iter_run == nbiter),
                timers_diagnostics);
        Kokkos::fence(); hipMemGetInfo(&mem_free, &mem_total); std::cout << "Diagnostics " << line << " after " << ((mem_total-mem_free)/1024/1024) << std::endl;
    }
}
