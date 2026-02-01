// SPDX-License-Identifier: MIT
#pragma once
#include "BstarTokamAxi.hpp"
#include "collision_configuration.hpp"
#include "collision_operator.hpp"
#include "fluid_moments.hpp"
#include "geometry_tokamaxi.hpp"
#include "iqnsolver.hpp"
#include "ivlasovsolver.hpp"
#include "mpitransposealltoall.hpp"

class PredCorr
{
public:
    using CollisionOperatorType = CollisionOperator<
            CollisionConfiguration<Species, GridTor1, GridTor2, GridVpar, GridMu>>;

private:
    int m_max_iter_pred_corr;
    int m_nbstep_collisions;
    int m_nb_restart;
    double m_deltat;
    std::unique_ptr<CollisionOperatorType> const& m_collision_operator;
    IVlasovSolver const& m_vlasov_solver;
    IQNSolver const& m_qn_solver;
    MPITransposeAllToAll<Tor2DSplit, V2DSplit> const& m_transpose;
    FluidMoments<BstarTokamAxi> m_fluid_moments_op;
    IdxRangeSpV2DTor2D m_idxrange_spv2Dtor2D_v2Dsplit;

public:
    PredCorr(
            std::unique_ptr<CollisionOperatorType> const& collision_operator,
            IVlasovSolver const& vlasov_solver,
            IQNSolver const& qn_solver,
            MPITransposeAllToAll<Tor2DSplit, V2DSplit> const& transpose,
            FluidMoments<BstarTokamAxi> fluid_moments_op,
            double deltat,
            int nbstep_collisions,
            int nb_restart,
            int max_iter_pred_corr = 2);

    void operator()(
            DFieldSpTor2DV2D fdistribu_tn_sptor2Dv2D_tor2Dsplit,
            DFieldTor2D electrostatic_potential,
            long int& iter_globsimu,
            long int& iter_fdistribu,
            long int& iter_diags,
            double& time_globsimu,
            double& time_algo,
            double& time_write,
            int const nbiter,
            int const nbstep_fdistribu,
            int const nbstep_diag);
};
