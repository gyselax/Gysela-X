// SPDX-License-Identifier: MIT
#pragma once

#include <unordered_map>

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
    int32_t m_max_iter_pred_corr;
    int32_t m_nbstep_collisions;
    int32_t m_nb_restart;
    double m_deltat;
    std::unique_ptr<CollisionOperatorType> const& m_collision_operator;
    IVlasovSolver const& m_vlasov_solver;
    IQNSolver const& m_qn_solver;
    MPITransposeAllToAll<Tor2DSplit, V2DSplit> const& m_transpose;
    FluidMoments<BstarTokamAxi, IdxRangeSpTor2DV2D> m_fluid_moments_op;

public:
    PredCorr(
            std::unique_ptr<CollisionOperatorType> const& collision_operator,
            IVlasovSolver const& vlasov_solver,
            IQNSolver const& qn_solver,
            MPITransposeAllToAll<Tor2DSplit, V2DSplit> const& transpose,
            FluidMoments<BstarTokamAxi, IdxRangeSpTor2DV2D> fluid_moments_op,
            double deltat,
            int32_t nbstep_collisions,
            int32_t nb_restart,
            int32_t max_iter_pred_corr = 2);

    void operator()(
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
            std::unordered_map<std::string, double>& timers_diagnostics);
};
