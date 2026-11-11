// SPDX-License-Identifier: MIT
#pragma once

#include "Bstar.hpp"
#include "aliases_coordtransform_tokamaxi.hpp"
#include "collision_config_tokamak.hpp"
#include "collision_operator.hpp"
#include "diagnostics.hpp"
#include "geometry_tokamak.hpp"
#include "geometry_torus.hpp"
#include "iqnsolver_tokamak.hpp"
#include "ivlasovsolver_tokamak.hpp"
#include "operators_tokamak.hpp"
#include "toroidal_axi_metric_tensor_evaluator.hpp"

class PredCorrTokamak
{
public:
    using CollisionOperatorType = CollisionOperator<CollisionConfigurationSpTor3DV2D>;
    using BstarOp = Bstar<ToroidalAxiToCartesianMapping, IdxRangeSpTor2DVpar>;
    using AdvecFieldSpatialOp = AdvectionFieldTor3D<
            ToroidalAxiToCartesianMapping,
            MetricTensorEvaluator<ToroidalAxiToCartesianMapping, CoordTor2D>,
            IdxRangeTor2D,
            IdxRangeSpTor3DV2D>;

private:
    int64_t m_max_iter_pred_corr;
    int64_t m_nbstep_collisions;
    double m_deltat;
    std::unique_ptr<CollisionOperatorType> const& m_collision_operator;
    IVlasovSolverTokamak const& m_vlasov_solver;
    IQNSolverTokamak const& m_qn_solver;
    Diagnostics<BstarOp, AdvecFieldSpatialOp, IdxRangeSpTor3DV2D>& m_diagnostics;

public:
    PredCorrTokamak(
            std::unique_ptr<CollisionOperatorType> const& collision_operator,
            IVlasovSolverTokamak const& vlasov_solver,
            IQNSolverTokamak const& qn_solver,
            Diagnostics<BstarOp, AdvecFieldSpatialOp, IdxRangeSpTor3DV2D>& diagnostics,
            double deltat,
            int64_t nbstep_collisions,
            int64_t max_iter_pred_corr = 2);

    void operator()(
            DFieldSpTor3DV2D fdistribu_tn_sptor3Dv2D_tor2Dsplit,
            DFieldSpTor3DV2D fdistribu_tnp1_sptor3Dv2D_tor2Dsplit,
            DFieldSpV2DTor3D fdistribu_buffer_spv2Dtor3D_v2Dsplit,
            DFieldTor3D electrostatic_potential,
            int64_t& iter_globsimu,
            double& time_globsimu,
            int64_t const nbiter,
            Timers& timers_timestepper,
            Timers& timers_diagnostics);
};
