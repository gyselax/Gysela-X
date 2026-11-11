// SPDX-License-Identifier: MIT
#pragma once

#include "Bstar.hpp"
#include "advection_field_tor3d.hpp"
#include "aliases_coordtransform_tokamaxi.hpp"
#include "collision_config_tokamaxi.hpp"
#include "collision_operator.hpp"
#include "diagnostics.hpp"
#include "geometry_tokamaxi.hpp"
#include "iqnsolver_tokamaxi.hpp"
#include "ivlasovsolver_tokamaxi.hpp"
#include "krook_radial_buffer.hpp"
#include "operators_tokamaxi.hpp"

class PredCorrTokamAxi
{
public:
    using CollisionOperatorType = CollisionOperator<CollisionConfigurationSpTor2DV2D>;
    using BstarOp = Bstar<ToroidalAxiToCartesianMapping, IdxRangeSpTor2DVpar>;
    using AdvecFieldSpatialOp = AdvectionFieldTor3D<
            ToroidalAxiToCartesianMapping,
            MetricTensorEvaluator<ToroidalAxiToCartesianMapping, CoordTor2D>,
            IdxRangeTor2D,
            IdxRangeSpTor2DV2D>;

private:
    int64_t m_max_iter_pred_corr;
    int64_t m_nbstep_collisions;
    double m_deltat;
    std::unique_ptr<CollisionOperatorType> const& m_collision_operator;
    std::unique_ptr<KrookRadialBuffer> const& m_krook_radial_buffer;
    IVlasovSolverTokamAxi const& m_vlasov_solver;
    IQNSolverTokamAxi const& m_qn_solver;
    Diagnostics<BstarOp, AdvecFieldSpatialOp, IdxRangeSpTor2DV2D>& m_diagnostics;

public:
    PredCorrTokamAxi(
            std::unique_ptr<CollisionOperatorType> const& collision_operator,
            std::unique_ptr<KrookRadialBuffer> const& krook_radial_buffer,
            IVlasovSolverTokamAxi const& vlasov_solver,
            IQNSolverTokamAxi const& qn_solver,
            Diagnostics<BstarOp, AdvecFieldSpatialOp, IdxRangeSpTor2DV2D>& diagnostics,
            double deltat,
            int64_t nbstep_collisions,
            int64_t max_iter_pred_corr = 2);

    void operator()(
            DFieldSpTor2DV2D fdistribu_tn_sptor2Dv2D_tor2Dsplit,
            DFieldSpTor2DV2D fdistribu_tnp1_sptor2Dv2D_tor2Dsplit,
            DFieldSpV2DTor2D fdistribu_buffer_spv2Dtor2D_v2Dsplit,
            DFieldTor2D electrostatic_potential,
            int64_t& iter_globsimu,
            double& time_globsimu,
            int64_t const nbiter,
            Timers& timers_timestepper,
            Timers& timers_diagnostics);
};
