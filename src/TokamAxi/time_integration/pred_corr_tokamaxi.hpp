// SPDX-License-Identifier: MIT
#pragma once

#include "Bstar.hpp"
#include "aliases_coordtransform_tokamaxi.hpp"
#include "collision_config_tokamaxi.hpp"
#include "collision_operator.hpp"
#include "diagnostics.hpp"
#include "geometry_tokamaxi.hpp"
#include "iqnsolver.hpp"
#include "ivlasovsolver.hpp"
#include "krook_radial_buffer.hpp"
#include "toroidal_axi_metric_tensor_evaluator.hpp"
class PredCorr
#include "iqnsolver_tokamaxi.hpp"
#include "ivlasovsolver_tokamaxi.hpp"
#include "toroidal_axi_metric_tensor_evaluator.hpp"

class PredCorrTokamAxi
{
public:
    using CollisionOperatorType = CollisionOperator<
            CollisionConfiguration<Species, GridTor1, GridTor2, GridVpar, GridMu>>;
    using BstarOp = Bstar<ToroidalAxiToCartesianMapping, IdxRangeSpTor2DVpar>;

private:
    int64_t m_max_iter_pred_corr;
    int64_t m_nbstep_collisions;
    double m_deltat;
    std::unique_ptr<CollisionOperatorType> const& m_collision_operator;
<<<<<<< HEAD:src/TokamAxi/time_integration/pred_corr.hpp
    std::unique_ptr<KrookRadialBuffer> const& m_krook_radial_buffer;
    IVlasovSolver const& m_vlasov_solver;
    IQNSolver const& m_qn_solver;
=======
    IVlasovSolverTokamAxi const& m_vlasov_solver;
    IQNSolverTokamAxi const& m_qn_solver;
>>>>>>> devel:src/TokamAxi/time_integration/pred_corr_tokamaxi.hpp
    Diagnostics<BstarOp, IdxRangeSpTor2DV2D>& m_diagnostics;

public:
    PredCorrTokamAxi(
            std::unique_ptr<CollisionOperatorType> const& collision_operator,
<<<<<<< HEAD:src/TokamAxi/time_integration/pred_corr.hpp
            std::unique_ptr<KrookRadialBuffer> const& krook_radial_buffer,
            IVlasovSolver const& vlasov_solver,
            IQNSolver const& qn_solver,
=======
            IVlasovSolverTokamAxi const& vlasov_solver,
            IQNSolverTokamAxi const& qn_solver,
>>>>>>> devel:src/TokamAxi/time_integration/pred_corr_tokamaxi.hpp
            Diagnostics<BstarOp, IdxRangeSpTor2DV2D>& diagnostics,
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
