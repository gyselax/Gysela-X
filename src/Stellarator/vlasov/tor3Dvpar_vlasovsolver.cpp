#include "tor3Dvpar_vlasovsolver.hpp"

Tor3DVparVlasovSolver::Tor3DVparVlasovSolver(
        stellarator_operators::AdvecFieldVpar const& advectionfield_vpar,
        stellarator_operators::AdvectionVpar const& advection_vpar,
        MPITransposeAllToAll<Tor3DSplit, V2DTor3DSplit> const& transpose
        //vlasov_vpar2dvpar::AdvecFieldTor2D const& advectionfield_tor2d,
        //vlasov_vpar2dvpar::AdvectionTor2D const& advection_tor2d,
        //vlasov_vpar2dvpar::AdvecFieldParallel const& advectionfield_parallel,
        //vlasov_vpar2dvpar::AdvectionParallel const& advection_parallel,
        )
    : m_advectionfield_vpar(advectionfield_vpar)
    , m_advection_vpar(advection_vpar)
    , m_transpose(transpose)
{
}

void Tor3DVparVlasovSolver::operator()(
        DFieldSpTor3DV2D const fdistribu_sptor2Dv2D_tor2Dsplit,
        DFieldSpV2DTor3D const fdistribu_buffer_spv2Dtor2D_v2Dsplit,
        DConstFieldTor3D const electrostatic_potential,
        DVectorConstField<IdxRangeTor3D, VectorIndexSet<Tor1_cov, Tor2_cov, Tor3_cov>> const
                gradPhi_cov,
        double dt,
        Timers& timers) const
{
}
