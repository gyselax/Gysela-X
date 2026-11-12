// SPDX-License-Identifier: MIT

#pragma once

#include <mpi.h>

#include <ddc/ddc.hpp>

#include "coordinates_torus.hpp"
#include "geometry_velocity.hpp"
#include "mpitools.hpp"
#include "quadrature.hpp"
#include "species_info.hpp"

/**
 * @brief A class that computes the fluxes
 */
template <class BstarOp, class AdvectionFieldSpatialOp, class IdxRangeFdistribu>
class Fluxes
{
public:
    //VG:TODO Add a way to check that the distribution function is distributed in space.

    /// The index range on which the fluxes are defined.
    using IdxRangeFlux = ddc::remove_dims_of_t<IdxRangeFdistribu, GridVpar, GridMu>;

private:
    using IdxRangeBstar = typename BstarOp::idxrange_Bstar;
    using IdxRangeB = ddc::remove_dims_of_t<IdxRangeBstar, Species, GridVpar>;
    using IdxRangeV2D = decltype(ddc::remove_dims_of(
            std::declval<IdxRangeFdistribu>(),
            std::declval<IdxRangeFlux>()));
    using IdxRangeSpatial = ddc::remove_dims_of_t<IdxRangeFlux, Species>;
    using IdxRangeGradGryoPhi = ddc::remove_dims_of_t<IdxRangeFdistribu, GridVpar>;

    using IdxFdistribu = typename IdxRangeFdistribu::discrete_element_type;
    using IdxBstar = typename IdxRangeBstar::discrete_element_type;
    using IdxB = typename IdxRangeB::discrete_element_type;
    using IdxVpar = typename IdxRangeVpar::discrete_element_type;
    using IdxMu = typename IdxRangeMu::discrete_element_type;
    using IdxFlux = typename IdxRangeFlux::discrete_element_type;
    using IdxGradGryoPhi = typename IdxRangeGradGryoPhi::discrete_element_type;

    using ConstFieldFdistribu = ConstField<double, IdxRangeFdistribu>;
    using DFieldFluxMem = FieldMem<double, IdxRangeFlux>;
    using DFieldFlux = Field<double, IdxRangeFlux>;
    using DConstFieldFlux = ConstField<double, IdxRangeFlux>;
    using DVectorFieldFluxMem = DVectorFieldMem<IdxRangeFlux, Tor3DBasis>;
    using DVectorFieldFlux = DVectorField<IdxRangeFlux, Tor3DBasis>;
    using DVectorConstFieldFlux = DVectorConstField<IdxRangeFlux, Tor3DBasis>;
    using DVectorConstFieldGradGryoPhi = DVectorConstField<IdxRangeGradGryoPhi, Tor3DBasis_cov>;

    Quadrature<IdxRangeV2D, IdxRangeFdistribu> m_integrate_v2d;
    BstarOp const& m_Bstars_op;
    AdvectionFieldSpatialOp const& m_advecfield_op;

    static KOKKOS_FUNCTION DVector<Tor1, Tor2, Tor3> compute_particle_flux_GC_contra_point(
            BstarOp const& Bstars_op,
            AdvectionFieldSpatialOp const& advecfield_op,
            DVectorConstFieldGradGryoPhi const& grad_gyroPhi_cov,
            IdxFdistribu const idx_fdistribu,
            double fdistribu_value)
    {
        IdxBstar const idx_bstar(idx_fdistribu);
        IdxB const idx_B(idx_fdistribu);
        double const jacobian_velocity = 2. * M_PI * Bstars_op.get_Bstar_parallel(idx_bstar);
        DVector<Tor1, Tor2, Tor3> const advecfield_gradtor3d_point
                = advecfield_op.compute_advecfield_tor3d(idx_fdistribu, grad_gyroPhi_cov);

        return jacobian_velocity * advecfield_gradtor3d_point * fdistribu_value;
    }

    static KOKKOS_FUNCTION DVector<Tor1, Tor2, Tor3> compute_parallel_momentum_flux_GC_contra_point(
            BstarOp const& Bstars_op,
            AdvectionFieldSpatialOp const& advecfield_op,
            DVectorConstFieldGradGryoPhi const& grad_gyroPhi_cov,
            IdxFdistribu const idx_fdistribu,
            double fdistribu_value)
    {
        IdxVpar const ivpar(idx_fdistribu);
        double const vpar = ddc::coordinate(ivpar);
        return compute_particle_flux_GC_contra_point(
                       Bstars_op,
                       advecfield_op,
                       grad_gyroPhi_cov,
                       idx_fdistribu,
                       fdistribu_value)
               * vpar;
    }

    static KOKKOS_FUNCTION DVector<Tor1, Tor2, Tor3> compute_energy_flux_GC_contra_point(
            BstarOp const& Bstars_op,
            AdvectionFieldSpatialOp const& advecfield_op,
            DVectorConstFieldGradGryoPhi const& grad_gyroPhi_cov,
            IdxFdistribu const idx_fdistribu,
            double fdistribu_value)
    {
        IdxVpar const ivpar(idx_fdistribu);
        IdxMu const imu(idx_fdistribu);
        IdxB const idx_B(idx_fdistribu);

        double const vpar = ddc::coordinate(ivpar);
        double const mu = ddc::coordinate(imu);
        double const B_norm = Bstars_op.get_B_norm()(idx_B);
        double const energy = 0.5 * vpar * vpar + mu * B_norm;

        return compute_particle_flux_GC_contra_point(
                       Bstars_op,
                       advecfield_op,
                       grad_gyroPhi_cov,
                       idx_fdistribu,
                       fdistribu_value)
               * energy;
    }

public:
    /**
     * The constructor for the operator.
     *
     * @param[in] integrate_v2d A quadrature method which integrates over the velocity space.
     * @param[in] Bstars_op Bstar defined on whole domain coordinates.
     * @param[in] advecfield_op Advection field operator.
     */
    Fluxes(Quadrature<IdxRangeV2D, IdxRangeFdistribu> integrate_v2d,
           BstarOp const& Bstars_op,
           AdvectionFieldSpatialOp const& advecfield_op)
        : m_integrate_v2d(integrate_v2d)
        , m_Bstars_op(Bstars_op)
        , m_advecfield_op(advecfield_op)
    {
    }

    ~Fluxes() = default;

    /**
     * Calculate the contravariant components of the guiding-centre fluxes. 
     *  Let A_advec.gradxi(species, tor3D) be the contravariant components of the total advection field in toroidal coordinates, 
     *  then the fluxes are defined as: 
     *  - Particle flux = \int F A_advec.gradxi d3v with d3v = 2 pi Bstar_parallel dvpar dmu
     *  - Parallel momentum flux = \int F A_advec.gradxi vpar d3v 
     *  - Kinetic energy flux = \int F A_advec.gradxi energy d3v with energy = 0.5 vpar^2 + mu B
     *
     * @param[out] particle_flux_GC The Particle flux of guiding-centres.
     * @param[out] parallel_momentum_flux_GC The Parallel momentum flux of guiding-centres.
     * @param[out] kinetic_energy_flux_GC The Kinetic energy flux of guiding-centres.
     * @param[in] fdistribu_tor2dsplit The distribution function of all species, distributed in space.
     * @param[in] grad_gyroPhi_cov Covariant gradient of the gyroaverage of Phi.
     */
    void compute_all_local_fluxes_GC_gradtor1(
            DFieldFlux const particle_flux_GC,
            DFieldFlux const parallel_momentum_flux_GC,
            DFieldFlux const kinetic_energy_flux_GC,
            ConstFieldFdistribu const fdistribu_tor2dsplit,
            DVectorConstFieldGradGryoPhi const& grad_gyroPhi_cov)
    {
        IdxRangeFlux idxrange_flux(get_idx_range(fdistribu_tor2dsplit));

        ddc::parallel_fill(particle_flux_GC, 0.0);
        ddc::parallel_fill(parallel_momentum_flux_GC, 0.0);
        ddc::parallel_fill(kinetic_energy_flux_GC, 0.0);

        BstarOp const Bstars_op_proxy = m_Bstars_op;
        AdvectionFieldSpatialOp const advecfield_op_proxy = m_advecfield_op;
        DVectorConstFieldGradGryoPhi const grad_gyroPhi_cov_proxy = grad_gyroPhi_cov;
        m_integrate_v2d(
                Kokkos::DefaultExecutionSpace(),
                particle_flux_GC[idxrange_flux],
                KOKKOS_LAMBDA(IdxFdistribu const idx_fdistribu_tor2dsplit) {
                    DVector<Tor1, Tor2, Tor3> particle_flux_GC_contra_point
                            = compute_particle_flux_GC_contra_point(
                                    Bstars_op_proxy,
                                    advecfield_op_proxy,
                                    grad_gyroPhi_cov_proxy,
                                    idx_fdistribu_tor2dsplit,
                                    fdistribu_tor2dsplit(idx_fdistribu_tor2dsplit));
                    return ddcHelper::get<Tor1>(particle_flux_GC_contra_point);
                });

        m_integrate_v2d(
                Kokkos::DefaultExecutionSpace(),
                parallel_momentum_flux_GC[idxrange_flux],
                KOKKOS_LAMBDA(IdxFdistribu const idx_fdistribu_tor2dsplit) {
                    DVector<Tor1, Tor2, Tor3> parallel_momentum_flux_GC_contra_point
                            = compute_parallel_momentum_flux_GC_contra_point(
                                    Bstars_op_proxy,
                                    advecfield_op_proxy,
                                    grad_gyroPhi_cov_proxy,
                                    idx_fdistribu_tor2dsplit,
                                    fdistribu_tor2dsplit(idx_fdistribu_tor2dsplit));
                    return ddcHelper::get<Tor1>(parallel_momentum_flux_GC_contra_point);
                });

        m_integrate_v2d(
                Kokkos::DefaultExecutionSpace(),
                kinetic_energy_flux_GC[idxrange_flux],
                KOKKOS_LAMBDA(IdxFdistribu const idx_fdistribu_tor2dsplit) {
                    DVector<Tor1, Tor2, Tor3> energy_flux_GC_contra_point
                            = compute_energy_flux_GC_contra_point(
                                    Bstars_op_proxy,
                                    advecfield_op_proxy,
                                    grad_gyroPhi_cov_proxy,
                                    idx_fdistribu_tor2dsplit,
                                    fdistribu_tor2dsplit(idx_fdistribu_tor2dsplit));
                    return ddcHelper::get<Tor1>(energy_flux_GC_contra_point);
                });
    }


    /**
     * Compute all fluxes.
     * @param[out] particle_flux_GC The Particle flux of guiding-centres.
     * @param[out] parallel_momentum_flux_GC The parallel momentum flux of guiding-centres.
     * @param[out] kinetic_energy_flux_GC The kinetic energy flux of guiding-centres.
     * @param[in] mpi_comm A global communicator.
     * @param[in] fdistribu_tor2dsplit The distribution function of all species, distributed in space.
     * @param[in] grad_gyroPhi_cov Covariant gradient of the gyroaverage of Phi.
     */
    void compute_all_fluxes_GC_gradtor1(
            DFieldFlux const particle_flux_GC,
            DFieldFlux const parallel_momentum_flux_GC,
            DFieldFlux const kinetic_energy_flux_GC,
            MPI_Comm mpi_comm,
            ConstFieldFdistribu const fdistribu_tor2dsplit,
            DVectorConstFieldGradGryoPhi const& grad_gyroPhi_cov)
    {
        // Compute locally the fluxes
        compute_all_local_fluxes_GC_gradtor1(
                particle_flux_GC,
                parallel_momentum_flux_GC,
                kinetic_energy_flux_GC,
                fdistribu_tor2dsplit,
                grad_gyroPhi_cov);

        Kokkos::DefaultExecutionSpace().fence("Fence local flux computation");

        MPI_Allreduce(
                MPI_IN_PLACE,
                particle_flux_GC.data_handle(),
                particle_flux_GC.size(),
                MPI_type_descriptor_t<double>,
                MPI_SUM,
                mpi_comm);
        MPI_Allreduce(
                MPI_IN_PLACE,
                parallel_momentum_flux_GC.data_handle(),
                parallel_momentum_flux_GC.size(),
                MPI_type_descriptor_t<double>,
                MPI_SUM,
                mpi_comm);
        MPI_Allreduce(
                MPI_IN_PLACE,
                kinetic_energy_flux_GC.data_handle(),
                kinetic_energy_flux_GC.size(),
                MPI_type_descriptor_t<double>,
                MPI_SUM,
                mpi_comm);
    }
};
