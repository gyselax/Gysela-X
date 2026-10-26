// SPDX-License-Identifier: MIT

#pragma once

#include <mpi.h>

#include <ddc/ddc.hpp>

#include "geometry_velocity.hpp"
#include "mpitools.hpp"
#include "quadrature.hpp"
#include "species_info.hpp"

/**
 * @brief A class that computes fluid moments of the distribution function.
 * 
 * These fluid moments are the density, mean velocity and temperature of 
 * the distribution function.
 */
template <class BstarOp, class IdxRangeFdistribu>
class FluidMoments
{
public:
    /// The index range on which Bstar is defined.
    using IdxRangeBstar = typename BstarOp::idxrange_Bstar;

    //VG//using IdxRangeBstar = ddc::remove_dims_of_t<IdxRangeFdistribu, GridMu>;
    /// The index range on which the moments are defined.
    using IdxRangeMoment = ddc::remove_dims_of_t<IdxRangeFdistribu, GridVpar, GridMu>;

private:
    using IdxRangeB = ddc::remove_dims_of_t<IdxRangeBstar, Species, GridVpar>;
    using IdxRangeV2D = decltype(ddc::remove_dims_of(
            std::declval<IdxRangeFdistribu>(),
            std::declval<IdxRangeMoment>()));
    using IdxRangeSpatial = ddc::remove_dims_of_t<IdxRangeMoment, Species>;

    using IdxFdistribu = typename IdxRangeFdistribu::discrete_element_type;
    using IdxBstar = typename IdxRangeBstar::discrete_element_type;
    using IdxB = typename IdxRangeB::discrete_element_type;
    using IdxMoment = typename IdxRangeMoment::discrete_element_type;

private:
    Quadrature<IdxRangeV2D, IdxRangeFdistribu> m_integrate_v2d;
    BstarOp const& m_Bstars_op;

public:
    /**
     * A tag type to indicate that the density should be calculated.
     */
    struct MomentDensity
    {
    };

    /**
     * A tag type to indicate that the velocity should be calculated.
     */
    struct MomentVelocity
    {
    };

    /**
     * A tag type to indicate that the temperature should be calculated.
     */
    struct MomentTemperature
    {
    };

    /**
     * A static instance of MomentDensity that can be used to indicated to the operator()
     * that the density should be calculated.
     */
    static constexpr MomentDensity s_density = MomentDensity();
    /**
     * A static instance of MomentVelocity that can be used to indicated to the operator()
     * that the velocity should be calculated.
     */
    static constexpr MomentVelocity s_velocity = MomentVelocity();
    /**
     * A static instance of MomentTemperature that can be used to indicated to the operator()
     * that the temperature should be calculated.
     */
    static constexpr MomentTemperature s_temperature = MomentTemperature();

    /**
     * The constructor for the operator.
     *
     * @param[in] integrate_v2d A quadrature method which integrates over the velocity space.
     * @param[in] Bstars_op Bstar defined on whole domain coordinates.
     */
    FluidMoments(Quadrature<IdxRangeV2D, IdxRangeFdistribu> integrate_v2d, BstarOp const& Bstars_op)
        : m_integrate_v2d(integrate_v2d)
        , m_Bstars_op(Bstars_op)
    {
    }

    ~FluidMoments() = default;

    /**
     * Calculate the density of the distribution function.
     *
     * @param[out] density The density for each species.
     * @param[in] fdistribu The distribution function of all species, distributed in space.
     * @param[in] moment_density A tag to ensure that the correct operator is called.
     */
    void operator()(
            DField<IdxRangeMoment> const density,
            DConstField<IdxRangeFdistribu> const fdistribu,
            MomentDensity)
    {
        // [TODO] Add check that fdistribu's range is included in density's
        BstarOp const Bstars_op_proxy = m_Bstars_op;
        IdxRangeMoment idxrange_moment(get_idx_range(fdistribu));

        ddc::parallel_fill(density, 0.0);
        m_integrate_v2d(
                Kokkos::DefaultExecutionSpace(),
                density[idxrange_moment],
                KOKKOS_LAMBDA(IdxFdistribu const idx_fdistribu) {
                    IdxBstar const idx_bstar(idx_fdistribu);
                    double const jacobian_velocity
                            = 2. * M_PI * Bstars_op_proxy.get_Bstar_parallel(idx_bstar);
                    return jacobian_velocity * fdistribu(idx_fdistribu);
                });
    }


    /**
     * Calculate the mean velocity of the distribution function.
     *
     * @param[out] mean_velocity The mean velocity for each species.
     * @param[in] fdistribu The distribution function of all species, distributed in space.
     * @param[in] density The density for each species.
     * @param[in] moment_velocity A tag to ensure that the correct operator is called.
     */
    void operator()(
            DField<IdxRangeMoment> const mean_velocity,
            DConstField<IdxRangeFdistribu> const fdistribu,
            DConstField<IdxRangeMoment> const density,
            MomentVelocity)
    {
        // [TODO] Add check that fdistribu's range is included in mean_velocity's

        // --> Computation of n*Upar = \int fM vpar Jv dvpar dmu
        BstarOp const Bstars_op_proxy = m_Bstars_op;
        IdxRangeMoment idxrange_moment(get_idx_range(fdistribu));

        ddc::parallel_fill(mean_velocity, 0.0);
        m_integrate_v2d(
                Kokkos::DefaultExecutionSpace(),
                mean_velocity[idxrange_moment],
                KOKKOS_LAMBDA(IdxFdistribu const idx_fdistribu) {
                    IdxVpar const ivpar(idx_fdistribu);
                    IdxBstar const idx_bstar(idx_fdistribu);
                    double const jacobian_velocity
                            = 2. * M_PI * Bstars_op_proxy.get_Bstar_parallel(idx_bstar);
                    return jacobian_velocity * ddc::coordinate(ivpar) * fdistribu(idx_fdistribu);
                });

        // --> Computation of Upar = n*Upar / n
        const std::source_location location = std::source_location::current();
        ddc::parallel_for_each(
                location.function_name(),
                Kokkos::DefaultExecutionSpace(),
                idxrange_moment,
                KOKKOS_LAMBDA(IdxMoment const idx_moment) {
                    mean_velocity(idx_moment) = mean_velocity(idx_moment) / density(idx_moment);
                });
    }


    /**
     * Calculate the mean temperature of the distribution function.
     *
     * @param[out] temperature The mean temperature for each species.
     * @param[in] fdistribu The distribution function of all species, distributed in space.
     * @param[in] density The density for each species.
     * @param[in] mean_velocity The mean velocity for each species.
     * @param[in] moment_temperature A tag to ensure that the correct operator is called.
     */
    void operator()(
            DField<IdxRangeMoment> const temperature,
            DConstField<IdxRangeFdistribu> const fdistribu,
            DConstField<IdxRangeMoment> const density,
            DConstField<IdxRangeMoment> const mean_velocity,
            MomentTemperature)
    {
        // [TODO] Add check that fdistribu's range is included in temperature's

        // Computation of the temperature that is deduced as
        //    T = (Tpar + 2*Tperp)/3
        //  with
        //    Tpar = Ppar/n and Tperp = Pperp/ n (n being the density)
        //  where
        //    . Ppar = \int fM * (vpar-Upar)^2 Jv dvpar dmu
        //    . Perp = \int fM mu B Jv dvpar dmu
        BstarOp const Bstars_op_proxy = m_Bstars_op;
        DConstField<IdxRangeB> B_norm_proxy = Bstars_op_proxy.get_B_norm();
        IdxRangeMoment idxrange_moment(get_idx_range(fdistribu));

        ddc::parallel_fill(temperature, 0.0);
        m_integrate_v2d(
                Kokkos::DefaultExecutionSpace(),
                temperature[idxrange_moment],
                KOKKOS_LAMBDA(IdxFdistribu const idx_fdistribu) {
                    IdxBstar const idx_Bstar(idx_fdistribu);
                    IdxMoment const idx_moment(idx_fdistribu);
                    IdxB const idx_B(idx_fdistribu);
                    IdxVpar const ivpar(idx_fdistribu);
                    IdxMu const imu(idx_fdistribu);
                    double const vpar_minus_Upar
                            = ddc::coordinate(ivpar) - mean_velocity(idx_moment);
                    double const mu = ddc::coordinate(imu);
                    double const jacobian_velocity
                            = 2. * M_PI * Bstars_op_proxy.get_Bstar_parallel(idx_Bstar);
                    double const B_norm = B_norm_proxy(idx_B);
                    return jacobian_velocity
                           * (vpar_minus_Upar * vpar_minus_Upar + 2. * mu * B_norm) / 3.
                           * fdistribu(idx_fdistribu);
                });

        const std::source_location location = std::source_location::current();
        ddc::parallel_for_each(
                location.function_name(),
                Kokkos::DefaultExecutionSpace(),
                idxrange_moment,
                KOKKOS_LAMBDA(IdxMoment const imom) {
                    temperature(imom) = temperature(imom) / density(imom);
                });
    }


    /**
     * Compute all the moments of the distribution function.
     * @param[in] mpi_comm A global communicator.
     * @param[out] density The density for each species.
     * @param[out] mean_velocity The mean velocity for each species.
     * @param[out] temperature The mean temperature for each species.
     * @param[in] fdistribu The distribution function of all species, distributed in space.
     */
    void compute_all_moments(
            MPI_Comm mpi_comm,
            DField<IdxRangeMoment> const density,
            DField<IdxRangeMoment> const mean_velocity,
            DField<IdxRangeMoment> const temperature,
            DConstField<IdxRangeFdistribu> const fdistribu)
    {
        (*this)(density, fdistribu, s_density);
        (*this)(mean_velocity, fdistribu, get_const_field(density), s_velocity);
        (*this)(temperature,
                fdistribu,
                get_const_field(density),
                get_const_field(mean_velocity),
                s_temperature);

        Kokkos::DefaultExecutionSpace().fence("Fence local fluid moments computation");

        MPI_Allreduce(
                MPI_IN_PLACE,
                density.data_handle(),
                density.size(),
                MPI_type_descriptor_t<double>,
                MPI_SUM,
                mpi_comm);
        MPI_Allreduce(
                MPI_IN_PLACE,
                mean_velocity.data_handle(),
                mean_velocity.size(),
                MPI_type_descriptor_t<double>,
                MPI_SUM,
                mpi_comm);
        MPI_Allreduce(
                MPI_IN_PLACE,
                temperature.data_handle(),
                temperature.size(),
                MPI_type_descriptor_t<double>,
                MPI_SUM,
                mpi_comm);
    }
};
