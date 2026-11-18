// SPDX-License-Identifier: MIT

#pragma once

#include <mpi.h>

#include <ddc/ddc.hpp>

#include "geometry_velocity.hpp"
#include "mpitools.hpp"
#include "quadrature.hpp"
#include "species_info.hpp"

/**
 * @brief A class that computes fluid moments of the distribution function f .
 * 
 * The saved fluid moments are : 
 *  - the density: n(X) = \int f(X,V) dV with dV = 2 pi Bstar dvpar dmu
 *  - the parallel momentum: p_par(X) = \int f(X,V) vpar dV
 *  - the parallel pressure: Press_par(X) = \int f(X,V) (vpar-Upar(X))^2 dV 
 *  with the mean velocity Upar(X) = p_par(X)/n(X)   
 *  - the perpendicular pressure: Press_perp(X)= \int f(X,V) mu B(X) dV
 * The temperature can be reconstructed as T(X) = Press(X) / n(X)
 *  with Press(X) = (Press_par(X) + 2*Press_perp(X))/3
 */
template <class BstarOp, class IdxRangeFdistribu>
class FluidMoments
{
public:
    /// The index range on which Bstar is defined.
    using IdxRangeBstar = typename BstarOp::idxrange_Bstar;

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
    struct MomDensity
    {
    };

    /**
     * A tag type to indicate that the parallel momentum should be calculated.
     */
    struct MomParallelMomentum
    {
    };

    /**
     * A tag type to indicate that the mean velocity should be calculated.
     */
    struct MomVelocity
    {
    };

    /**
     * A tag type to indicate that the parallel and perpendicular pressure should be calculated.
     */
    struct MomPressures
    {
    };

    /**
     * A tag type to indicate that the temperature should be calculated.
     */
    struct MomTemperature
    {
    };

    /**
     * A static instance of MomDensity that can be used to indicated to the operator()
     * that the density should be calculated.
     */
    static constexpr MomDensity s_density = MomDensity();
    /**
     * A static instance of MomParallelMomentum that can be used to indicated to the operator()
     * that the velocity should be calculated.
     */
    static constexpr MomParallelMomentum s_parallel_momentum = MomParallelMomentum();
    /**
     * A static instance of MomVelocity that can be used to indicated to the operator()
     * that the mean velocity should be calculated.
     */
    static constexpr MomVelocity s_velocity = MomVelocity();
    /**
     * A static instance of Mompressures that can be used to indicated to the operator()
     * that the parallel and perpendicular pressure should be calculated.
     */
    static constexpr MomPressures s_pressures = MomPressures();
    /**
     * A static instance of MomTemperature that can be used to indicated to the operator()
     * that the temperature should be calculated.
     */
    static constexpr MomTemperature s_temperature = MomTemperature();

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
     * @param[in] MomDensity A tag to ensure that the correct operator is called.
     */
    void operator()(
            DField<IdxRangeMoment> const density,
            DConstField<IdxRangeFdistribu> const fdistribu,
            MomDensity)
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
     * Calculate the parallel momentum of the distribution function.
     *
     * @param[out] parallel_momentum The parallel momentum for each species.
     * @param[in] fdistribu The distribution function of all species, distributed in space.
     * @param[in] density The density for each species.
     * @param[in] MomParallelMomentum A tag to ensure that the correct operator is called.
     */
    void operator()(
            DField<IdxRangeMoment> const parallel_momentum,
            DConstField<IdxRangeFdistribu> const fdistribu,
            DConstField<IdxRangeMoment> const density,
            MomParallelMomentum)
    {
        // --> Computation of the parallel momentum p_par = \int f vpar Jv dvpar dmu
        BstarOp const Bstars_op_proxy = m_Bstars_op;
        IdxRangeMoment idxrange_moment(get_idx_range(fdistribu));

        ddc::parallel_fill(parallel_momentum, 0.0);
        m_integrate_v2d(
                Kokkos::DefaultExecutionSpace(),
                parallel_momentum[idxrange_moment],
                KOKKOS_LAMBDA(IdxFdistribu const idx_fdistribu) {
                    IdxVpar const ivpar(idx_fdistribu);
                    IdxBstar const idx_bstar(idx_fdistribu);
                    double const jacobian_velocity
                            = 2. * M_PI * Bstars_op_proxy.get_Bstar_parallel(idx_bstar);
                    return jacobian_velocity * ddc::coordinate(ivpar) * fdistribu(idx_fdistribu);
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
            MomVelocity)
    {
        BstarOp const Bstars_op_proxy = m_Bstars_op;
        IdxRangeMoment idxrange_moment(get_idx_range(fdistribu));

        // --> Computation of the parallel momentum p_par = \int f vpar Jv dvpar dmu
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

        // --> Computation of the mean velocity Upar = p_par(X) / n(X)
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
     * Calculate the parallel and perpendicular pressure.
     *
     * @param[out] parallel_pressure The parallel pressure for each species.
     * @param[out] perpendicular_pressure The perpendicular pressure for each species.
     * @param[in] fdistribu The distribution function of all species, distributed in space.
     * @param[in] density The density for each species.
     * @param[in] parallel_momentum The parallel momentum for each species.
     * @param[in] MomPressure A tag to ensure that the correct operator is called.
     */
    void operator()(
            DField<IdxRangeMoment> const parallel_pressure,
            DField<IdxRangeMoment> const perpendicular_pressure,
            DConstField<IdxRangeFdistribu> const fdistribu,
            DConstField<IdxRangeMoment> const density,
            DConstField<IdxRangeMoment> const parallel_momentum,
            MomPressures)
    {
        // Computation of the parallel (Press_par) and perpendicular (Press_perp) pressure with:
        //    . Press_par = \int f(X,V) * (vpar-Upar(X))^2 dV with DV = Jv dvpar dmu
        //        and the mean velocity U_par(X) = p_par(X) / n(X)
        //    . Press_perp = \int f(X,V) mu B(X) dV
        BstarOp const Bstars_op_proxy = m_Bstars_op;
        DConstField<IdxRangeB> B_norm_proxy = Bstars_op_proxy.get_B_norm();
        IdxRangeMoment idxrange_moment(get_idx_range(fdistribu));

        ddc::parallel_fill(parallel_pressure, 0.0);
        m_integrate_v2d(
                Kokkos::DefaultExecutionSpace(),
                parallel_pressure[idxrange_moment],
                KOKKOS_LAMBDA(IdxFdistribu const idx_fdistribu) {
                    IdxBstar const idx_Bstar(idx_fdistribu);
                    IdxMoment const idx_moment(idx_fdistribu);
                    IdxVpar const ivpar(idx_fdistribu);
                    double const mean_velocity
                            = parallel_momentum(idx_moment) / density(idx_moment);
                    double const vpar_minus_Upar = ddc::coordinate(ivpar) - mean_velocity;
                    double const jacobian_velocity
                            = 2. * M_PI * Bstars_op_proxy.get_Bstar_parallel(idx_Bstar);
                    //--> /int f(X,V) * (vpar-upar)^2 dV
                    return jacobian_velocity * (vpar_minus_Upar * vpar_minus_Upar)
                           * fdistribu(idx_fdistribu);
                });

        ddc::parallel_fill(perpendicular_pressure, 0.0);
        m_integrate_v2d(
                Kokkos::DefaultExecutionSpace(),
                perpendicular_pressure[idxrange_moment],
                KOKKOS_LAMBDA(IdxFdistribu const idx_fdistribu) {
                    IdxBstar const idx_Bstar(idx_fdistribu);
                    IdxMoment const idx_moment(idx_fdistribu);
                    IdxB const idx_B(idx_fdistribu);
                    IdxMu const imu(idx_fdistribu);
                    double const mu = ddc::coordinate(imu);
                    double const jacobian_velocity
                            = 2. * M_PI * Bstars_op_proxy.get_Bstar_parallel(idx_Bstar);
                    double const B_norm = B_norm_proxy(idx_B);
                    //--> /int f (mu*B) d^3v
                    return jacobian_velocity * mu * B_norm * fdistribu(idx_fdistribu);
                });
    }


    /**
     * Calculate the mean temperature of the distribution function, by 
     *  using the already computed density and mean_velocity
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
            MomTemperature)
    {
        // Computation of the temperature T(X) = Press(X) / n(X) with
        //    . Press(X) = \int f(X,V) * ( (vpar-Upar(X))^2 + 2 mu B(X) ) / 3 dV
        //        where the mean velocity U_par(X) = p_par(X) / n(X)
        //    . n(X) = \int f(X,V) dV the density
        BstarOp const Bstars_op_proxy = m_Bstars_op;
        DConstField<IdxRangeB> B_norm_proxy = Bstars_op_proxy.get_B_norm();
        IdxRangeMoment idxrange_moment(get_idx_range(fdistribu));

        // Computation of the pressure Press(X)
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

        // Computation of T(x) = Press(X) / n(x)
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
     * Calculate the mean temperature of the distribution function 
     *  by using the already computed density, parallel and perpendicular pressures.
     *
     * @param[out] temperature The mean temperature for each species.
     * @param[in] fdistribu The distribution function of all species, distributed in space.
     * @param[in] density The density for each species.
     * @param[in] parallel_pressure The parallel pressure for each species.
     * @param[in] perpendicular_pressure The perpendicular pressure for each species.
     * @param[in] MomTemperature A tag to ensure that the correct operator is called.
     */
    void operator()(
            DField<IdxRangeMoment> const temperature,
            DConstField<IdxRangeFdistribu> const fdistribu,
            DConstField<IdxRangeMoment> const density,
            DConstField<IdxRangeMoment> const parallel_pressure,
            DConstField<IdxRangeMoment> const perpendicular_pressure,
            MomTemperature)
    {
        // Computation of the temperature T(X) = Press(X) / n(X)
        //  with Press(X) = (Press_par(X) + 2*Press_perp(X))/3 where
        //    . Press_par(X) = \int f(X,V) (vpar-Upar(X))^2 dV with Upar(X) = p_par(X)/n(X)
        //    . Press_perp(X)= \int f(X,V) mu B(X) dV
        //  and n(X) the density
        BstarOp const Bstars_op_proxy = m_Bstars_op;
        DConstField<IdxRangeB> B_norm_proxy = Bstars_op_proxy.get_B_norm();
        IdxRangeMoment idxrange_moment(get_idx_range(fdistribu));

        const std::source_location location = std::source_location::current();
        ddc::parallel_for_each(
                location.function_name(),
                Kokkos::DefaultExecutionSpace(),
                idxrange_moment,
                KOKKOS_LAMBDA(IdxMoment const imom) {
                    temperature(imom)
                            = (parallel_pressure(imom) + 2. * perpendicular_pressure(imom))
                              / (3. * density(imom));
                });
    }


    /**
     * Compute the first fluid moments: density, mean velocity and temperature
     *  of the distribution function that could be required to update the equilibrium
     *  distribution function
     * @param[in] mpi_comm A global communicator.
     * @param[out] density The density for each species.
     * @param[out] mean_velocity The mean_velocity for each species.
     * @param[out] temperature The mean temperature for each species.
     * @param[in] fdistribu The distribution function of all species, distributed in space.
     */
    void compute_density_meanvelocity_temperature(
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

        Kokkos::DefaultExecutionSpace().fence("Fence local n, Upar, T computation");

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


    /**
     * Compute the first moments of the distribution function saved as diagnostics: 
     *   density, parallel momentum, parallel and perpendicular pressures
     * @param[in] mpi_comm A global communicator.
     * @param[out] density The density for each species.
     * @param[out] parallel_momentum The parallel momentum for each species.
     * @param[out] parallel_pressure The parallel pressure for each species.
     * @param[out] perpendicular_pressure The perpendicular pressure for each species.
     * @param[in] fdistribu The distribution function of all species, distributed in space.
     */
    void compute_density_parallelmomentum_pressures(
            MPI_Comm mpi_comm,
            DField<IdxRangeMoment> const density,
            DField<IdxRangeMoment> const parallel_momentum,
            DField<IdxRangeMoment> const parallel_pressure,
            DField<IdxRangeMoment> const perpendicular_pressure,
            DConstField<IdxRangeFdistribu> const fdistribu)
    {
        (*this)(density, fdistribu, s_density);
        (*this)(parallel_momentum, fdistribu, get_const_field(density), s_parallel_momentum);
        (*this)(parallel_pressure,
                perpendicular_pressure,
                fdistribu,
                get_const_field(density),
                get_const_field(parallel_momentum),
                s_pressures);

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
                parallel_momentum.data_handle(),
                parallel_momentum.size(),
                MPI_type_descriptor_t<double>,
                MPI_SUM,
                mpi_comm);
        MPI_Allreduce(
                MPI_IN_PLACE,
                parallel_pressure.data_handle(),
                parallel_pressure.size(),
                MPI_type_descriptor_t<double>,
                MPI_SUM,
                mpi_comm);
        MPI_Allreduce(
                MPI_IN_PLACE,
                perpendicular_pressure.data_handle(),
                perpendicular_pressure.size(),
                MPI_type_descriptor_t<double>,
                MPI_SUM,
                mpi_comm);
    }
};
