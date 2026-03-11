// SPDX-License-Identifier: MIT

#pragma once

#include <mpi.h>

#include <ddc/ddc.hpp>

#include "geometry_tokamaxi.hpp"
#include "spline_definitions_tokamaxi.hpp"
#include "mpitools.hpp"
#include "quadrature.hpp"
#include "advection_field_rhotheta.hpp"

/**
 * @brief A class that computes fluid moments of the distribution function.
 * 
 * These fluid moments are the density, mean velocity and temperature of 
 * the distribution function.
 */
template <class Bstar>
class FluidMoments
{
private:
    using IdxRangeFdistribu = IdxRangeSpTor2DV2D;
    using IdxRangeBstar = IdxRangeSpTor2DVpar;
    using IdxRangeB = ddc::remove_dims_of_t<IdxRangeBstar, Species, GridVpar>;
    using IdxRangeMoment = IdxRangeSpTor2D;
    using IdxFdistribu = typename IdxRangeFdistribu::discrete_element_type;
    using IdxBstar = typename IdxRangeBstar::discrete_element_type;
    using IdxB = typename IdxRangeB::discrete_element_type;
    using IdxMoment = typename IdxRangeMoment::discrete_element_type;
    using Mapping2D = Curvilinear2DToRZ;
    using DVectorConstFieldTor2D_cov
            = VectorConstField<double, IdxRangeTor2D, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>>;

    Quadrature<IdxRangeV2D, IdxRangeFdistribu> m_integrate_v2d;
    Bstar m_Bstars_op;
    AdvectionFieldRhoTheta<Mapping2D, IdxRangeB, IdxRangeFdistribu> m_advectionfield_tor2d;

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
     * A tag type to indicate that the particle radial flux should be calculated.
     */
    struct MomentFlux_rho
    {
    };

    /**
     * A tag type to indicate that the particle poloidal flux should be calculated.
     */
    struct MomentFlux_theta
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
     * A static instance of MomentFlux_rho that can be used to indicated to the operator()
     * that the particle radial flux should be calculated.
     */
    static constexpr MomentFlux_rho s_flux_rho = MomentFlux_rho();
    /**
     * A static instance of MomentFlux_theta that can be used to indicated to the operator()
     * that the particle poloidal flux should be calculated.
     */
    static constexpr MomentFlux_theta s_flux_theta = MomentFlux_theta();

    /**
     * The constructor for the operator.
     *
     * @param[in] integrate_v2d A quadrature method which integrates over the velocity space.
     * @param[in] Bstars_op Bstar defined on whole domain coordinates.
     * @param[in] advectionfield_tor2d Advection field operator in (tor1,tor2) direction.
     */
    FluidMoments(Quadrature<IdxRangeV2D, IdxRangeFdistribu> integrate_v2d,
                 Bstar Bstars_op,
                 AdvectionFieldRhoTheta<Mapping2D,IdxRangeB, IdxRangeFdistribu> advectionfield_tor2d)
        : m_integrate_v2d(integrate_v2d)
        , m_Bstars_op(Bstars_op)
        , m_advectionfield_tor2d(advectionfield_tor2d)
    {
    }

    ~FluidMoments() = default;

    /**
     * Calculate the density of the distribution function.
     *
     * @param[out] density The density for each species.
     * @param[in] fdistribu_spv2Dtor2D_tor2Dsplit The distribution function of all species, distributed in space.
     * @param[in] moment_density A tag to ensure that the correct operator is called.
     */
    void operator()(
            DFieldSpTor2D const density,
            DConstFieldSpTor2DV2D const fdistribu_spv2Dtor2D_tor2Dsplit,
            MomentDensity)
    {
        // [TODO] Add check that fdistribu's range is included in density's

        Bstar Bstars_op_proxy = m_Bstars_op;
        IdxRangeMoment idxrange_moment_tor2Dsplit(get_idx_range(fdistribu_spv2Dtor2D_tor2Dsplit));

        ddc::parallel_fill(density, 0.0);
        m_integrate_v2d(
                Kokkos::DefaultExecutionSpace(),
                density[idxrange_moment_tor2Dsplit],
                KOKKOS_LAMBDA(IdxFdistribu const idx_fdistribu) {
                    IdxBstar const idx_bstar(idx_fdistribu);
                    double const jacobian_velocity = 2. * M_PI * Bstars_op_proxy(idx_bstar);
                    return jacobian_velocity * fdistribu_spv2Dtor2D_tor2Dsplit(idx_fdistribu);
                });
    }


    /**
     * Calculate the mean velocity of the distribution function.
     *
     * @param[out] mean_velocity The mean velocity for each species.
     * @param[in] fdistribu_spv2Dtor2D_tor2Dsplit The distribution function of all species, distributed in space.
     * @param[in] density The density for each species.
     * @param[in] moment_velocity A tag to ensure that the correct operator is called.
     */
    void operator()(
            DFieldSpTor2D const mean_velocity,
            DConstFieldSpTor2DV2D const fdistribu_spv2Dtor2D_tor2Dsplit,
            DConstFieldSpTor2D const density,
            MomentVelocity)
    {
        // [TODO] Add check that fdistribu's range is included in mean_velocity's

        // --> Computation of n*Upar = \int fM vpar Jv dvpar dmu
        Bstar Bstars_op_proxy = m_Bstars_op;
        IdxRangeMoment idxrange_moment_tor2Dsplit(get_idx_range(fdistribu_spv2Dtor2D_tor2Dsplit));

        ddc::parallel_fill(mean_velocity, 0.0);
        m_integrate_v2d(
                Kokkos::DefaultExecutionSpace(),
                mean_velocity[idxrange_moment_tor2Dsplit],
                KOKKOS_LAMBDA(IdxFdistribu const idx_fdistribu) {
                    IdxVpar const ivpar(idx_fdistribu);
                    IdxBstar const idx_bstar(idx_fdistribu);
                    double const jacobian_velocity = 2. * M_PI * Bstars_op_proxy(idx_bstar);
                    return jacobian_velocity * ddc::coordinate(ivpar)
                           * fdistribu_spv2Dtor2D_tor2Dsplit(idx_fdistribu);
                });

        // --> Computation of Upar = n*Upar / n
        ddc::parallel_for_each(
                Kokkos::DefaultExecutionSpace(),
                idxrange_moment_tor2Dsplit,
                KOKKOS_LAMBDA(IdxMoment const idx_moment) {
                    mean_velocity(idx_moment) = mean_velocity(idx_moment) / density(idx_moment);
                });
    }


    /**
     * Calculate the mean temperature of the distribution function.
     *
     * @param[out] temperature The mean temperature for each species.
     * @param[in] fdistribu_spv2Dtor2D_tor2Dsplit The distribution function of all species, distributed in space.
     * @param[in] density The density for each species.
     * @param[in] mean_velocity The mean velocity for each species.
     * @param[in] moment_temperature A tag to ensure that the correct operator is called.
     */
    void operator()(
            DFieldSpTor2D const temperature,
            DConstFieldSpTor2DV2D const fdistribu_spv2Dtor2D_tor2Dsplit,
            DConstFieldSpTor2D const density,
            DConstFieldSpTor2D const mean_velocity,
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
        Bstar Bstars_op_proxy = m_Bstars_op;
        IdxRangeMoment idxrange_moment_tor2Dsplit(get_idx_range(fdistribu_spv2Dtor2D_tor2Dsplit));

        ddc::parallel_fill(temperature, 0.0);
        m_integrate_v2d(
                Kokkos::DefaultExecutionSpace(),
                temperature[idxrange_moment_tor2Dsplit],
                KOKKOS_LAMBDA(IdxFdistribu const idx_fdistribu) {
                    IdxBstar const idx_Bstar(idx_fdistribu);
                    IdxMoment const idx_moment(idx_fdistribu);
                    IdxB const idx_B(idx_fdistribu);
                    IdxVpar const ivpar(idx_fdistribu);
                    IdxMu const imu(idx_fdistribu);
                    double const vpar_minus_Upar
                            = ddc::coordinate(ivpar) - mean_velocity(idx_moment);
                    double const mu = ddc::coordinate(imu);
                    double const jacobian_velocity = 2. * M_PI * Bstars_op_proxy(idx_Bstar);
                    double const magnetic_field = Bstars_op_proxy.get_magnetic_field(idx_B);
                    return jacobian_velocity
                           * (vpar_minus_Upar * vpar_minus_Upar + 2. * mu * magnetic_field) / 3.
                           * fdistribu_spv2Dtor2D_tor2Dsplit(idx_fdistribu);
                });

        ddc::parallel_for_each(
                Kokkos::DefaultExecutionSpace(),
                idxrange_moment_tor2Dsplit,
                KOKKOS_LAMBDA(IdxSpTor2D const isptor2d) {
                    temperature(isptor2d) = temperature(isptor2d) / density(isptor2d);
                });
    }


    /**
     * Calculate the radial flux of the distribution function.
     *
     * @param[out] flux_rho The radial flux for each species.
     * @param[in] fdistribu_spv2Dtor2D_tor2Dsplit The distribution function of all species, distributed in space.
     * @param[in] gradPhi_cov The covariant component of the derivative of the electrostatic potential.
     * @param[in] moment_flux_rho A tag to ensure that the correct operator is called.
     */
    void operator()(
            DFieldSpTor2D const flux_rho,
            DConstFieldSpV2DTor2D const fdistribu_spv2Dtor2D_tor2Dsplit,
            DVectorConstFieldTor2D_cov const gradPhi_cov,
            MomentFlux_rho)
    {
        // Computation of the radial flux given by
        //    Gamma_r = \int fM * Adv(rho,theta)_gradr Jv dvpar dmu
        Bstar Bstars_op_proxy = m_Bstars_op;
        IdxRangeMoment idxrange_moment_tor2Dsplit(get_idx_range(fdistribu_spv2Dtor2D_tor2Dsplit));

        ddc::parallel_fill(flux_rho, 0.0);

        IdxRangeFdistribu idxrange_spv2Dtor2D_tor2Dsplit(get_idx_range(fdistribu_spv2Dtor2D_tor2Dsplit));
        DVectorFieldMemSpV2DTor2D<Rho, Theta> advecfield_tor2d_alloc(idxrange_spv2Dtor2D_tor2Dsplit);
        DVectorFieldSpV2DTor2D<Rho, Theta> advecfield_tor2d(get_field(advecfield_tor2d_alloc));
        m_advectionfield_tor2d(advecfield_tor2d, gradPhi_cov);

        m_integrate_v2d(
                Kokkos::DefaultExecutionSpace(),
                flux_rho[idxrange_moment_tor2Dsplit],
                KOKKOS_LAMBDA(IdxFdistribu const idx_fdistribu) {
                    IdxBstar const idx_bstar(idx_fdistribu);
                    double const jacobian_velocity = 2. * M_PI * Bstars_op_proxy(idx_bstar);
                    return jacobian_velocity * ddcHelper::get<Rho>(advecfield_tor2d(idx_fdistribu)) * fdistribu_spv2Dtor2D_tor2Dsplit(idx_fdistribu);
                });
    }


    /**
     * Calculate the poloidal flux of the distribution function.
     *
     * @param[out] flux_theta The poloidal flux for each species.
     * @param[in] fdistribu_spv2Dtor2D_v2Dsplit The distribution function of all species.
     * @param[in] gradPhi_cov The covariant component of the derivative of the electrostatic potential.
     * @param[in] moment_flux_theta A tag to ensure that the correct operator is called.
     */
    void operator()(
            DFieldSpTor2D const flux_theta,
            DConstFieldSpV2DTor2D const fdistribu_spv2Dtor2D_tor2Dsplit,
            DVectorConstFieldTor2D_cov const gradPhi_cov,
            MomentFlux_theta)
    {
        // Computation of the poloidal flux given by
        //    Gamma_theta = \int fM * Adv(rho,theta)_gradtheta Jv dvpar dmu
        Bstar Bstars_op_proxy = m_Bstars_op;

        IdxRangeFdistribu idxrange_spv2Dtor2D_tor2Dsplit(get_idx_range(fdistribu_spv2Dtor2D_tor2Dsplit));
        DVectorFieldMemSpV2DTor2D<Rho, Theta> advecfield_tor2d_alloc(idxrange_spv2Dtor2D_tor2Dsplit);
        DVectorFieldSpV2DTor2D<Rho, Theta> advecfield_tor2d(get_field(advecfield_tor2d_alloc));
        m_advectionfield_tor2d(advecfield_tor2d, gradPhi_cov);

        m_integrate_v2d(
                Kokkos::DefaultExecutionSpace(),
                flux_theta,
                KOKKOS_LAMBDA(IdxFdistribu const idx_fdistribu) {
                    IdxBstar const idx_bstar(idx_fdistribu);
                    double const jacobian_velocity = 2. * M_PI * Bstars_op_proxy(idx_bstar);
                    return jacobian_velocity * ddcHelper::get<Theta>(advecfield_tor2d(idx_fdistribu)) * fdistribu_spv2Dtor2D_tor2Dsplit(idx_fdistribu);
                });
    }


    /**
     * Compute all the moments of the distribution function.
     * @param[in] mpi_comm A global communicator.
     * @param[out] density The density for each species.
     * @param[out] mean_velocity The mean velocity for each species.
     * @param[out] temperature The mean temperature for each species.
     * @param[in] fdistribu_spv2Dtor2D_tor2Dsplit The distribution function of all species, distributed in space.
     */
    void compute_all_moments(
            MPI_Comm mpi_comm,
            DFieldSpTor2D const density,
            DFieldSpTor2D const mean_velocity,
            DFieldSpTor2D const temperature,
            DFieldSpTor2D const flux_rho,
            DFieldSpTor2D const flux_theta,
            DConstFieldSpTor2DV2D const fdistribu_spv2Dtor2D_tor2Dsplit,
            DVectorConstFieldTor2D_cov const gradPhi_cov)
    {
        (*this)(density, fdistribu_spv2Dtor2D_tor2Dsplit, s_density);
        (*this)(mean_velocity,
                fdistribu_spv2Dtor2D_tor2Dsplit,
                get_const_field(density),
                s_velocity);
        (*this)(temperature,
                fdistribu_spv2Dtor2D_tor2Dsplit,
                get_const_field(density),
                get_const_field(mean_velocity),
                s_temperature);
        (*this)(flux_rho,
                fdistribu_spv2Dtor2D_tor2Dsplit,
                gradPhi_cov,
                s_flux_rho);
        (*this)(flux_theta,
                fdistribu_spv2Dtor2D_tor2Dsplit,
                gradPhi_cov,
                s_flux_theta);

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
        MPI_Allreduce(
                flux_rho_local.data_handle(),
                flux_rho.data_handle(),
                flux_rho.size(),
                MPI_type_descriptor_t<double>,
                MPI_SUM,
                mpi_comm);
        MPI_Allreduce(
                flux_theta_local.data_handle(),
                flux_theta.data_handle(),
                flux_theta.size(),
                MPI_type_descriptor_t<double>,
                MPI_SUM,
                mpi_comm);
    }
};

