// SPDX-License-Identifier: MIT
#include <cmath>
#include <iostream>

#include <ddc/ddc.hpp>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "ddc_alias_inline_functions.hpp"
#include "fluid_moments.hpp"
#include "geometry.hpp"
#include "maxwellianequilibrium.hpp"
#include "mesh_builder.hpp"
#include "quadrature.hpp"
#include "trapezoid_quadrature.hpp"

namespace {

using ExampleSplineInterpPointsR
        = ddc::GrevilleInterpolationPoints<BSplinesR, SplineRBoundary, SplineRBoundary>;
using ExampleSplineInterpPointsTheta
        = ddc::GrevilleInterpolationPoints<BSplinesTheta, SplineThetaBoundary, SplineThetaBoundary>;

static IdxRangeSpV2DTor2D GetIdxRangeTokamAxi()
{
    int nb_kinspecies(2);
    IdxRangeSp idxrange_kinsp = IdxRangeSp(IdxSp(0), IdxStepSp(nb_kinspecies));

    CoordR const r_min(0.);
    CoordR const r_max(150.);
    IdxStepR const r_size(4);
    CoordTheta const theta_min(0.);
    CoordTheta const theta_max(2 * M_PI);
    IdxStepTheta const theta_size(4);
    CoordVpar const vpar_min(-7.);
    CoordVpar const vpar_max(7.);
    IdxStepVpar const vpar_size(128);
    CoordMu const mu_min(0.);
    CoordMu const mu_max(12.);
    IdxStepMu const mu_size(256);

    // Creating mesh & supports
    ddc::init_discrete_space<BSplinesR>(build_uniform_break_points(r_min, r_max, r_size));
    ddc::init_discrete_space<BSplinesTheta>(
            build_uniform_break_points(theta_min, theta_max, theta_size));
    ddc::init_discrete_space<BSplinesVpar>(
            build_uniform_break_points(vpar_min, vpar_max, vpar_size));
    ddc::init_discrete_space<BSplinesMu>(build_uniform_break_points(mu_min, mu_max, mu_size));

    ddc::init_discrete_space<GridR>(ExampleSplineInterpPointsR::get_sampling<GridR>());
    ddc::init_discrete_space<GridTheta>(ExampleSplineInterpPointsTheta::get_sampling<GridTheta>());
    std::vector<CoordVpar> vpar_grid_points(
            build_uniform_break_points(vpar_min, vpar_max, vpar_size));
    ddc::init_discrete_space<GridVpar>(
            SplineInterpPointsVpar::get_sampling<GridVpar>(vpar_grid_points));
    std::vector<CoordMu> mu_grid_points(build_uniform_break_points(mu_min, mu_max, mu_size));
    ddc::init_discrete_space<GridMu>(SplineInterpPointsMu::get_sampling<GridMu>(mu_grid_points));

    IdxRangeR gridr(ExampleSplineInterpPointsR::get_domain<GridR>());
    IdxRangeTheta gridtheta(ExampleSplineInterpPointsTheta::get_domain<GridTheta>());
    IdxRangeVpar gridvpar(SplineInterpPointsVpar::get_domain<GridVpar>());
    IdxRangeMu gridmu(SplineInterpPointsMu::get_domain<GridMu>());
    IdxRangeSpV2DTor2D const
            idxrange_spv2dtor2d(idxrange_kinsp, gridvpar, gridmu, gridr, gridtheta);

    return idxrange_spv2dtor2d;
}


static void InitFluidMoments(
        DFieldSpTor2D_host density_host,
        DFieldSpTor2D_host mean_velocity_host,
        DFieldSpTor2D_host temperature_host)
{
    IdxRangeSp idxrange_kinsp(get_idx_range(density_host));
    IdxSp idx_sp1 = idxrange_kinsp.front();
    ddc::parallel_fill(Kokkos::DefaultHostExecutionSpace(), density_host[idx_sp1], 1.);
    ddc::parallel_fill(Kokkos::DefaultHostExecutionSpace(), mean_velocity_host[idx_sp1], 0.);
    ddc::parallel_fill(Kokkos::DefaultHostExecutionSpace(), temperature_host[idx_sp1], 1.);
    IdxSp idx_sp2 = idxrange_kinsp.back();
    ddc::parallel_fill(Kokkos::DefaultHostExecutionSpace(), density_host[idx_sp2], 1.2);
    ddc::parallel_fill(Kokkos::DefaultHostExecutionSpace(), mean_velocity_host[idx_sp2], 0.5);
    ddc::parallel_fill(Kokkos::DefaultHostExecutionSpace(), temperature_host[idx_sp2], 1.2);
}


static void ComputeFluidMoments(
        DFieldSpTor2D density_res,
        DFieldSpTor2D mean_velocity_res,
        DFieldSpTor2D temperature_res,
        DFieldTor2D const magnetic_field,
        DFieldSpV2DTor2D const allfdistribu)
{
    IdxRangeSpV2DTor2D idxrange_spv2dtor2d(get_idx_range(allfdistribu));
    IdxRangeSpTor2D idxrange_sptor2d(get_idx_range(allfdistribu));
    IdxRangeV2D idxrange_v2d(get_idx_range(allfdistribu));

    // Initialization of the quadrature coefficients for integration in vpar, mu
    DFieldMemV2D quadrature_coeffs_v2d_alloc(
            trapezoid_quadrature_coefficients<Kokkos::DefaultExecutionSpace>(idxrange_v2d));
    Quadrature<IdxRangeV2D, IdxRangeSpV2DTor2D> const integrate_v2d(
            get_const_field(quadrature_coeffs_v2d_alloc));

    FluidMoments moments(integrate_v2d);
    moments(density_res, magnetic_field, allfdistribu, FluidMoments::s_density);
    //VG//integrate_v2d(
    //VG//        Kokkos::DefaultExecutionSpace(),
    //VG//        density_res,
    //VG//        KOKKOS_LAMBDA(IdxSpV2DTor2D const ispv2dtor2d) {
    //VG//            IdxTor2D const itor2d(ispv2dtor2d);
    //VG//            double const jacobian_velocity = 2. * M_PI * magnetic_field(itor2d);
    //VG//            return jacobian_velocity * allfdistribu(ispv2dtor2d);
    //VG//        });

    // Computation of the mean velocity Upar
    // --> Computation of n*Upar =  \int fM vpar Jv dvpar dmu
    integrate_v2d(
            Kokkos::DefaultExecutionSpace(),
            mean_velocity_res,
            KOKKOS_LAMBDA(IdxSpV2DTor2D const ispv2dtor2d) {
                IdxVpar const ivpar(ispv2dtor2d);
                IdxTor2D const itor2d(ispv2dtor2d);
                double const jacobian_velocity = 2. * M_PI * magnetic_field(itor2d);
                return jacobian_velocity * ddc::coordinate(ivpar) * allfdistribu(ispv2dtor2d);
            });
    // --> Computation of Upar = n*Upar / n
    ddc::parallel_for_each(
            Kokkos::DefaultExecutionSpace(),
            idxrange_sptor2d,
            KOKKOS_LAMBDA(IdxSpTor2D const isptor2d) {
                mean_velocity_res(isptor2d) = mean_velocity_res(isptor2d) / density_res(isptor2d);
            });

    // Computation of the temperature that is deduced as
    //    T = (Tpar + 2*Tperp)/3
    //  with
    //    Tpar = Ppar/n and Tperp = Pperp/ n (n being the density)
    //  where
    //    . Ppar = \int fM * (vpar-Upar)^2 Jv dvpar dmu
    //    . Perp = \int fM mu B Jv dvpar dmu
    integrate_v2d(
            Kokkos::DefaultExecutionSpace(),
            temperature_res,
            KOKKOS_LAMBDA(IdxSpV2DTor2D const ispv2dtor2d) {
                IdxSp const isp(ispv2dtor2d);
                IdxVpar const ivpar(ispv2dtor2d);
                IdxMu const imu(ispv2dtor2d);
                IdxTor2D const itor2d(ispv2dtor2d);
                double const B = magnetic_field(itor2d);
                double const vpar_minus_Upar
                        = ddc::coordinate(ivpar) - mean_velocity_res(isp, itor2d);
                double const mu = ddc::coordinate(imu);
                double const jacobian_velocity = 2. * M_PI * B;
                return jacobian_velocity * (vpar_minus_Upar * vpar_minus_Upar + 2. * mu * B) / 3.
                       * allfdistribu(ispv2dtor2d);
            });
    ddc::parallel_for_each(
            Kokkos::DefaultExecutionSpace(),
            idxrange_sptor2d,
            KOKKOS_LAMBDA(IdxSpTor2D const isptor2d) {
                temperature_res(isptor2d) = temperature_res(isptor2d) / density_res(isptor2d);
            });

    // Print density, mean velocity and temperature for one (r,theta) value
    IdxRangeSp idxrange_kinsp(get_idx_range(allfdistribu));
    IdxRangeR idxrange_tor1_reduce(IdxR(2), IdxStepR(1));
    IdxRangeTheta idxrange_tor2_reduce(IdxTheta(3), IdxStepTheta(1));
    IdxRangeSpTor2D
            idxrange_sptor2d_reduce(idxrange_kinsp, idxrange_tor1_reduce, idxrange_tor2_reduce);
    ddc::parallel_for_each(
            Kokkos::DefaultExecutionSpace(),
            idxrange_sptor2d_reduce,
            KOKKOS_LAMBDA(IdxSpTor2D const isptor2d) {
                IdxSp isp(isptor2d);
                Kokkos::
                        printf("density for sp %d = %e \n",
                               (isp - idxrange_kinsp.front()).value(),
                               density_res(isptor2d));
                Kokkos::
                        printf("mean_velocity for sp %d = %e \n",
                               (isp - idxrange_kinsp.front()).value(),
                               mean_velocity_res(isptor2d));
                Kokkos::
                        printf("temperature for sp %d = %e \n",
                               (isp - idxrange_kinsp.front()).value(),
                               temperature_res(isptor2d));
            });
}


static void ComputeMaxError(
        DFieldSp_host max_error_host,
        DFieldSpTor2D const ref_value,
        DFieldSpTor2D const computed_value)
{
    IdxRangeSp idxrange_kinsp(get_idx_range(ref_value));
    IdxRangeTor2D idxrange_tor2d(get_idx_range(ref_value));

    // Compute the maximum error between ref_value and computed_value
    ddc::for_each(idxrange_kinsp, [&](IdxSp const isp) {
        max_error_host(isp) = ddc::parallel_transform_reduce(
                idxrange_tor2d,
                0.0,
                ddc::reducer::max<double>(),
                KOKKOS_LAMBDA(IdxTor2D const itor2d) {
                    return Kokkos::fabs(ref_value(isp, itor2d) - computed_value(isp, itor2d));
                });
        std::cout << "max_error = " << max_error_host(isp) << std::endl;
    });
}

static void TestMaxwellianTokamAxi()
{
    /**
     * Tests if the DFieldMemVx maxwellian function defines a maxwellian with the correct moments
     */
    IdxRangeSpV2DTor2D idxrange_spv2dtor2d = GetIdxRangeTokamAxi();
    IdxRangeSp idxrange_kinsp(ddc::select<Species>(idxrange_spv2dtor2d));
    IdxRangeSpTor2D idxrange_sptor2d(ddc::select<Species, GridTheta, GridR>(idxrange_spv2dtor2d));
    IdxRangeTor2D idxrange_tor2d(ddc::select<GridTheta, GridR>(idxrange_spv2dtor2d));
    IdxRangeV2D idxrange_v2d(ddc::select<GridVpar, GridMu>(idxrange_spv2dtor2d));

    // Initialization of the density, mean velocity and temperature
    DFieldMemSpTor2D_host density_host_alloc("density_host", idxrange_sptor2d);
    DFieldSpTor2D_host density_host = get_field(density_host_alloc);
    DFieldMemSpTor2D_host mean_velocity_host_alloc("mean_velocity_host", idxrange_sptor2d);
    DFieldSpTor2D_host mean_velocity_host = get_field(mean_velocity_host_alloc);
    DFieldMemSpTor2D_host temperature_host_alloc("temperature_host", idxrange_sptor2d);
    DFieldSpTor2D_host temperature_host = get_field(temperature_host_alloc);
    InitFluidMoments(density_host, mean_velocity_host, temperature_host);

    // Initialization of the magnetic field
    DFieldMemTor2D_host magnetic_field_host_alloc("magnetic_field_host", idxrange_tor2d);
    DFieldTor2D_host magnetic_field_host = get_field(magnetic_field_host_alloc);
    ddc::parallel_fill(Kokkos::DefaultHostExecutionSpace(), magnetic_field_host, 1.);
    auto magnetic_field_alloc = ddc::create_mirror_view_and_copy(
            Kokkos::DefaultExecutionSpace(),
            get_field(magnetic_field_host));
    DFieldTor2D magnetic_field = get_field(magnetic_field_alloc);

    // Initialization of the distribution function as a Maxwellian
    DFieldMemSpV2DTor2D allfequilibrium_alloc(idxrange_spv2dtor2d);
    DFieldSpV2DTor2D allfequilibrium = get_field(allfequilibrium_alloc);
    MaxwellianEquilibrium const init_fequilibrium(
            density_host,
            temperature_host,
            mean_velocity_host,
            magnetic_field_host);
    init_fequilibrium(allfequilibrium);

    // Computation of the fluid moments of the Maxwellian
    DFieldMemSpTor2D density_res_alloc(idxrange_sptor2d);
    DFieldSpTor2D density_res(density_res_alloc);
    DFieldMemSpTor2D mean_velocity_res_alloc(idxrange_sptor2d);
    DFieldSpTor2D mean_velocity_res(mean_velocity_res_alloc);
    DFieldMemSpTor2D temperature_res_alloc(idxrange_sptor2d);
    DFieldSpTor2D temperature_res(temperature_res_alloc);
    ComputeFluidMoments(
            density_res,
            mean_velocity_res,
            temperature_res,
            magnetic_field,
            allfequilibrium);

    // Compute the maximum error for density calculation
    auto density_alloc
            = ddc::create_mirror_view_and_copy(Kokkos::DefaultExecutionSpace(), density_host);
    DFieldSpTor2D density(density_alloc);
    DFieldMemSp_host max_error_density_host_alloc(idxrange_kinsp);
    DFieldSp_host max_error_density_host(max_error_density_host_alloc);
    ComputeMaxError(max_error_density_host, density, density_res);

    // Compute the maximum error for mean velocity calculation
    auto mean_velocity_alloc
            = ddc::create_mirror_view_and_copy(Kokkos::DefaultExecutionSpace(), mean_velocity_host);
    DFieldSpTor2D mean_velocity(mean_velocity_alloc);
    DFieldMemSp_host max_error_mean_velocity_host_alloc(idxrange_kinsp);
    DFieldSp_host max_error_mean_velocity_host(max_error_mean_velocity_host_alloc);
    ComputeMaxError(max_error_mean_velocity_host, mean_velocity, mean_velocity_res);

    // Compute the maximum error for temperature calculation
    auto temperature_alloc
            = ddc::create_mirror_view_and_copy(Kokkos::DefaultExecutionSpace(), temperature_host);
    DFieldSpTor2D temperature(temperature_alloc);
    DFieldMemSp_host max_error_temperature_host_alloc(idxrange_kinsp);
    DFieldSp_host max_error_temperature_host(max_error_temperature_host_alloc);
    ComputeMaxError(max_error_temperature_host, temperature, temperature_res);

    ddc::for_each(idxrange_kinsp, [&](IdxSp const isp) {
        EXPECT_LE(max_error_density_host(isp), 1e-3);
        EXPECT_LE(max_error_mean_velocity_host(isp), 1e-3);
        EXPECT_LE(max_error_temperature_host(isp), 1e-3);
    });
}

TEST(MaxwellianTokamAxi, Moments)
{
    TestMaxwellianTokamAxi();
}

}; // namespace
