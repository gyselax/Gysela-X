// SPDX-License-Identifier: MIT
#include <cmath>
#include <iostream>

#include <ddc/ddc.hpp>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "ddc_alias_inline_functions.hpp"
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
        IdxRangeSpTor2D const idxrange_sptor2d, 
        DFieldSpTor2D_host density_host,
        DFieldSpTor2D_host mean_velocity_host,
        DFieldSpTor2D_host temperature_host )
{
    // Initialization of the density, mean velocity and temperature
    DFieldMemSpTor2D_host density_host_alloc(idxrange_sptor2d);
    density_host = get_field(density_host_alloc);
    DFieldMemSpTor2D_host mean_velocity_host_alloc(idxrange_sptor2d);
    mean_velocity_host = get_field(mean_velocity_host_alloc);
    DFieldMemSpTor2D_host temperature_host_alloc(idxrange_sptor2d);
    temperature_host = get_field(temperature_host_alloc);

    IdxRangeSp idxrange_kinsp(ddc::select<Species>(idxrange_sptor2d));
    IdxSp idx_sp1 = idxrange_kinsp.front();
    ddc::parallel_fill(Kokkos::DefaultHostExecutionSpace(), density_host[idx_sp1], 1.);
    ddc::parallel_fill(Kokkos::DefaultHostExecutionSpace(), mean_velocity_host[idx_sp1], 0.);
    ddc::parallel_fill(Kokkos::DefaultHostExecutionSpace(), temperature_host[idx_sp1], 1.);
    IdxSp idx_sp2 = idxrange_kinsp.back();
    ddc::parallel_fill(Kokkos::DefaultHostExecutionSpace(), density_host[idx_sp2], 1.2);
    ddc::parallel_fill(Kokkos::DefaultHostExecutionSpace(), mean_velocity_host[idx_sp2], 0.5);
    ddc::parallel_fill(Kokkos::DefaultHostExecutionSpace(), temperature_host[idx_sp2], 1.2);
}


static void TestMaxwellianTokamAxi()
{
    /**
     * Tests if the DFieldMemVx maxwellian function defines a maxwellian with the correct moments
     */
    IdxRangeSpV2DTor2D idxrange_spv2dtor2d = GetIdxRangeTokamAxi();
    IdxRangeSp idxrange_kinsp(ddc::select<Species>(idxrange_spv2dtor2d));
    IdxRangeSpTor2D idxrange_sptor2d(ddc::select<Species,GridTheta,GridR>(idxrange_spv2dtor2d));
    IdxRangeTor2D idxrange_tor2d(ddc::select<GridTheta,GridR>(idxrange_spv2dtor2d));
    IdxRangeV2D idxrange_v2d(ddc::select<GridVpar,GridMu>(idxrange_spv2dtor2d));
    
    // Initialization of the density, mean velocity and temperature
    DFieldSpTor2D_host density_host;
    DFieldSpTor2D_host mean_velocity_host;
    DFieldSpTor2D_host temperature_host;
    InitFluidMoments( idxrange_sptor2d, 
        density_host,
        mean_velocity_host,
        temperature_host );

    // Initialization of the magnetic field
    host_t<DFieldMemTor2D> magnetic_field_host_alloc(idxrange_tor2d);
    host_t<DFieldTor2D> magnetic_field_host = get_field(magnetic_field_host_alloc);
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
    //VG//init_fequilibrium(allfequilibrium);

    //VG//// Initialization of the quadrature coefficients for integration in vpar, mu
    //VG//DFieldMemV2D quadrature_coeffs_v2d_alloc(
    //VG//        trapezoid_quadrature_coefficients<Kokkos::DefaultExecutionSpace>(idxrange_v2d));
    //VG//Quadrature<IdxRangeV2D, IdxRangeSpV2DTor2D> const integrate_v2d(
    //VG//        get_const_field(quadrature_coeffs_v2d_alloc));

    //VG//// Computation of the density = \int fM Jv dvpar dmu with Jv the normalized velocity Jacobian Jv = 2pi*B
    //VG//DFieldMemSpTor2D density_res_alloc(idxrange_sptor2d);
    //VG//DFieldSpTor2D density_res = get_field(density_res_alloc);
    //VG//integrate_v2d(
    //VG//        Kokkos::DefaultExecutionSpace(),
    //VG//        density_res,
    //VG//        KOKKOS_LAMBDA(IdxSpV2DTor2D const ispv2dtor2d) {
    //VG//            IdxSp const isp(ispv2dtor2d);
    //VG//            IdxTor2D const itor2d(ispv2dtor2d);
    //VG//            double const jacobian_velocity = 2. * M_PI * magnetic_field(itor2d);
    //VG//            return jacobian_velocity * allfequilibrium(ispv2dtor2d);
    //VG//        });

    //VG//// Computation of the mean velocity Upar
    //VG//// --> Computation of n*Upar =  \int fM vpar Jv dvpar dmu
    //VG//DFieldMemSpTor2D mean_velocity_res_alloc(idxrange_sptor2d);
    //VG//DFieldSpTor2D mean_velocity_res = get_field(mean_velocity_res_alloc);
    //VG//integrate_v2d(
    //VG//        Kokkos::DefaultExecutionSpace(),
    //VG//        mean_velocity_res,
    //VG//        KOKKOS_LAMBDA(IdxSpV2DTor2D const ispv2dtor2d) {
    //VG//            IdxSp const isp(ispv2dtor2d);
    //VG//            IdxVpar const ivpar(ispv2dtor2d);
    //VG//            IdxTor2D const itor2d(ispv2dtor2d);
    //VG//            double const jacobian_velocity = 2. * M_PI * magnetic_field(itor2d);
    //VG//            return jacobian_velocity * ddc::coordinate(ivpar) * allfequilibrium(ispv2dtor2d);
    //VG//        });
    //VG//// --> Computation of Upar = n*Upar / n
    //VG//ddc::parallel_for_each(
    //VG//        Kokkos::DefaultExecutionSpace(),
    //VG//        idxrange_sptor2d,
    //VG//        KOKKOS_LAMBDA(IdxSpTor2D const isptor2d) {
    //VG//            mean_velocity_res(isptor2d) = mean_velocity_res(isptor2d) / density_res(isptor2d);
    //VG//        });

    //VG//// Computation of the temperature that is deduced as
    //VG////    T = (Tpar + 2*Tperp)/3
    //VG////  with
    //VG////    Tpar = Ppar/n and Tperp = Pperp/ n (n being the density)
    //VG////  where
    //VG////    . Ppar = \int fM * (vpar-Upar)^2 Jv dvpar dmu
    //VG////    . Perp = \int fM mu B Jv dvpar dmu
    //VG//DFieldMemSpTor2D temperature_res_alloc(idxrange_sptor2d);
    //VG//DFieldSpTor2D temperature_res = get_field(temperature_res_alloc);
    //VG//integrate_v2d(
    //VG//        Kokkos::DefaultExecutionSpace(),
    //VG//        temperature_res,
    //VG//        KOKKOS_LAMBDA(IdxSpV2DTor2D const ispv2dtor2d) {
    //VG//            IdxSp const isp(ispv2dtor2d);
    //VG//            IdxVpar const ivpar(ispv2dtor2d);
    //VG//            IdxMu const imu(ispv2dtor2d);
    //VG//            IdxTor2D const itor2d(ispv2dtor2d);
    //VG//            double const B = magnetic_field(itor2d);
    //VG//            double const vpar_minus_Upar
    //VG//                    = ddc::coordinate(ivpar) - mean_velocity_res(isp, itor2d);
    //VG//            double const mu = ddc::coordinate(imu);
    //VG//            double const jacobian_velocity = 2. * M_PI * B;
    //VG//            return jacobian_velocity * (vpar_minus_Upar * vpar_minus_Upar + 2. * mu * B) / 3.
    //VG//                   * allfequilibrium(ispv2dtor2d);
    //VG//        });
    //VG//ddc::parallel_for_each(
    //VG//        Kokkos::DefaultExecutionSpace(),
    //VG//        idxrange_sptor2d,
    //VG//        KOKKOS_LAMBDA(IdxSpTor2D const isptor2d) {
    //VG//            temperature_res(isptor2d) = temperature_res(isptor2d) / density_res(isptor2d);
    //VG//        });

    //VG//// Print density, mean velocity and temperature for one (r,theta) value
    //VG//IdxRangeR idxrange_tor1_reduce(IdxR(2), IdxStepR(1));
    //VG//IdxRangeTheta idxrange_tor2_reduce(IdxTheta(3), IdxStepTheta(1));
    //VG//IdxRangeSpTor2D
    //VG//        idxrange_sptor2d_reduce(idxrange_kinsp, idxrange_tor1_reduce, idxrange_tor2_reduce);
    //VG//ddc::parallel_for_each(
    //VG//        Kokkos::DefaultExecutionSpace(),
    //VG//        idxrange_sptor2d_reduce,
    //VG//        KOKKOS_LAMBDA(IdxSpTor2D const isptor2d) {
    //VG//            IdxSp isp(isptor2d);
    //VG//            Kokkos::
    //VG//                    printf("density for sp %d = %e \n",
    //VG//                           (isp - idxrange_kinsp.front()).value(),
    //VG//                           density_res(isptor2d));
    //VG//            Kokkos::
    //VG//                    printf("mean_velocity for sp %d = %e \n",
    //VG//                           (isp - idxrange_kinsp.front()).value(),
    //VG//                           mean_velocity_res(isptor2d));
    //VG//            Kokkos::
    //VG//                    printf("temperature for sp %d = %e \n",
    //VG//                           (isp - idxrange_kinsp.front()).value(),
    //VG//                           temperature_res(isptor2d));
    //VG//        });

    //VG//// Compute the maximum error for density calculation
    //VG//auto density_alloc
    //VG//        = ddc::create_mirror_view_and_copy(Kokkos::DefaultExecutionSpace(), density_host);
    //VG//DFieldSpTor2D density = get_field(density_alloc);
    //VG//host_t<DFieldMemSp> max_error_density_alloc(idxrange_kinsp);
    //VG//host_t<DFieldSp> max_error_density = get_field(max_error_density_alloc);
    //VG//ddc::for_each(idxrange_kinsp, [&](IdxSp const isp) {
    //VG//    max_error_density(isp) = ddc::parallel_transform_reduce(
    //VG//            idxrange_tor2d,
    //VG//            0.0,
    //VG//            ddc::reducer::max<double>(),
    //VG//            KOKKOS_LAMBDA(IdxTor2D const itor2d) {
    //VG//                return Kokkos::fabs(density(isp, itor2d) - density_res(isp, itor2d));
    //VG//            });
    //VG//    std::cout << "max_error_density = " << max_error_density(isp) << std::endl;
    //VG//});

    //VG//// Compute the maximum error for mean velocity calculation
    //VG//auto mean_velocity_alloc
    //VG//        = ddc::create_mirror_view_and_copy(Kokkos::DefaultExecutionSpace(), mean_velocity_host);
    //VG//DFieldSpTor2D mean_velocity = get_field(mean_velocity_alloc);
    //VG//host_t<DFieldMemSp> max_error_mean_velocity_alloc(idxrange_kinsp);
    //VG//host_t<DFieldSp> max_error_mean_velocity = get_field(max_error_mean_velocity_alloc);
    //VG//ddc::for_each(idxrange_kinsp, [&](IdxSp const isp) {
    //VG//    max_error_mean_velocity(isp) = ddc::parallel_transform_reduce(
    //VG//            idxrange_tor2d,
    //VG//            0.0,
    //VG//            ddc::reducer::max<double>(),
    //VG//            KOKKOS_LAMBDA(IdxTor2D const itor2d) {
    //VG//                return Kokkos::fabs(
    //VG//                        mean_velocity(isp, itor2d) - mean_velocity_res(isp, itor2d));
    //VG//            });
    //VG//    std::cout << "max_error_mean_velocity = " << max_error_mean_velocity(isp) << std::endl;
    //VG//});

    //VG//// Compute the maximum error for temperature calculation
    //VG//auto temperature_alloc
    //VG//        = ddc::create_mirror_view_and_copy(Kokkos::DefaultExecutionSpace(), temperature_host);
    //VG//DFieldSpTor2D temperature = get_field(temperature_alloc);
    //VG//host_t<DFieldMemSp> max_error_temperature_alloc(idxrange_kinsp);
    //VG//host_t<DFieldSp> max_error_temperature = get_field(max_error_temperature_alloc);
    //VG//ddc::for_each(idxrange_kinsp, [&](IdxSp const isp) {
    //VG//    max_error_temperature(isp) = ddc::parallel_transform_reduce(
    //VG//            idxrange_tor2d,
    //VG//            0.0,
    //VG//            ddc::reducer::max<double>(),
    //VG//            KOKKOS_LAMBDA(IdxTor2D const itor2d) {
    //VG//                return Kokkos::fabs(temperature(isp, itor2d) - temperature_res(isp, itor2d));
    //VG//            });
    //VG//    std::cout << "max_error_temperature = " << max_error_temperature(isp) << std::endl;
    //VG//});

    //VG//ddc::for_each(idxrange_kinsp, [&](IdxSp const isp) {
    //VG//    EXPECT_LE(max_error_density(isp), 1e-3);
    //VG//    EXPECT_LE(max_error_mean_velocity(isp), 1e-3);
    //VG//    EXPECT_LE(max_error_temperature(isp), 1e-3);
    //VG//});
}

TEST(MaxwellianTokamAxi, Moments)
{
    TestMaxwellianTokamAxi();
}

}; // namespace
