// SPDX-License-Identifier: MIT
#include <cmath>
#include <iostream>

#include <ddc/ddc.hpp>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "BstareqB.hpp"
#include "ddc_alias_inline_functions.hpp"
#include "fluid_moments.hpp"
#include "geometry_tokamaxi.hpp"
#include "maxwellianequilibrium.hpp"
#include "mesh_builder.hpp"
#include "quadrature.hpp"
#include "spline_definitions_tokamaxi.hpp"
#include "transpose.hpp"
#include "trapezoid_quadrature.hpp"

namespace {

using ExampleSplineInterpPointsTor1
        = ddc::GrevilleInterpolationPoints<BSplinesTor1, SplineTor1Boundary, SplineTor1Boundary>;
using ExampleSplineInterpPointsTor2
        = ddc::GrevilleInterpolationPoints<BSplinesTor2, SplineTor2Boundary, SplineTor2Boundary>;
using AdvecFieldTor2D = AdvectionFieldRhoTheta<Curvilinear2DtoRZ, IdxRangeTor2D, IdxRangeSpV2DTor2D, IdxRangeTor2D>;
using ToroidalToCartesianMapping = ToroidalToCartesian<Curvilinear2DToRZ>;

static IdxRangeSpTor2DV2D GetIdxRangeTokamAxi()
{
    int nb_kinspecies(2);
    IdxRangeSp idxrange_kinsp = IdxRangeSp(IdxSp(0), IdxStepSp(nb_kinspecies));

    CoordTor1 const r_min(0.);
    CoordTor1 const r_max(150.);
    IdxStepTor1 const r_size(4);
    CoordTor2 const theta_min(0.);
    CoordTor2 const theta_max(2 * M_PI);
    IdxStepTor2 const theta_size(4);
    CoordVpar const vpar_min(-7.);
    CoordVpar const vpar_max(7.);
    IdxStepVpar const vpar_size(128);
    CoordMu const mu_min(0.);
    CoordMu const mu_max(12.);
    IdxStepMu const mu_size(256);

    // Creating mesh & supports
    ddc::init_discrete_space<BSplinesTor1>(build_uniform_break_points(r_min, r_max, r_size));
    ddc::init_discrete_space<BSplinesTor2>(
            build_uniform_break_points(theta_min, theta_max, theta_size));
    ddc::init_discrete_space<BSplinesVpar>(
            build_uniform_break_points(vpar_min, vpar_max, vpar_size));
    ddc::init_discrete_space<BSplinesMu>(build_uniform_break_points(mu_min, mu_max, mu_size));

    ddc::init_discrete_space<GridTor1>(ExampleSplineInterpPointsTor1::get_sampling<GridTor1>());
    ddc::init_discrete_space<GridTor2>(ExampleSplineInterpPointsTor2::get_sampling<GridTor2>());
    std::vector<CoordVpar> vpar_grid_points(
            build_uniform_break_points(vpar_min, vpar_max, vpar_size));
    ddc::init_discrete_space<GridVpar>(
            SplineInterpPointsVpar::get_sampling<GridVpar>(vpar_grid_points));
    std::vector<CoordMu> mu_grid_points(build_uniform_break_points(mu_min, mu_max, mu_size));
    ddc::init_discrete_space<GridMu>(SplineInterpPointsMu::get_sampling<GridMu>(mu_grid_points));

    IdxRangeTor1 gridtor1(ExampleSplineInterpPointsTor1::get_domain<GridTor1>());
    IdxRangeTor2 gridtor2(ExampleSplineInterpPointsTor2::get_domain<GridTor2>());
    IdxRangeVpar gridvpar(SplineInterpPointsVpar::get_domain<GridVpar>());
    IdxRangeMu gridmu(SplineInterpPointsMu::get_domain<GridMu>());
    IdxRangeSpTor2DV2D const
            idxrange_sptor2dv2d(idxrange_kinsp, gridvpar, gridmu, gridtor1, gridtor2);

    return idxrange_sptor2dv2d;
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
        DFieldSpTor2DV2D const allfdistribu)
{
    IdxRangeSpTor2D idxrange_sptor2d(get_idx_range(allfdistribu));
    IdxRangeV2D idxrange_v2d(get_idx_range(allfdistribu));

    // Initialisation of the quadrature coefficients for integration in vpar, mu
    DFieldMemV2D quadrature_coeffs_v2d_alloc(
            trapezoid_quadrature_coefficients<Kokkos::DefaultExecutionSpace>(idxrange_v2d));
    Quadrature<IdxRangeV2D, IdxRangeSpTor2DV2D> const integrate_v2d(
            get_const_field(quadrature_coeffs_v2d_alloc));

    // Initialisation of Bstar = B
    BstarEqB Bstar_builder(get_const_field(magnetic_field));
    IdxRangeSpTor2DVpar idxrange_Bstar(get_idx_range(allfdistribu));
    DFieldMemSpTor2DVpar Bstar_alloc(idxrange_Bstar);
    DFieldSpTor2DVpar Bstar(get_field(Bstar_alloc));
    Bstar_builder(Bstar);

    // Initialisation of the (!placeholder!) advection field operator
    ToroidalToCartesianMapping mapping();
    AdvecFieldTor2D advection_field_tor2d(
        mapping,
        get_const_field(Bstar),
        get_const_field(Bstar),
        get_const_field(Bstar));

    FluidMoments<BstarEqB, IdxRangeSpTor2DV2D> moments(integrate_v2d, Bstar_builder, advection_field_tor2d);
    moments(density_res,
            get_const_field(allfdistribu),
            FluidMoments<BstarEqB, IdxRangeSpTor2DV2D>::s_density);
    moments(mean_velocity_res,
            get_const_field(allfdistribu),
            get_const_field(density_res),
            FluidMoments<BstarEqB, IdxRangeSpTor2DV2D>::s_velocity);
    moments(temperature_res,
            get_const_field(allfdistribu),
            get_const_field(density_res),
            get_const_field(mean_velocity_res),
            FluidMoments<BstarEqB, IdxRangeSpTor2DV2D>::s_temperature);

    // Print density, mean velocity and temperature for one (r,theta) value
    IdxRangeSp idxrange_kinsp(get_idx_range(allfdistribu));
    IdxRangeTor1 idxrange_tor1_reduce(IdxTor1(2), IdxStepTor1(1));
    IdxRangeTor2 idxrange_tor2_reduce(IdxTor2(3), IdxStepTor2(1));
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
    ddc::host_for_each(idxrange_kinsp, [&](IdxSp const isp) {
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
    IdxRangeSpTor2DV2D idxrange_sptor2dv2d = GetIdxRangeTokamAxi();
    IdxRangeSp idxrange_kinsp(ddc::select<Species>(idxrange_sptor2dv2d));
    IdxRangeSpTor2D idxrange_sptor2d(ddc::select<Species, GridTor2, GridTor1>(idxrange_sptor2dv2d));
    IdxRangeTor2D idxrange_tor2d(ddc::select<GridTor2, GridTor1>(idxrange_sptor2dv2d));
    IdxRangeV2D idxrange_v2d(ddc::select<GridVpar, GridMu>(idxrange_sptor2dv2d));

    // Initialisation of the density, mean velocity and temperature
    DFieldMemSpTor2D_host density_host_alloc("density_host", idxrange_sptor2d);
    DFieldSpTor2D_host density_host = get_field(density_host_alloc);
    DFieldMemSpTor2D_host mean_velocity_host_alloc("mean_velocity_host", idxrange_sptor2d);
    DFieldSpTor2D_host mean_velocity_host = get_field(mean_velocity_host_alloc);
    DFieldMemSpTor2D_host temperature_host_alloc("temperature_host", idxrange_sptor2d);
    DFieldSpTor2D_host temperature_host = get_field(temperature_host_alloc);
    InitFluidMoments(density_host, mean_velocity_host, temperature_host);

    // Initialisation of the magnetic field
    DFieldMemTor2D_host magnetic_field_host_alloc("magnetic_field_host", idxrange_tor2d);
    DFieldTor2D_host magnetic_field_host = get_field(magnetic_field_host_alloc);
    ddc::parallel_fill(Kokkos::DefaultHostExecutionSpace(), magnetic_field_host, 1.);
    auto magnetic_field_alloc = ddc::create_mirror_view_and_copy(
            Kokkos::DefaultExecutionSpace(),
            get_field(magnetic_field_host));
    DFieldTor2D magnetic_field = get_field(magnetic_field_alloc);

    // Initialisation of the distribution function as a Maxwellian
    IdxRangeSpV2DTor2D idxrange_spv2dtor2d(idxrange_sptor2d, idxrange_v2d);
    DFieldMemSpV2DTor2D allfequilibrium_spv2dtor2d_alloc(idxrange_spv2dtor2d);
    DFieldSpV2DTor2D allfequilibrium_spv2dtor2d = get_field(allfequilibrium_spv2dtor2d_alloc);
    MaxwellianEquilibrium const init_fequilibrium(
            density_host,
            temperature_host,
            mean_velocity_host,
            magnetic_field_host);
    init_fequilibrium(allfequilibrium_spv2dtor2d);

    DFieldMemSpTor2DV2D allfequilibrium_alloc(idxrange_sptor2dv2d);
    DFieldSpTor2DV2D allfequilibrium = get_field(allfequilibrium_alloc);
    transpose_layout(
            Kokkos::DefaultExecutionSpace(),
            allfequilibrium,
            get_const_field(allfequilibrium_spv2dtor2d));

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

    ddc::host_for_each(idxrange_kinsp, [&](IdxSp const isp) {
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
