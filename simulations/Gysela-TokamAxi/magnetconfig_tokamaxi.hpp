// SPDX-License-Identifier: MIT
#pragma once

#include <cmath>

#include <ddc/ddc.hpp>

#include "geometry_tokamaxi.hpp"
#include "gradient_creator.hpp"
#include "mapping_tokamaxi.hpp"

using GradientCovTokamAxi = GradientCreator<IdxRangeTor2D, Rho, Theta, Phi>;

// A structure containing information required to initialise the magnetic configuration on Device
struct MagnetConfigData
{
    DVectorFieldMemTor2D<Rho, Theta, Phi> B_contra_alloc;
    DVectorFieldTor2D<Rho, Theta, Phi> B_contra;
    DVectorFieldMemTor2D<Rho, Theta, Phi> mu0J_contra_alloc;
    DVectorFieldTor2D<Rho, Theta, Phi> mu0J_contra;

    DFieldMemSpTor2D density_init_sptor2D_alloc;
    DFieldSpTor2D density_init_sptor2D;
    DFieldMemSpTor2D temperature_init_sptor2D_alloc;
    DFieldSpTor2D temperature_init_sptor2D;
    DFieldMemSpTor2D Upar_init_sptor2D_alloc;
    DFieldSpTor2D Upar_init_sptor2D;

    // For pre-computed norm of B
    DFieldMemTor2D B_norm_alloc;
    DFieldTor2D B_norm;

    // For pre-computed Grad B
    DVectorFieldMem<IdxRangeTor2D, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>> gradB_cov_alloc;
    DVectorField<IdxRangeTor2D, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>> gradB_cov;
};


MagnetConfigData initialise_magnetic_config(
        IdxRangeSpTor2D const& idxrange_glob_sptor2d,
        MappingData const& mapping_data,
        GradientCovTokamAxi const& gradient_cov);
