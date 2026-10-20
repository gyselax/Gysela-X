// SPDX-License-Identifier: MIT
#pragma once

#include <cmath>

#include <ddc/ddc.hpp>

#include "curl_tokamaxi.hpp"
#include "geometry_tokamaxi.hpp"
#include "gradient_creator.hpp"
#include "mapping_tokamaxi.hpp"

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

    // For pre-computed divergence of B
    DFieldMemTor2D divB_alloc;
    DFieldTor2D divB;

    // For pre-computed contravariant components of curlB (curl of B)
    DVectorFieldMemTor2D<Rho, Theta, Phi> curlB_contra_alloc;
    DVectorFieldTor2D<Rho, Theta, Phi> curlB_contra;
};


void read_magnetic_field(
        DVectorFieldMemTor2D<Rho, Theta, Phi>& B_contra_alloc,
        DVectorFieldMemTor2D<Rho, Theta, Phi>& mu0J_contra_alloc,
        IdxRangeTor2D const& idxrange_Bfield,
        bool plot_CS);


void read_equilibrium_profiles(
        DFieldMemSpTor2D& density_alloc,
        DFieldMemSpTor2D& temperature_alloc,
        DFieldMemSpTor2D& Upar_alloc,
        IdxRangeSpTor2D const& idxrange);

void check_divB(DConstFieldTor2D const divB);

void compare_mu0J_curlB(
        DVectorConstFieldTor2D<Rho, Theta, Phi> const mu0J_contra,
        DVectorConstFieldTor2D<Rho, Theta, Phi> const curlB_contra,
        double threshold);

MagnetConfigData initialise_magnetic_config(
        IdxRangeSpTor2D const& idxrange_glob_sptor2d,
        MappingData const& mapping_data,
        IPartialDerivativeCreator<IdxRangeTor2D, Rho> const& creator_partial_derivative_rho,
        IPartialDerivativeCreator<IdxRangeTor2D, Theta> const& creator_partial_derivative_theta,
        IPartialDerivativeCreator<IdxRangeTor2D, Phi> const& creator_partial_derivative_phi,
        GradientCreator<IdxRangeTor2D, Rho, Theta, Phi> const& creator_gradient);
