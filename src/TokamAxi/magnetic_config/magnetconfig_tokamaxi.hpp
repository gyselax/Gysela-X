// SPDX-License-Identifier: MIT
#pragma once

#include <cmath>

#include <ddc/ddc.hpp>

#include "ddc_aliases_tokamaxi.hpp"
#include "geometry_tokamaxi.hpp"
#include "gradient_creator.hpp"
#include "mapping_tokamaxi.hpp"

// A structure containing information required to initialise the magnetic configuration on Device
struct MagnetConfigData
{
    DVectorFieldMemTor2D<Rho, Theta, Phi> B_contra_alloc;
    DVectorFieldTor2D<Rho, Theta, Phi> B_contra;

    DFieldMemSpTor2D density_init_sptor2D_alloc;
    DFieldSpTor2D density_init_sptor2D;
    DFieldMemSpTor2D temperature_init_sptor2D_alloc;
    DFieldSpTor2D temperature_init_sptor2D;
    DFieldMemSpTor2D parallel_momentum_init_sptor2D_alloc;
    DFieldSpTor2D parallel_momentum_init_sptor2D;

    // For pre-computed norm of B
    DFieldMemTor2D B_norm_alloc;
    DFieldTor2D B_norm;

    // For pre-computed contravariant components of curlb (curl of b) where b = B/|B|
    //  Used to compute the contravariant components of \vec{Bstar} = \vec{B} + (m_s * vpars / q_s) (curl b)
    DVectorFieldMemTor2D<Rho, Theta, Phi> curlb_contra_alloc;
    DVectorFieldTor2D<Rho, Theta, Phi> curlb_contra;

    // For pre-computed contravariant components of b.curl(b)
    //  Used to compute Bstar_parallel = B + (m_s * vpars / q_s) b.curl(b)
    DFieldMemTor2D b_dot_curlb_alloc;
    DFieldTor2D b_dot_curlb;

    // For pre-computed covariant components of gradB
    //  Used to compute vD.gradx^i = (vpars^2 + mus B)/(hat_Zs * Bpars B) [B, x^i] with x^i = (rho, theta, phi)
    //  and for the computation of the advection field in vpar direction Avpar with
    //   Avpar = - \vec{Bstar} / Bstar_parallel . \vec{\nabla} (\mu B + q_s \Phi)
    DVectorFieldMem<IdxRangeTor2D, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>> gradB_cov_alloc;
    DVectorField<IdxRangeTor2D, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>> gradB_cov;

    // For pre-computed contravariant components of curlB_perp (perpendicular component of curlB)
    //  Used to compute vms.gradx^i = vD.gradx^i + (vpars^2 / (hat_Zs * Bpars * B)) (curl B)_\perp
    DVectorFieldMemTor2D<Rho, Theta, Phi> curlB_perp_contra_alloc;
    DVectorFieldTor2D<Rho, Theta, Phi> curlB_perp_contra;
};


void read_B_contra(
        DVectorFieldMemTor2D<Rho, Theta, Phi>& B_contra_alloc,
        IdxRangeTor2D const& idxrange_Bfield,
        bool logical_PDI_plotCS);

void read_equilibrium_profiles(
        DFieldMemSpTor2D& density_alloc,
        DFieldMemSpTor2D& temperature_alloc,
        DFieldMemSpTor2D& parallel_momentum_alloc,
        IdxRangeSpTor2D const& idxrange);

void compute_divB(
        DFieldTor2D divB,
        IdxRangeTor2D const& idxrange_B,
        MappingData const& mapping_data,
        IPartialDerivativeCreator<IdxRangeTor2D, Rho> const& creator_partial_derivative_rho,
        IPartialDerivativeCreator<IdxRangeTor2D, Theta> const& creator_partial_derivative_theta,
        DVectorConstFieldTor2D<Rho, Theta, Phi> const& B_contra,
        bool logical_PDI_plotCS);

void check_divB(DConstFieldTor2D const divB);

MagnetConfigData initialise_magnetic_config(
        IdxRangeSpTor2D const& idxrange_glob_sptor2d,
        MappingData const& mapping_data,
        IPartialDerivativeCreator<IdxRangeTor2D, Rho> const& creator_partial_derivative_rho,
        IPartialDerivativeCreator<IdxRangeTor2D, Theta> const& creator_partial_derivative_theta,
        IPartialDerivativeCreator<IdxRangeTor2D, Phi> const& creator_partial_derivative_phi,
        GradientCreator<IdxRangeTor2D, Rho, Theta, Phi> const& creator_gradient,
        bool logical_PDI_plotCS);
