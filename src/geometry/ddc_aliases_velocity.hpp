// SPDX-License-Identifier: MIT
#pragma once
#include <ddc/ddc.hpp>

#include "ddc_aliases.hpp"
#include "ddc_helper.hpp"
#include "geometry_velocity.hpp"
#include "vector_field.hpp"
#include "vector_field_mem.hpp"

//-----------------------------------------------------
// This file is generated using
// python bin/generate_ddc_shortcuts.py geometry_velocity.hpp ddc_aliases_velocity.hpp
//-----------------------------------------------------

//-----------------------------------------------------
// Define for each dimension combinaisons:
//  - Idx = index of the point in the point sampling
//  - IdxStep = number of grid points between points in a sampling
//  - FieldMem
//  - Field
//  - ConstField
//  - FieldMem on host
//  - Field on host
//  - ConstField on host
//-----------------------------------------------------

//-----------------------------------------------------
// Define all Idx types for each IdxRange
//-----------------------------------------------------

using IdxVpar = typename IdxRangeVpar::discrete_element_type;
using IdxMu = typename IdxRangeMu::discrete_element_type;
using IdxVparMu = typename IdxRangeVparMu::discrete_element_type;

//-----------------------------------------------------
// Define all IdxStep types for each IdxRange
//-----------------------------------------------------

using IdxStepVpar = typename IdxRangeVpar::discrete_vector_type;
using IdxStepMu = typename IdxRangeMu::discrete_vector_type;
using IdxStepVparMu = typename IdxRangeVparMu::discrete_vector_type;

//-----------------------------------------------------
// Define all Field types for each IdxRange
//-----------------------------------------------------

// ----- FieldMem ------
template <class ElementType>
using FieldMemVpar = FieldMem<ElementType, IdxRangeVpar>;
template <class ElementType>
using FieldMemMu = FieldMem<ElementType, IdxRangeMu>;
template <class ElementType>
using FieldMemVparMu = FieldMem<ElementType, IdxRangeVparMu>;

// ----- Field ---------
template <class ElementType>
using FieldVpar = Field<ElementType, IdxRangeVpar>;
template <class ElementType>
using FieldMu = Field<ElementType, IdxRangeMu>;
template <class ElementType>
using FieldVparMu = Field<ElementType, IdxRangeVparMu>;

// ----- ConstField ----
template <class ElementType>
using ConstFieldVpar = ConstField<ElementType, IdxRangeVpar>;
template <class ElementType>
using ConstFieldMu = ConstField<ElementType, IdxRangeMu>;
template <class ElementType>
using ConstFieldVparMu = ConstField<ElementType, IdxRangeVparMu>;

// ----- FieldMem on host ---
template <class ElementType>
using FieldMemVpar_host = host_t<FieldMemVpar<ElementType>>;
template <class ElementType>
using FieldMemMu_host = host_t<FieldMemMu<ElementType>>;
template <class ElementType>
using FieldMemVparMu_host = host_t<FieldMemVparMu<ElementType>>;

// ----- Field on host ------
template <class ElementType>
using FieldVpar_host = host_t<FieldVpar<ElementType>>;
template <class ElementType>
using FieldMu_host = host_t<FieldMu<ElementType>>;
template <class ElementType>
using FieldVparMu_host = host_t<FieldVparMu<ElementType>>;

// ----- ConstField on host --
template <class ElementType>
using ConstFieldVpar_host = host_t<ConstFieldVpar<ElementType>>;
template <class ElementType>
using ConstFieldMu_host = host_t<ConstFieldMu<ElementType>>;
template <class ElementType>
using ConstFieldVparMu_host = host_t<ConstFieldVparMu<ElementType>>;

//-----------------------------------------------------
// Define all Field types on doubles for each IdxRange
//-----------------------------------------------------

// ----- FieldMem ------
using DFieldMemVpar = FieldMemVpar<double>;
using DFieldMemMu = FieldMemMu<double>;
using DFieldMemVparMu = FieldMemVparMu<double>;

// ----- Field ---------
using DFieldVpar = FieldVpar<double>;
using DFieldMu = FieldMu<double>;
using DFieldVparMu = FieldVparMu<double>;

// ----- ConstField ----
using DConstFieldVpar = ConstFieldVpar<double>;
using DConstFieldMu = ConstFieldMu<double>;
using DConstFieldVparMu = ConstFieldVparMu<double>;

// ----- FieldMem on host ---
using DFieldMemVpar_host = FieldMemVpar_host<double>;
using DFieldMemMu_host = FieldMemMu_host<double>;
using DFieldMemVparMu_host = FieldMemVparMu_host<double>;

// ----- Field on host ------
using DFieldVpar_host = FieldVpar_host<double>;
using DFieldMu_host = FieldMu_host<double>;
using DFieldVparMu_host = FieldVparMu_host<double>;

// ----- ConstField on host --
using DConstFieldVpar_host = ConstFieldVpar_host<double>;
using DConstFieldMu_host = ConstFieldMu_host<double>;
using DConstFieldVparMu_host = ConstFieldVparMu_host<double>;

//-----------------------------------------------------
// Define all VectorField types for each IdxRange
//-----------------------------------------------------

// ----- VectorFieldMem ------
template <class ElementType, class... Dims>
using VectorFieldMemVpar = VectorFieldMem<ElementType, IdxRangeVpar, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMemMu = VectorFieldMem<ElementType, IdxRangeMu, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMemVparMu = VectorFieldMem<ElementType, IdxRangeVparMu, VectorIndexSet<Dims...>>;

// ----- VectorField ---------
template <class ElementType, class... Dims>
using VectorFieldVpar = VectorField<ElementType, IdxRangeVpar, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMu = VectorField<ElementType, IdxRangeMu, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldVparMu = VectorField<ElementType, IdxRangeVparMu, VectorIndexSet<Dims...>>;

// ----- VectorConstField ----
template <class ElementType, class... Dims>
using VectorConstFieldVpar = VectorConstField<ElementType, IdxRangeVpar, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorConstFieldMu = VectorConstField<ElementType, IdxRangeMu, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorConstFieldVparMu
        = VectorConstField<ElementType, IdxRangeVparMu, VectorIndexSet<Dims...>>;

// ----- VectorFieldMem on host ---
template <class ElementType, class... Dims>
using VectorFieldMemVpar_host = host_t<VectorFieldMemVpar<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMemMu_host = host_t<VectorFieldMemMu<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMemVparMu_host = host_t<VectorFieldMemVparMu<ElementType, Dims...>>;

// ----- VectorField on host ------
template <class ElementType, class... Dims>
using VectorFieldVpar_host = host_t<VectorFieldVpar<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMu_host = host_t<VectorFieldMu<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldVparMu_host = host_t<VectorFieldVparMu<ElementType, Dims...>>;

// ----- VectorConstField on host --
template <class ElementType, class... Dims>
using VectorConstFieldVpar_host = host_t<VectorConstFieldVpar<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorConstFieldMu_host = host_t<VectorConstFieldMu<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorConstFieldVparMu_host = host_t<VectorConstFieldVparMu<ElementType, Dims...>>;

//-----------------------------------------------------
// Define all VectorField types on doubles for each IdxRange
//-----------------------------------------------------

// ----- VectorFieldMem ------
template <class... Dims>
using DVectorFieldMemVpar = VectorFieldMemVpar<double, Dims...>;
template <class... Dims>
using DVectorFieldMemMu = VectorFieldMemMu<double, Dims...>;
template <class... Dims>
using DVectorFieldMemVparMu = VectorFieldMemVparMu<double, Dims...>;

// ----- VectorField ---------
template <class... Dims>
using DVectorFieldVpar = VectorFieldVpar<double, Dims...>;
template <class... Dims>
using DVectorFieldMu = VectorFieldMu<double, Dims...>;
template <class... Dims>
using DVectorFieldVparMu = VectorFieldVparMu<double, Dims...>;

// ----- VectorConstField ----
template <class... Dims>
using DVectorConstFieldVpar = VectorConstFieldVpar<double, Dims...>;
template <class... Dims>
using DVectorConstFieldMu = VectorConstFieldMu<double, Dims...>;
template <class... Dims>
using DVectorConstFieldVparMu = VectorConstFieldVparMu<double, Dims...>;

// ----- VectorFieldMem on host ---
template <class... Dims>
using DVectorFieldMemVpar_host = VectorFieldMemVpar_host<double, Dims...>;
template <class... Dims>
using DVectorFieldMemMu_host = VectorFieldMemMu_host<double, Dims...>;
template <class... Dims>
using DVectorFieldMemVparMu_host = VectorFieldMemVparMu_host<double, Dims...>;

// ----- VectorField on host ------
template <class... Dims>
using DVectorFieldVpar_host = VectorFieldVpar_host<double, Dims...>;
template <class... Dims>
using DVectorFieldMu_host = VectorFieldMu_host<double, Dims...>;
template <class... Dims>
using DVectorFieldVparMu_host = VectorFieldVparMu_host<double, Dims...>;

// ----- VectorConstField on host --
template <class... Dims>
using DVectorConstFieldVpar_host = VectorConstFieldVpar_host<double, Dims...>;
template <class... Dims>
using DVectorConstFieldMu_host = VectorConstFieldMu_host<double, Dims...>;
template <class... Dims>
using DVectorConstFieldVparMu_host = VectorConstFieldVparMu_host<double, Dims...>;
