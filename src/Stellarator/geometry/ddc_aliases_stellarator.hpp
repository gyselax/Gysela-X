// SPDX-License-Identifier: MIT
#pragma once
#include <ddc/ddc.hpp>

#include "ddc_aliases.hpp"
#include "ddc_helper.hpp"
#include "geometry_stellarator.hpp"
#include "vector_field.hpp"
#include "vector_field_mem.hpp"

//-----------------------------------------------------
// This file is generated using
// python bin/generate_ddc_shortcuts.py geometry_stellarator.hpp ddc_aliases_stellarator.hpp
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

using IdxSpV2DTor3D = typename IdxRangeSpV2DTor3D::discrete_element_type;
using IdxSpTor3DV2D = typename IdxRangeSpTor3DV2D::discrete_element_type;
using IdxV2DTor3D = typename IdxRangeV2DTor3D::discrete_element_type;
using IdxTor3DV2D = typename IdxRangeTor3DV2D::discrete_element_type;
using IdxSpTor3D = typename IdxRangeSpTor3D::discrete_element_type;
using IdxTor3D = typename IdxRangeTor3D::discrete_element_type;
using IdxSpTor3DVpar = typename IdxRangeSpTor3DVpar::discrete_element_type;
using IdxTor3DVpar = typename IdxRangeTor3DVpar::discrete_element_type;

//-----------------------------------------------------
// Define all IdxStep types for each IdxRange
//-----------------------------------------------------

using IdxStepSpV2DTor3D = typename IdxRangeSpV2DTor3D::discrete_vector_type;
using IdxStepSpTor3DV2D = typename IdxRangeSpTor3DV2D::discrete_vector_type;
using IdxStepV2DTor3D = typename IdxRangeV2DTor3D::discrete_vector_type;
using IdxStepTor3DV2D = typename IdxRangeTor3DV2D::discrete_vector_type;
using IdxStepSpTor3D = typename IdxRangeSpTor3D::discrete_vector_type;
using IdxStepTor3D = typename IdxRangeTor3D::discrete_vector_type;
using IdxStepSpTor3DVpar = typename IdxRangeSpTor3DVpar::discrete_vector_type;
using IdxStepTor3DVpar = typename IdxRangeTor3DVpar::discrete_vector_type;

//-----------------------------------------------------
// Define all Field types for each IdxRange
//-----------------------------------------------------

// ----- FieldMem ------
template <class ElementType>
using FieldMemSpV2DTor3D = FieldMem<ElementType, IdxRangeSpV2DTor3D>;
template <class ElementType>
using FieldMemSpTor3DV2D = FieldMem<ElementType, IdxRangeSpTor3DV2D>;
template <class ElementType>
using FieldMemV2DTor3D = FieldMem<ElementType, IdxRangeV2DTor3D>;
template <class ElementType>
using FieldMemTor3DV2D = FieldMem<ElementType, IdxRangeTor3DV2D>;
template <class ElementType>
using FieldMemSpTor3D = FieldMem<ElementType, IdxRangeSpTor3D>;
template <class ElementType>
using FieldMemTor3D = FieldMem<ElementType, IdxRangeTor3D>;
template <class ElementType>
using FieldMemSpTor3DVpar = FieldMem<ElementType, IdxRangeSpTor3DVpar>;
template <class ElementType>
using FieldMemTor3DVpar = FieldMem<ElementType, IdxRangeTor3DVpar>;

// ----- Field ---------
template <class ElementType>
using FieldSpV2DTor3D = Field<ElementType, IdxRangeSpV2DTor3D>;
template <class ElementType>
using FieldSpTor3DV2D = Field<ElementType, IdxRangeSpTor3DV2D>;
template <class ElementType>
using FieldV2DTor3D = Field<ElementType, IdxRangeV2DTor3D>;
template <class ElementType>
using FieldTor3DV2D = Field<ElementType, IdxRangeTor3DV2D>;
template <class ElementType>
using FieldSpTor3D = Field<ElementType, IdxRangeSpTor3D>;
template <class ElementType>
using FieldTor3D = Field<ElementType, IdxRangeTor3D>;
template <class ElementType>
using FieldSpTor3DVpar = Field<ElementType, IdxRangeSpTor3DVpar>;
template <class ElementType>
using FieldTor3DVpar = Field<ElementType, IdxRangeTor3DVpar>;

// ----- ConstField ----
template <class ElementType>
using ConstFieldSpV2DTor3D = ConstField<ElementType, IdxRangeSpV2DTor3D>;
template <class ElementType>
using ConstFieldSpTor3DV2D = ConstField<ElementType, IdxRangeSpTor3DV2D>;
template <class ElementType>
using ConstFieldV2DTor3D = ConstField<ElementType, IdxRangeV2DTor3D>;
template <class ElementType>
using ConstFieldTor3DV2D = ConstField<ElementType, IdxRangeTor3DV2D>;
template <class ElementType>
using ConstFieldSpTor3D = ConstField<ElementType, IdxRangeSpTor3D>;
template <class ElementType>
using ConstFieldTor3D = ConstField<ElementType, IdxRangeTor3D>;
template <class ElementType>
using ConstFieldSpTor3DVpar = ConstField<ElementType, IdxRangeSpTor3DVpar>;
template <class ElementType>
using ConstFieldTor3DVpar = ConstField<ElementType, IdxRangeTor3DVpar>;

// ----- FieldMem on host ---
template <class ElementType>
using FieldMemSpV2DTor3D_host = host_t<FieldMemSpV2DTor3D<ElementType>>;
template <class ElementType>
using FieldMemSpTor3DV2D_host = host_t<FieldMemSpTor3DV2D<ElementType>>;
template <class ElementType>
using FieldMemV2DTor3D_host = host_t<FieldMemV2DTor3D<ElementType>>;
template <class ElementType>
using FieldMemTor3DV2D_host = host_t<FieldMemTor3DV2D<ElementType>>;
template <class ElementType>
using FieldMemSpTor3D_host = host_t<FieldMemSpTor3D<ElementType>>;
template <class ElementType>
using FieldMemTor3D_host = host_t<FieldMemTor3D<ElementType>>;
template <class ElementType>
using FieldMemSpTor3DVpar_host = host_t<FieldMemSpTor3DVpar<ElementType>>;
template <class ElementType>
using FieldMemTor3DVpar_host = host_t<FieldMemTor3DVpar<ElementType>>;

// ----- Field on host ------
template <class ElementType>
using FieldSpV2DTor3D_host = host_t<FieldSpV2DTor3D<ElementType>>;
template <class ElementType>
using FieldSpTor3DV2D_host = host_t<FieldSpTor3DV2D<ElementType>>;
template <class ElementType>
using FieldV2DTor3D_host = host_t<FieldV2DTor3D<ElementType>>;
template <class ElementType>
using FieldTor3DV2D_host = host_t<FieldTor3DV2D<ElementType>>;
template <class ElementType>
using FieldSpTor3D_host = host_t<FieldSpTor3D<ElementType>>;
template <class ElementType>
using FieldTor3D_host = host_t<FieldTor3D<ElementType>>;
template <class ElementType>
using FieldSpTor3DVpar_host = host_t<FieldSpTor3DVpar<ElementType>>;
template <class ElementType>
using FieldTor3DVpar_host = host_t<FieldTor3DVpar<ElementType>>;

// ----- ConstField on host --
template <class ElementType>
using ConstFieldSpV2DTor3D_host = host_t<ConstFieldSpV2DTor3D<ElementType>>;
template <class ElementType>
using ConstFieldSpTor3DV2D_host = host_t<ConstFieldSpTor3DV2D<ElementType>>;
template <class ElementType>
using ConstFieldV2DTor3D_host = host_t<ConstFieldV2DTor3D<ElementType>>;
template <class ElementType>
using ConstFieldTor3DV2D_host = host_t<ConstFieldTor3DV2D<ElementType>>;
template <class ElementType>
using ConstFieldSpTor3D_host = host_t<ConstFieldSpTor3D<ElementType>>;
template <class ElementType>
using ConstFieldTor3D_host = host_t<ConstFieldTor3D<ElementType>>;
template <class ElementType>
using ConstFieldSpTor3DVpar_host = host_t<ConstFieldSpTor3DVpar<ElementType>>;
template <class ElementType>
using ConstFieldTor3DVpar_host = host_t<ConstFieldTor3DVpar<ElementType>>;

//-----------------------------------------------------
// Define all Field types on doubles for each IdxRange
//-----------------------------------------------------

// ----- FieldMem ------
using DFieldMemSpV2DTor3D = FieldMemSpV2DTor3D<double>;
using DFieldMemSpTor3DV2D = FieldMemSpTor3DV2D<double>;
using DFieldMemV2DTor3D = FieldMemV2DTor3D<double>;
using DFieldMemTor3DV2D = FieldMemTor3DV2D<double>;
using DFieldMemSpTor3D = FieldMemSpTor3D<double>;
using DFieldMemTor3D = FieldMemTor3D<double>;
using DFieldMemSpTor3DVpar = FieldMemSpTor3DVpar<double>;
using DFieldMemTor3DVpar = FieldMemTor3DVpar<double>;

// ----- Field ---------
using DFieldSpV2DTor3D = FieldSpV2DTor3D<double>;
using DFieldSpTor3DV2D = FieldSpTor3DV2D<double>;
using DFieldV2DTor3D = FieldV2DTor3D<double>;
using DFieldTor3DV2D = FieldTor3DV2D<double>;
using DFieldSpTor3D = FieldSpTor3D<double>;
using DFieldTor3D = FieldTor3D<double>;
using DFieldSpTor3DVpar = FieldSpTor3DVpar<double>;
using DFieldTor3DVpar = FieldTor3DVpar<double>;

// ----- ConstField ----
using DConstFieldSpV2DTor3D = ConstFieldSpV2DTor3D<double>;
using DConstFieldSpTor3DV2D = ConstFieldSpTor3DV2D<double>;
using DConstFieldV2DTor3D = ConstFieldV2DTor3D<double>;
using DConstFieldTor3DV2D = ConstFieldTor3DV2D<double>;
using DConstFieldSpTor3D = ConstFieldSpTor3D<double>;
using DConstFieldTor3D = ConstFieldTor3D<double>;
using DConstFieldSpTor3DVpar = ConstFieldSpTor3DVpar<double>;
using DConstFieldTor3DVpar = ConstFieldTor3DVpar<double>;

// ----- FieldMem on host ---
using DFieldMemSpV2DTor3D_host = FieldMemSpV2DTor3D_host<double>;
using DFieldMemSpTor3DV2D_host = FieldMemSpTor3DV2D_host<double>;
using DFieldMemV2DTor3D_host = FieldMemV2DTor3D_host<double>;
using DFieldMemTor3DV2D_host = FieldMemTor3DV2D_host<double>;
using DFieldMemSpTor3D_host = FieldMemSpTor3D_host<double>;
using DFieldMemTor3D_host = FieldMemTor3D_host<double>;
using DFieldMemSpTor3DVpar_host = FieldMemSpTor3DVpar_host<double>;
using DFieldMemTor3DVpar_host = FieldMemTor3DVpar_host<double>;

// ----- Field on host ------
using DFieldSpV2DTor3D_host = FieldSpV2DTor3D_host<double>;
using DFieldSpTor3DV2D_host = FieldSpTor3DV2D_host<double>;
using DFieldV2DTor3D_host = FieldV2DTor3D_host<double>;
using DFieldTor3DV2D_host = FieldTor3DV2D_host<double>;
using DFieldSpTor3D_host = FieldSpTor3D_host<double>;
using DFieldTor3D_host = FieldTor3D_host<double>;
using DFieldSpTor3DVpar_host = FieldSpTor3DVpar_host<double>;
using DFieldTor3DVpar_host = FieldTor3DVpar_host<double>;

// ----- ConstField on host --
using DConstFieldSpV2DTor3D_host = ConstFieldSpV2DTor3D_host<double>;
using DConstFieldSpTor3DV2D_host = ConstFieldSpTor3DV2D_host<double>;
using DConstFieldV2DTor3D_host = ConstFieldV2DTor3D_host<double>;
using DConstFieldTor3DV2D_host = ConstFieldTor3DV2D_host<double>;
using DConstFieldSpTor3D_host = ConstFieldSpTor3D_host<double>;
using DConstFieldTor3D_host = ConstFieldTor3D_host<double>;
using DConstFieldSpTor3DVpar_host = ConstFieldSpTor3DVpar_host<double>;
using DConstFieldTor3DVpar_host = ConstFieldTor3DVpar_host<double>;

//-----------------------------------------------------
// Define all VectorField types for each IdxRange
//-----------------------------------------------------

// ----- VectorFieldMem ------
template <class ElementType, class... Dims>
using VectorFieldMemSpV2DTor3D
        = VectorFieldMem<ElementType, IdxRangeSpV2DTor3D, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMemSpTor3DV2D
        = VectorFieldMem<ElementType, IdxRangeSpTor3DV2D, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMemV2DTor3D
        = VectorFieldMem<ElementType, IdxRangeV2DTor3D, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMemTor3DV2D
        = VectorFieldMem<ElementType, IdxRangeTor3DV2D, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMemSpTor3D = VectorFieldMem<ElementType, IdxRangeSpTor3D, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMemTor3D = VectorFieldMem<ElementType, IdxRangeTor3D, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMemSpTor3DVpar
        = VectorFieldMem<ElementType, IdxRangeSpTor3DVpar, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMemTor3DVpar
        = VectorFieldMem<ElementType, IdxRangeTor3DVpar, VectorIndexSet<Dims...>>;

// ----- VectorField ---------
template <class ElementType, class... Dims>
using VectorFieldSpV2DTor3D = VectorField<ElementType, IdxRangeSpV2DTor3D, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldSpTor3DV2D = VectorField<ElementType, IdxRangeSpTor3DV2D, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldV2DTor3D = VectorField<ElementType, IdxRangeV2DTor3D, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldTor3DV2D = VectorField<ElementType, IdxRangeTor3DV2D, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldSpTor3D = VectorField<ElementType, IdxRangeSpTor3D, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldTor3D = VectorField<ElementType, IdxRangeTor3D, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldSpTor3DVpar
        = VectorField<ElementType, IdxRangeSpTor3DVpar, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldTor3DVpar = VectorField<ElementType, IdxRangeTor3DVpar, VectorIndexSet<Dims...>>;

// ----- VectorConstField ----
template <class ElementType, class... Dims>
using VectorConstFieldSpV2DTor3D
        = VectorConstField<ElementType, IdxRangeSpV2DTor3D, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorConstFieldSpTor3DV2D
        = VectorConstField<ElementType, IdxRangeSpTor3DV2D, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorConstFieldV2DTor3D
        = VectorConstField<ElementType, IdxRangeV2DTor3D, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorConstFieldTor3DV2D
        = VectorConstField<ElementType, IdxRangeTor3DV2D, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorConstFieldSpTor3D
        = VectorConstField<ElementType, IdxRangeSpTor3D, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorConstFieldTor3D = VectorConstField<ElementType, IdxRangeTor3D, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorConstFieldSpTor3DVpar
        = VectorConstField<ElementType, IdxRangeSpTor3DVpar, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorConstFieldTor3DVpar
        = VectorConstField<ElementType, IdxRangeTor3DVpar, VectorIndexSet<Dims...>>;

// ----- VectorFieldMem on host ---
template <class ElementType, class... Dims>
using VectorFieldMemSpV2DTor3D_host = host_t<VectorFieldMemSpV2DTor3D<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMemSpTor3DV2D_host = host_t<VectorFieldMemSpTor3DV2D<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMemV2DTor3D_host = host_t<VectorFieldMemV2DTor3D<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMemTor3DV2D_host = host_t<VectorFieldMemTor3DV2D<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMemSpTor3D_host = host_t<VectorFieldMemSpTor3D<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMemTor3D_host = host_t<VectorFieldMemTor3D<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMemSpTor3DVpar_host = host_t<VectorFieldMemSpTor3DVpar<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMemTor3DVpar_host = host_t<VectorFieldMemTor3DVpar<ElementType, Dims...>>;

// ----- VectorField on host ------
template <class ElementType, class... Dims>
using VectorFieldSpV2DTor3D_host = host_t<VectorFieldSpV2DTor3D<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldSpTor3DV2D_host = host_t<VectorFieldSpTor3DV2D<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldV2DTor3D_host = host_t<VectorFieldV2DTor3D<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldTor3DV2D_host = host_t<VectorFieldTor3DV2D<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldSpTor3D_host = host_t<VectorFieldSpTor3D<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldTor3D_host = host_t<VectorFieldTor3D<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldSpTor3DVpar_host = host_t<VectorFieldSpTor3DVpar<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldTor3DVpar_host = host_t<VectorFieldTor3DVpar<ElementType, Dims...>>;

// ----- VectorConstField on host --
template <class ElementType, class... Dims>
using VectorConstFieldSpV2DTor3D_host = host_t<VectorConstFieldSpV2DTor3D<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorConstFieldSpTor3DV2D_host = host_t<VectorConstFieldSpTor3DV2D<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorConstFieldV2DTor3D_host = host_t<VectorConstFieldV2DTor3D<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorConstFieldTor3DV2D_host = host_t<VectorConstFieldTor3DV2D<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorConstFieldSpTor3D_host = host_t<VectorConstFieldSpTor3D<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorConstFieldTor3D_host = host_t<VectorConstFieldTor3D<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorConstFieldSpTor3DVpar_host = host_t<VectorConstFieldSpTor3DVpar<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorConstFieldTor3DVpar_host = host_t<VectorConstFieldTor3DVpar<ElementType, Dims...>>;

//-----------------------------------------------------
// Define all VectorField types on doubles for each IdxRange
//-----------------------------------------------------

// ----- VectorFieldMem ------
template <class... Dims>
using DVectorFieldMemSpV2DTor3D = VectorFieldMemSpV2DTor3D<double, Dims...>;
template <class... Dims>
using DVectorFieldMemSpTor3DV2D = VectorFieldMemSpTor3DV2D<double, Dims...>;
template <class... Dims>
using DVectorFieldMemV2DTor3D = VectorFieldMemV2DTor3D<double, Dims...>;
template <class... Dims>
using DVectorFieldMemTor3DV2D = VectorFieldMemTor3DV2D<double, Dims...>;
template <class... Dims>
using DVectorFieldMemSpTor3D = VectorFieldMemSpTor3D<double, Dims...>;
template <class... Dims>
using DVectorFieldMemTor3D = VectorFieldMemTor3D<double, Dims...>;
template <class... Dims>
using DVectorFieldMemSpTor3DVpar = VectorFieldMemSpTor3DVpar<double, Dims...>;
template <class... Dims>
using DVectorFieldMemTor3DVpar = VectorFieldMemTor3DVpar<double, Dims...>;

// ----- VectorField ---------
template <class... Dims>
using DVectorFieldSpV2DTor3D = VectorFieldSpV2DTor3D<double, Dims...>;
template <class... Dims>
using DVectorFieldSpTor3DV2D = VectorFieldSpTor3DV2D<double, Dims...>;
template <class... Dims>
using DVectorFieldV2DTor3D = VectorFieldV2DTor3D<double, Dims...>;
template <class... Dims>
using DVectorFieldTor3DV2D = VectorFieldTor3DV2D<double, Dims...>;
template <class... Dims>
using DVectorFieldSpTor3D = VectorFieldSpTor3D<double, Dims...>;
template <class... Dims>
using DVectorFieldTor3D = VectorFieldTor3D<double, Dims...>;
template <class... Dims>
using DVectorFieldSpTor3DVpar = VectorFieldSpTor3DVpar<double, Dims...>;
template <class... Dims>
using DVectorFieldTor3DVpar = VectorFieldTor3DVpar<double, Dims...>;

// ----- VectorConstField ----
template <class... Dims>
using DVectorConstFieldSpV2DTor3D = VectorConstFieldSpV2DTor3D<double, Dims...>;
template <class... Dims>
using DVectorConstFieldSpTor3DV2D = VectorConstFieldSpTor3DV2D<double, Dims...>;
template <class... Dims>
using DVectorConstFieldV2DTor3D = VectorConstFieldV2DTor3D<double, Dims...>;
template <class... Dims>
using DVectorConstFieldTor3DV2D = VectorConstFieldTor3DV2D<double, Dims...>;
template <class... Dims>
using DVectorConstFieldSpTor3D = VectorConstFieldSpTor3D<double, Dims...>;
template <class... Dims>
using DVectorConstFieldTor3D = VectorConstFieldTor3D<double, Dims...>;
template <class... Dims>
using DVectorConstFieldSpTor3DVpar = VectorConstFieldSpTor3DVpar<double, Dims...>;
template <class... Dims>
using DVectorConstFieldTor3DVpar = VectorConstFieldTor3DVpar<double, Dims...>;

// ----- VectorFieldMem on host ---
template <class... Dims>
using DVectorFieldMemSpV2DTor3D_host = VectorFieldMemSpV2DTor3D_host<double, Dims...>;
template <class... Dims>
using DVectorFieldMemSpTor3DV2D_host = VectorFieldMemSpTor3DV2D_host<double, Dims...>;
template <class... Dims>
using DVectorFieldMemV2DTor3D_host = VectorFieldMemV2DTor3D_host<double, Dims...>;
template <class... Dims>
using DVectorFieldMemTor3DV2D_host = VectorFieldMemTor3DV2D_host<double, Dims...>;
template <class... Dims>
using DVectorFieldMemSpTor3D_host = VectorFieldMemSpTor3D_host<double, Dims...>;
template <class... Dims>
using DVectorFieldMemTor3D_host = VectorFieldMemTor3D_host<double, Dims...>;
template <class... Dims>
using DVectorFieldMemSpTor3DVpar_host = VectorFieldMemSpTor3DVpar_host<double, Dims...>;
template <class... Dims>
using DVectorFieldMemTor3DVpar_host = VectorFieldMemTor3DVpar_host<double, Dims...>;

// ----- VectorField on host ------
template <class... Dims>
using DVectorFieldSpV2DTor3D_host = VectorFieldSpV2DTor3D_host<double, Dims...>;
template <class... Dims>
using DVectorFieldSpTor3DV2D_host = VectorFieldSpTor3DV2D_host<double, Dims...>;
template <class... Dims>
using DVectorFieldV2DTor3D_host = VectorFieldV2DTor3D_host<double, Dims...>;
template <class... Dims>
using DVectorFieldTor3DV2D_host = VectorFieldTor3DV2D_host<double, Dims...>;
template <class... Dims>
using DVectorFieldSpTor3D_host = VectorFieldSpTor3D_host<double, Dims...>;
template <class... Dims>
using DVectorFieldTor3D_host = VectorFieldTor3D_host<double, Dims...>;
template <class... Dims>
using DVectorFieldSpTor3DVpar_host = VectorFieldSpTor3DVpar_host<double, Dims...>;
template <class... Dims>
using DVectorFieldTor3DVpar_host = VectorFieldTor3DVpar_host<double, Dims...>;

// ----- VectorConstField on host --
template <class... Dims>
using DVectorConstFieldSpV2DTor3D_host = VectorConstFieldSpV2DTor3D_host<double, Dims...>;
template <class... Dims>
using DVectorConstFieldSpTor3DV2D_host = VectorConstFieldSpTor3DV2D_host<double, Dims...>;
template <class... Dims>
using DVectorConstFieldV2DTor3D_host = VectorConstFieldV2DTor3D_host<double, Dims...>;
template <class... Dims>
using DVectorConstFieldTor3DV2D_host = VectorConstFieldTor3DV2D_host<double, Dims...>;
template <class... Dims>
using DVectorConstFieldSpTor3D_host = VectorConstFieldSpTor3D_host<double, Dims...>;
template <class... Dims>
using DVectorConstFieldTor3D_host = VectorConstFieldTor3D_host<double, Dims...>;
template <class... Dims>
using DVectorConstFieldSpTor3DVpar_host = VectorConstFieldSpTor3DVpar_host<double, Dims...>;
template <class... Dims>
using DVectorConstFieldTor3DVpar_host = VectorConstFieldTor3DVpar_host<double, Dims...>;
