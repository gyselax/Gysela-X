// SPDX-License-Identifier: MIT
#pragma once
#include <ddc/ddc.hpp>

#include "ddc_aliases.hpp"
#include "ddc_helper.hpp"
#include "geometry_tokamaxi.hpp"
#include "vector_field.hpp"
#include "vector_field_mem.hpp"

//-----------------------------------------------------
// This file is generated using
// python bin/generate_ddc_shortcuts.py geometry_tokamaxi.hpp ddc_aliases_tokamaxi.hpp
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

using IdxSpV2DTor2D = typename IdxRangeSpV2DTor2D::discrete_element_type;
using IdxSpTor2DV2D = typename IdxRangeSpTor2DV2D::discrete_element_type;
using IdxV2DTor2D = typename IdxRangeV2DTor2D::discrete_element_type;
using IdxSpMuTor2D = typename IdxRangeSpMuTor2D::discrete_element_type;
using IdxTor2DV2D = typename IdxRangeTor2DV2D::discrete_element_type;
using IdxSpTor2DVpar = typename IdxRangeSpTor2DVpar::discrete_element_type;
using IdxSpTor2DMu = typename IdxRangeSpTor2DMu::discrete_element_type;
using IdxTor2DVpar = typename IdxRangeTor2DVpar::discrete_element_type;
using IdxMuTor2D = typename IdxRangeMuTor2D::discrete_element_type;
using IdxTor2DMu = typename IdxRangeTor2DMu::discrete_element_type;
using IdxSpTor2D = typename IdxRangeSpTor2D::discrete_element_type;
using IdxTor2D = typename IdxRangeTor2D::discrete_element_type;
using IdxV2D = typename IdxRangeV2D::discrete_element_type;

//-----------------------------------------------------
// Define all IdxStep types for each IdxRange
//-----------------------------------------------------

using IdxStepSpV2DTor2D = typename IdxRangeSpV2DTor2D::discrete_vector_type;
using IdxStepSpTor2DV2D = typename IdxRangeSpTor2DV2D::discrete_vector_type;
using IdxStepV2DTor2D = typename IdxRangeV2DTor2D::discrete_vector_type;
using IdxStepSpMuTor2D = typename IdxRangeSpMuTor2D::discrete_vector_type;
using IdxStepTor2DV2D = typename IdxRangeTor2DV2D::discrete_vector_type;
using IdxStepSpTor2DVpar = typename IdxRangeSpTor2DVpar::discrete_vector_type;
using IdxStepSpTor2DMu = typename IdxRangeSpTor2DMu::discrete_vector_type;
using IdxStepTor2DVpar = typename IdxRangeTor2DVpar::discrete_vector_type;
using IdxStepMuTor2D = typename IdxRangeMuTor2D::discrete_vector_type;
using IdxStepTor2DMu = typename IdxRangeTor2DMu::discrete_vector_type;
using IdxStepSpTor2D = typename IdxRangeSpTor2D::discrete_vector_type;
using IdxStepTor2D = typename IdxRangeTor2D::discrete_vector_type;
using IdxStepV2D = typename IdxRangeV2D::discrete_vector_type;

//-----------------------------------------------------
// Define all Field types for each IdxRange
//-----------------------------------------------------

// ----- FieldMem ------
template <class ElementType>
using FieldMemSpV2DTor2D = FieldMem<ElementType, IdxRangeSpV2DTor2D>;
template <class ElementType>
using FieldMemSpTor2DV2D = FieldMem<ElementType, IdxRangeSpTor2DV2D>;
template <class ElementType>
using FieldMemV2DTor2D = FieldMem<ElementType, IdxRangeV2DTor2D>;
template <class ElementType>
using FieldMemSpMuTor2D = FieldMem<ElementType, IdxRangeSpMuTor2D>;
template <class ElementType>
using FieldMemTor2DV2D = FieldMem<ElementType, IdxRangeTor2DV2D>;
template <class ElementType>
using FieldMemSpTor2DVpar = FieldMem<ElementType, IdxRangeSpTor2DVpar>;
template <class ElementType>
using FieldMemSpTor2DMu = FieldMem<ElementType, IdxRangeSpTor2DMu>;
template <class ElementType>
using FieldMemTor2DVpar = FieldMem<ElementType, IdxRangeTor2DVpar>;
template <class ElementType>
using FieldMemMuTor2D = FieldMem<ElementType, IdxRangeMuTor2D>;
template <class ElementType>
using FieldMemTor2DMu = FieldMem<ElementType, IdxRangeTor2DMu>;
template <class ElementType>
using FieldMemSpTor2D = FieldMem<ElementType, IdxRangeSpTor2D>;
template <class ElementType>
using FieldMemTor2D = FieldMem<ElementType, IdxRangeTor2D>;
template <class ElementType>
using FieldMemV2D = FieldMem<ElementType, IdxRangeV2D>;

// ----- Field ---------
template <class ElementType>
using FieldSpV2DTor2D = Field<ElementType, IdxRangeSpV2DTor2D>;
template <class ElementType>
using FieldSpTor2DV2D = Field<ElementType, IdxRangeSpTor2DV2D>;
template <class ElementType>
using FieldV2DTor2D = Field<ElementType, IdxRangeV2DTor2D>;
template <class ElementType>
using FieldSpMuTor2D = Field<ElementType, IdxRangeSpMuTor2D>;
template <class ElementType>
using FieldTor2DV2D = Field<ElementType, IdxRangeTor2DV2D>;
template <class ElementType>
using FieldSpTor2DVpar = Field<ElementType, IdxRangeSpTor2DVpar>;
template <class ElementType>
using FieldSpTor2DMu = Field<ElementType, IdxRangeSpTor2DMu>;
template <class ElementType>
using FieldTor2DVpar = Field<ElementType, IdxRangeTor2DVpar>;
template <class ElementType>
using FieldMuTor2D = Field<ElementType, IdxRangeMuTor2D>;
template <class ElementType>
using FieldTor2DMu = Field<ElementType, IdxRangeTor2DMu>;
template <class ElementType>
using FieldSpTor2D = Field<ElementType, IdxRangeSpTor2D>;
template <class ElementType>
using FieldTor2D = Field<ElementType, IdxRangeTor2D>;
template <class ElementType>
using FieldV2D = Field<ElementType, IdxRangeV2D>;

// ----- ConstField ----
template <class ElementType>
using ConstFieldSpV2DTor2D = ConstField<ElementType, IdxRangeSpV2DTor2D>;
template <class ElementType>
using ConstFieldSpTor2DV2D = ConstField<ElementType, IdxRangeSpTor2DV2D>;
template <class ElementType>
using ConstFieldV2DTor2D = ConstField<ElementType, IdxRangeV2DTor2D>;
template <class ElementType>
using ConstFieldSpMuTor2D = ConstField<ElementType, IdxRangeSpMuTor2D>;
template <class ElementType>
using ConstFieldTor2DV2D = ConstField<ElementType, IdxRangeTor2DV2D>;
template <class ElementType>
using ConstFieldSpTor2DVpar = ConstField<ElementType, IdxRangeSpTor2DVpar>;
template <class ElementType>
using ConstFieldSpTor2DMu = ConstField<ElementType, IdxRangeSpTor2DMu>;
template <class ElementType>
using ConstFieldTor2DVpar = ConstField<ElementType, IdxRangeTor2DVpar>;
template <class ElementType>
using ConstFieldMuTor2D = ConstField<ElementType, IdxRangeMuTor2D>;
template <class ElementType>
using ConstFieldTor2DMu = ConstField<ElementType, IdxRangeTor2DMu>;
template <class ElementType>
using ConstFieldSpTor2D = ConstField<ElementType, IdxRangeSpTor2D>;
template <class ElementType>
using ConstFieldTor2D = ConstField<ElementType, IdxRangeTor2D>;
template <class ElementType>
using ConstFieldV2D = ConstField<ElementType, IdxRangeV2D>;

// ----- FieldMem on host ---
template <class ElementType>
using FieldMemSpV2DTor2D_host = host_t<FieldMemSpV2DTor2D<ElementType>>;
template <class ElementType>
using FieldMemSpTor2DV2D_host = host_t<FieldMemSpTor2DV2D<ElementType>>;
template <class ElementType>
using FieldMemV2DTor2D_host = host_t<FieldMemV2DTor2D<ElementType>>;
template <class ElementType>
using FieldMemSpMuTor2D_host = host_t<FieldMemSpMuTor2D<ElementType>>;
template <class ElementType>
using FieldMemTor2DV2D_host = host_t<FieldMemTor2DV2D<ElementType>>;
template <class ElementType>
using FieldMemSpTor2DVpar_host = host_t<FieldMemSpTor2DVpar<ElementType>>;
template <class ElementType>
using FieldMemSpTor2DMu_host = host_t<FieldMemSpTor2DMu<ElementType>>;
template <class ElementType>
using FieldMemTor2DVpar_host = host_t<FieldMemTor2DVpar<ElementType>>;
template <class ElementType>
using FieldMemMuTor2D_host = host_t<FieldMemMuTor2D<ElementType>>;
template <class ElementType>
using FieldMemTor2DMu_host = host_t<FieldMemTor2DMu<ElementType>>;
template <class ElementType>
using FieldMemSpTor2D_host = host_t<FieldMemSpTor2D<ElementType>>;
template <class ElementType>
using FieldMemTor2D_host = host_t<FieldMemTor2D<ElementType>>;
template <class ElementType>
using FieldMemV2D_host = host_t<FieldMemV2D<ElementType>>;

// ----- Field on host ------
template <class ElementType>
using FieldSpV2DTor2D_host = host_t<FieldSpV2DTor2D<ElementType>>;
template <class ElementType>
using FieldSpTor2DV2D_host = host_t<FieldSpTor2DV2D<ElementType>>;
template <class ElementType>
using FieldV2DTor2D_host = host_t<FieldV2DTor2D<ElementType>>;
template <class ElementType>
using FieldSpMuTor2D_host = host_t<FieldSpMuTor2D<ElementType>>;
template <class ElementType>
using FieldTor2DV2D_host = host_t<FieldTor2DV2D<ElementType>>;
template <class ElementType>
using FieldSpTor2DVpar_host = host_t<FieldSpTor2DVpar<ElementType>>;
template <class ElementType>
using FieldSpTor2DMu_host = host_t<FieldSpTor2DMu<ElementType>>;
template <class ElementType>
using FieldTor2DVpar_host = host_t<FieldTor2DVpar<ElementType>>;
template <class ElementType>
using FieldMuTor2D_host = host_t<FieldMuTor2D<ElementType>>;
template <class ElementType>
using FieldTor2DMu_host = host_t<FieldTor2DMu<ElementType>>;
template <class ElementType>
using FieldSpTor2D_host = host_t<FieldSpTor2D<ElementType>>;
template <class ElementType>
using FieldTor2D_host = host_t<FieldTor2D<ElementType>>;
template <class ElementType>
using FieldV2D_host = host_t<FieldV2D<ElementType>>;

// ----- ConstField on host --
template <class ElementType>
using ConstFieldSpV2DTor2D_host = host_t<ConstFieldSpV2DTor2D<ElementType>>;
template <class ElementType>
using ConstFieldSpTor2DV2D_host = host_t<ConstFieldSpTor2DV2D<ElementType>>;
template <class ElementType>
using ConstFieldV2DTor2D_host = host_t<ConstFieldV2DTor2D<ElementType>>;
template <class ElementType>
using ConstFieldSpMuTor2D_host = host_t<ConstFieldSpMuTor2D<ElementType>>;
template <class ElementType>
using ConstFieldTor2DV2D_host = host_t<ConstFieldTor2DV2D<ElementType>>;
template <class ElementType>
using ConstFieldSpTor2DVpar_host = host_t<ConstFieldSpTor2DVpar<ElementType>>;
template <class ElementType>
using ConstFieldSpTor2DMu_host = host_t<ConstFieldSpTor2DMu<ElementType>>;
template <class ElementType>
using ConstFieldTor2DVpar_host = host_t<ConstFieldTor2DVpar<ElementType>>;
template <class ElementType>
using ConstFieldMuTor2D_host = host_t<ConstFieldMuTor2D<ElementType>>;
template <class ElementType>
using ConstFieldTor2DMu_host = host_t<ConstFieldTor2DMu<ElementType>>;
template <class ElementType>
using ConstFieldSpTor2D_host = host_t<ConstFieldSpTor2D<ElementType>>;
template <class ElementType>
using ConstFieldTor2D_host = host_t<ConstFieldTor2D<ElementType>>;
template <class ElementType>
using ConstFieldV2D_host = host_t<ConstFieldV2D<ElementType>>;

//-----------------------------------------------------
// Define all Field types on doubles for each IdxRange
//-----------------------------------------------------

// ----- FieldMem ------
using DFieldMemSpV2DTor2D = FieldMemSpV2DTor2D<double>;
using DFieldMemSpTor2DV2D = FieldMemSpTor2DV2D<double>;
using DFieldMemV2DTor2D = FieldMemV2DTor2D<double>;
using DFieldMemSpMuTor2D = FieldMemSpMuTor2D<double>;
using DFieldMemTor2DV2D = FieldMemTor2DV2D<double>;
using DFieldMemSpTor2DVpar = FieldMemSpTor2DVpar<double>;
using DFieldMemSpTor2DMu = FieldMemSpTor2DMu<double>;
using DFieldMemTor2DVpar = FieldMemTor2DVpar<double>;
using DFieldMemMuTor2D = FieldMemMuTor2D<double>;
using DFieldMemTor2DMu = FieldMemTor2DMu<double>;
using DFieldMemSpTor2D = FieldMemSpTor2D<double>;
using DFieldMemTor2D = FieldMemTor2D<double>;
using DFieldMemV2D = FieldMemV2D<double>;

// ----- Field ---------
using DFieldSpV2DTor2D = FieldSpV2DTor2D<double>;
using DFieldSpTor2DV2D = FieldSpTor2DV2D<double>;
using DFieldV2DTor2D = FieldV2DTor2D<double>;
using DFieldSpMuTor2D = FieldSpMuTor2D<double>;
using DFieldTor2DV2D = FieldTor2DV2D<double>;
using DFieldSpTor2DVpar = FieldSpTor2DVpar<double>;
using DFieldSpTor2DMu = FieldSpTor2DMu<double>;
using DFieldTor2DVpar = FieldTor2DVpar<double>;
using DFieldMuTor2D = FieldMuTor2D<double>;
using DFieldTor2DMu = FieldTor2DMu<double>;
using DFieldSpTor2D = FieldSpTor2D<double>;
using DFieldTor2D = FieldTor2D<double>;
using DFieldV2D = FieldV2D<double>;

// ----- ConstField ----
using DConstFieldSpV2DTor2D = ConstFieldSpV2DTor2D<double>;
using DConstFieldSpTor2DV2D = ConstFieldSpTor2DV2D<double>;
using DConstFieldV2DTor2D = ConstFieldV2DTor2D<double>;
using DConstFieldSpMuTor2D = ConstFieldSpMuTor2D<double>;
using DConstFieldTor2DV2D = ConstFieldTor2DV2D<double>;
using DConstFieldSpTor2DVpar = ConstFieldSpTor2DVpar<double>;
using DConstFieldSpTor2DMu = ConstFieldSpTor2DMu<double>;
using DConstFieldTor2DVpar = ConstFieldTor2DVpar<double>;
using DConstFieldMuTor2D = ConstFieldMuTor2D<double>;
using DConstFieldTor2DMu = ConstFieldTor2DMu<double>;
using DConstFieldSpTor2D = ConstFieldSpTor2D<double>;
using DConstFieldTor2D = ConstFieldTor2D<double>;
using DConstFieldV2D = ConstFieldV2D<double>;

// ----- FieldMem on host ---
using DFieldMemSpV2DTor2D_host = FieldMemSpV2DTor2D_host<double>;
using DFieldMemSpTor2DV2D_host = FieldMemSpTor2DV2D_host<double>;
using DFieldMemV2DTor2D_host = FieldMemV2DTor2D_host<double>;
using DFieldMemSpMuTor2D_host = FieldMemSpMuTor2D_host<double>;
using DFieldMemTor2DV2D_host = FieldMemTor2DV2D_host<double>;
using DFieldMemSpTor2DVpar_host = FieldMemSpTor2DVpar_host<double>;
using DFieldMemSpTor2DMu_host = FieldMemSpTor2DMu_host<double>;
using DFieldMemTor2DVpar_host = FieldMemTor2DVpar_host<double>;
using DFieldMemMuTor2D_host = FieldMemMuTor2D_host<double>;
using DFieldMemTor2DMu_host = FieldMemTor2DMu_host<double>;
using DFieldMemSpTor2D_host = FieldMemSpTor2D_host<double>;
using DFieldMemTor2D_host = FieldMemTor2D_host<double>;
using DFieldMemV2D_host = FieldMemV2D_host<double>;

// ----- Field on host ------
using DFieldSpV2DTor2D_host = FieldSpV2DTor2D_host<double>;
using DFieldSpTor2DV2D_host = FieldSpTor2DV2D_host<double>;
using DFieldV2DTor2D_host = FieldV2DTor2D_host<double>;
using DFieldSpMuTor2D_host = FieldSpMuTor2D_host<double>;
using DFieldTor2DV2D_host = FieldTor2DV2D_host<double>;
using DFieldSpTor2DVpar_host = FieldSpTor2DVpar_host<double>;
using DFieldSpTor2DMu_host = FieldSpTor2DMu_host<double>;
using DFieldTor2DVpar_host = FieldTor2DVpar_host<double>;
using DFieldMuTor2D_host = FieldMuTor2D_host<double>;
using DFieldTor2DMu_host = FieldTor2DMu_host<double>;
using DFieldSpTor2D_host = FieldSpTor2D_host<double>;
using DFieldTor2D_host = FieldTor2D_host<double>;
using DFieldV2D_host = FieldV2D_host<double>;

// ----- ConstField on host --
using DConstFieldSpV2DTor2D_host = ConstFieldSpV2DTor2D_host<double>;
using DConstFieldSpTor2DV2D_host = ConstFieldSpTor2DV2D_host<double>;
using DConstFieldV2DTor2D_host = ConstFieldV2DTor2D_host<double>;
using DConstFieldSpMuTor2D_host = ConstFieldSpMuTor2D_host<double>;
using DConstFieldTor2DV2D_host = ConstFieldTor2DV2D_host<double>;
using DConstFieldSpTor2DVpar_host = ConstFieldSpTor2DVpar_host<double>;
using DConstFieldSpTor2DMu_host = ConstFieldSpTor2DMu_host<double>;
using DConstFieldTor2DVpar_host = ConstFieldTor2DVpar_host<double>;
using DConstFieldMuTor2D_host = ConstFieldMuTor2D_host<double>;
using DConstFieldTor2DMu_host = ConstFieldTor2DMu_host<double>;
using DConstFieldSpTor2D_host = ConstFieldSpTor2D_host<double>;
using DConstFieldTor2D_host = ConstFieldTor2D_host<double>;
using DConstFieldV2D_host = ConstFieldV2D_host<double>;

//-----------------------------------------------------
// Define all VectorField types for each IdxRange
//-----------------------------------------------------

// ----- VectorFieldMem ------
template <class ElementType, class... Dims>
using VectorFieldMemSpV2DTor2D
        = VectorFieldMem<ElementType, IdxRangeSpV2DTor2D, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMemSpTor2DV2D
        = VectorFieldMem<ElementType, IdxRangeSpTor2DV2D, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMemV2DTor2D
        = VectorFieldMem<ElementType, IdxRangeV2DTor2D, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMemSpMuTor2D
        = VectorFieldMem<ElementType, IdxRangeSpMuTor2D, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMemTor2DV2D
        = VectorFieldMem<ElementType, IdxRangeTor2DV2D, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMemSpTor2DVpar
        = VectorFieldMem<ElementType, IdxRangeSpTor2DVpar, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMemSpTor2DMu
        = VectorFieldMem<ElementType, IdxRangeSpTor2DMu, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMemTor2DVpar
        = VectorFieldMem<ElementType, IdxRangeTor2DVpar, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMemMuTor2D = VectorFieldMem<ElementType, IdxRangeMuTor2D, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMemTor2DMu = VectorFieldMem<ElementType, IdxRangeTor2DMu, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMemSpTor2D = VectorFieldMem<ElementType, IdxRangeSpTor2D, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMemTor2D = VectorFieldMem<ElementType, IdxRangeTor2D, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMemV2D = VectorFieldMem<ElementType, IdxRangeV2D, VectorIndexSet<Dims...>>;

// ----- VectorField ---------
template <class ElementType, class... Dims>
using VectorFieldSpV2DTor2D = VectorField<ElementType, IdxRangeSpV2DTor2D, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldSpTor2DV2D = VectorField<ElementType, IdxRangeSpTor2DV2D, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldV2DTor2D = VectorField<ElementType, IdxRangeV2DTor2D, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldSpMuTor2D = VectorField<ElementType, IdxRangeSpMuTor2D, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldTor2DV2D = VectorField<ElementType, IdxRangeTor2DV2D, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldSpTor2DVpar
        = VectorField<ElementType, IdxRangeSpTor2DVpar, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldSpTor2DMu = VectorField<ElementType, IdxRangeSpTor2DMu, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldTor2DVpar = VectorField<ElementType, IdxRangeTor2DVpar, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMuTor2D = VectorField<ElementType, IdxRangeMuTor2D, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldTor2DMu = VectorField<ElementType, IdxRangeTor2DMu, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldSpTor2D = VectorField<ElementType, IdxRangeSpTor2D, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldTor2D = VectorField<ElementType, IdxRangeTor2D, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldV2D = VectorField<ElementType, IdxRangeV2D, VectorIndexSet<Dims...>>;

// ----- VectorConstField ----
template <class ElementType, class... Dims>
using VectorConstFieldSpV2DTor2D
        = VectorConstField<ElementType, IdxRangeSpV2DTor2D, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorConstFieldSpTor2DV2D
        = VectorConstField<ElementType, IdxRangeSpTor2DV2D, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorConstFieldV2DTor2D
        = VectorConstField<ElementType, IdxRangeV2DTor2D, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorConstFieldSpMuTor2D
        = VectorConstField<ElementType, IdxRangeSpMuTor2D, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorConstFieldTor2DV2D
        = VectorConstField<ElementType, IdxRangeTor2DV2D, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorConstFieldSpTor2DVpar
        = VectorConstField<ElementType, IdxRangeSpTor2DVpar, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorConstFieldSpTor2DMu
        = VectorConstField<ElementType, IdxRangeSpTor2DMu, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorConstFieldTor2DVpar
        = VectorConstField<ElementType, IdxRangeTor2DVpar, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorConstFieldMuTor2D
        = VectorConstField<ElementType, IdxRangeMuTor2D, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorConstFieldTor2DMu
        = VectorConstField<ElementType, IdxRangeTor2DMu, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorConstFieldSpTor2D
        = VectorConstField<ElementType, IdxRangeSpTor2D, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorConstFieldTor2D = VectorConstField<ElementType, IdxRangeTor2D, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorConstFieldV2D = VectorConstField<ElementType, IdxRangeV2D, VectorIndexSet<Dims...>>;

// ----- VectorFieldMem on host ---
template <class ElementType, class... Dims>
using VectorFieldMemSpV2DTor2D_host = host_t<VectorFieldMemSpV2DTor2D<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMemSpTor2DV2D_host = host_t<VectorFieldMemSpTor2DV2D<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMemV2DTor2D_host = host_t<VectorFieldMemV2DTor2D<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMemSpMuTor2D_host = host_t<VectorFieldMemSpMuTor2D<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMemTor2DV2D_host = host_t<VectorFieldMemTor2DV2D<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMemSpTor2DVpar_host = host_t<VectorFieldMemSpTor2DVpar<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMemSpTor2DMu_host = host_t<VectorFieldMemSpTor2DMu<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMemTor2DVpar_host = host_t<VectorFieldMemTor2DVpar<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMemMuTor2D_host = host_t<VectorFieldMemMuTor2D<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMemTor2DMu_host = host_t<VectorFieldMemTor2DMu<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMemSpTor2D_host = host_t<VectorFieldMemSpTor2D<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMemTor2D_host = host_t<VectorFieldMemTor2D<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMemV2D_host = host_t<VectorFieldMemV2D<ElementType, Dims...>>;

// ----- VectorField on host ------
template <class ElementType, class... Dims>
using VectorFieldSpV2DTor2D_host = host_t<VectorFieldSpV2DTor2D<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldSpTor2DV2D_host = host_t<VectorFieldSpTor2DV2D<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldV2DTor2D_host = host_t<VectorFieldV2DTor2D<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldSpMuTor2D_host = host_t<VectorFieldSpMuTor2D<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldTor2DV2D_host = host_t<VectorFieldTor2DV2D<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldSpTor2DVpar_host = host_t<VectorFieldSpTor2DVpar<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldSpTor2DMu_host = host_t<VectorFieldSpTor2DMu<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldTor2DVpar_host = host_t<VectorFieldTor2DVpar<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMuTor2D_host = host_t<VectorFieldMuTor2D<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldTor2DMu_host = host_t<VectorFieldTor2DMu<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldSpTor2D_host = host_t<VectorFieldSpTor2D<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldTor2D_host = host_t<VectorFieldTor2D<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldV2D_host = host_t<VectorFieldV2D<ElementType, Dims...>>;

// ----- VectorConstField on host --
template <class ElementType, class... Dims>
using VectorConstFieldSpV2DTor2D_host = host_t<VectorConstFieldSpV2DTor2D<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorConstFieldSpTor2DV2D_host = host_t<VectorConstFieldSpTor2DV2D<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorConstFieldV2DTor2D_host = host_t<VectorConstFieldV2DTor2D<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorConstFieldSpMuTor2D_host = host_t<VectorConstFieldSpMuTor2D<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorConstFieldTor2DV2D_host = host_t<VectorConstFieldTor2DV2D<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorConstFieldSpTor2DVpar_host = host_t<VectorConstFieldSpTor2DVpar<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorConstFieldSpTor2DMu_host = host_t<VectorConstFieldSpTor2DMu<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorConstFieldTor2DVpar_host = host_t<VectorConstFieldTor2DVpar<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorConstFieldMuTor2D_host = host_t<VectorConstFieldMuTor2D<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorConstFieldTor2DMu_host = host_t<VectorConstFieldTor2DMu<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorConstFieldSpTor2D_host = host_t<VectorConstFieldSpTor2D<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorConstFieldTor2D_host = host_t<VectorConstFieldTor2D<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorConstFieldV2D_host = host_t<VectorConstFieldV2D<ElementType, Dims...>>;

//-----------------------------------------------------
// Define all VectorField types on doubles for each IdxRange
//-----------------------------------------------------

// ----- VectorFieldMem ------
template <class... Dims>
using DVectorFieldMemSpV2DTor2D = VectorFieldMemSpV2DTor2D<double, Dims...>;
template <class... Dims>
using DVectorFieldMemSpTor2DV2D = VectorFieldMemSpTor2DV2D<double, Dims...>;
template <class... Dims>
using DVectorFieldMemV2DTor2D = VectorFieldMemV2DTor2D<double, Dims...>;
template <class... Dims>
using DVectorFieldMemSpMuTor2D = VectorFieldMemSpMuTor2D<double, Dims...>;
template <class... Dims>
using DVectorFieldMemTor2DV2D = VectorFieldMemTor2DV2D<double, Dims...>;
template <class... Dims>
using DVectorFieldMemSpTor2DVpar = VectorFieldMemSpTor2DVpar<double, Dims...>;
template <class... Dims>
using DVectorFieldMemSpTor2DMu = VectorFieldMemSpTor2DMu<double, Dims...>;
template <class... Dims>
using DVectorFieldMemTor2DVpar = VectorFieldMemTor2DVpar<double, Dims...>;
template <class... Dims>
using DVectorFieldMemMuTor2D = VectorFieldMemMuTor2D<double, Dims...>;
template <class... Dims>
using DVectorFieldMemTor2DMu = VectorFieldMemTor2DMu<double, Dims...>;
template <class... Dims>
using DVectorFieldMemSpTor2D = VectorFieldMemSpTor2D<double, Dims...>;
template <class... Dims>
using DVectorFieldMemTor2D = VectorFieldMemTor2D<double, Dims...>;
template <class... Dims>
using DVectorFieldMemV2D = VectorFieldMemV2D<double, Dims...>;

// ----- VectorField ---------
template <class... Dims>
using DVectorFieldSpV2DTor2D = VectorFieldSpV2DTor2D<double, Dims...>;
template <class... Dims>
using DVectorFieldSpTor2DV2D = VectorFieldSpTor2DV2D<double, Dims...>;
template <class... Dims>
using DVectorFieldV2DTor2D = VectorFieldV2DTor2D<double, Dims...>;
template <class... Dims>
using DVectorFieldSpMuTor2D = VectorFieldSpMuTor2D<double, Dims...>;
template <class... Dims>
using DVectorFieldTor2DV2D = VectorFieldTor2DV2D<double, Dims...>;
template <class... Dims>
using DVectorFieldSpTor2DVpar = VectorFieldSpTor2DVpar<double, Dims...>;
template <class... Dims>
using DVectorFieldSpTor2DMu = VectorFieldSpTor2DMu<double, Dims...>;
template <class... Dims>
using DVectorFieldTor2DVpar = VectorFieldTor2DVpar<double, Dims...>;
template <class... Dims>
using DVectorFieldMuTor2D = VectorFieldMuTor2D<double, Dims...>;
template <class... Dims>
using DVectorFieldTor2DMu = VectorFieldTor2DMu<double, Dims...>;
template <class... Dims>
using DVectorFieldSpTor2D = VectorFieldSpTor2D<double, Dims...>;
template <class... Dims>
using DVectorFieldTor2D = VectorFieldTor2D<double, Dims...>;
template <class... Dims>
using DVectorFieldV2D = VectorFieldV2D<double, Dims...>;

// ----- VectorConstField ----
template <class... Dims>
using DVectorConstFieldSpV2DTor2D = VectorConstFieldSpV2DTor2D<double, Dims...>;
template <class... Dims>
using DVectorConstFieldSpTor2DV2D = VectorConstFieldSpTor2DV2D<double, Dims...>;
template <class... Dims>
using DVectorConstFieldV2DTor2D = VectorConstFieldV2DTor2D<double, Dims...>;
template <class... Dims>
using DVectorConstFieldSpMuTor2D = VectorConstFieldSpMuTor2D<double, Dims...>;
template <class... Dims>
using DVectorConstFieldTor2DV2D = VectorConstFieldTor2DV2D<double, Dims...>;
template <class... Dims>
using DVectorConstFieldSpTor2DVpar = VectorConstFieldSpTor2DVpar<double, Dims...>;
template <class... Dims>
using DVectorConstFieldSpTor2DMu = VectorConstFieldSpTor2DMu<double, Dims...>;
template <class... Dims>
using DVectorConstFieldTor2DVpar = VectorConstFieldTor2DVpar<double, Dims...>;
template <class... Dims>
using DVectorConstFieldMuTor2D = VectorConstFieldMuTor2D<double, Dims...>;
template <class... Dims>
using DVectorConstFieldTor2DMu = VectorConstFieldTor2DMu<double, Dims...>;
template <class... Dims>
using DVectorConstFieldSpTor2D = VectorConstFieldSpTor2D<double, Dims...>;
template <class... Dims>
using DVectorConstFieldTor2D = VectorConstFieldTor2D<double, Dims...>;
template <class... Dims>
using DVectorConstFieldV2D = VectorConstFieldV2D<double, Dims...>;

// ----- VectorFieldMem on host ---
template <class... Dims>
using DVectorFieldMemSpV2DTor2D_host = VectorFieldMemSpV2DTor2D_host<double, Dims...>;
template <class... Dims>
using DVectorFieldMemSpTor2DV2D_host = VectorFieldMemSpTor2DV2D_host<double, Dims...>;
template <class... Dims>
using DVectorFieldMemV2DTor2D_host = VectorFieldMemV2DTor2D_host<double, Dims...>;
template <class... Dims>
using DVectorFieldMemSpMuTor2D_host = VectorFieldMemSpMuTor2D_host<double, Dims...>;
template <class... Dims>
using DVectorFieldMemTor2DV2D_host = VectorFieldMemTor2DV2D_host<double, Dims...>;
template <class... Dims>
using DVectorFieldMemSpTor2DVpar_host = VectorFieldMemSpTor2DVpar_host<double, Dims...>;
template <class... Dims>
using DVectorFieldMemSpTor2DMu_host = VectorFieldMemSpTor2DMu_host<double, Dims...>;
template <class... Dims>
using DVectorFieldMemTor2DVpar_host = VectorFieldMemTor2DVpar_host<double, Dims...>;
template <class... Dims>
using DVectorFieldMemMuTor2D_host = VectorFieldMemMuTor2D_host<double, Dims...>;
template <class... Dims>
using DVectorFieldMemTor2DMu_host = VectorFieldMemTor2DMu_host<double, Dims...>;
template <class... Dims>
using DVectorFieldMemSpTor2D_host = VectorFieldMemSpTor2D_host<double, Dims...>;
template <class... Dims>
using DVectorFieldMemTor2D_host = VectorFieldMemTor2D_host<double, Dims...>;
template <class... Dims>
using DVectorFieldMemV2D_host = VectorFieldMemV2D_host<double, Dims...>;

// ----- VectorField on host ------
template <class... Dims>
using DVectorFieldSpV2DTor2D_host = VectorFieldSpV2DTor2D_host<double, Dims...>;
template <class... Dims>
using DVectorFieldSpTor2DV2D_host = VectorFieldSpTor2DV2D_host<double, Dims...>;
template <class... Dims>
using DVectorFieldV2DTor2D_host = VectorFieldV2DTor2D_host<double, Dims...>;
template <class... Dims>
using DVectorFieldSpMuTor2D_host = VectorFieldSpMuTor2D_host<double, Dims...>;
template <class... Dims>
using DVectorFieldTor2DV2D_host = VectorFieldTor2DV2D_host<double, Dims...>;
template <class... Dims>
using DVectorFieldSpTor2DVpar_host = VectorFieldSpTor2DVpar_host<double, Dims...>;
template <class... Dims>
using DVectorFieldSpTor2DMu_host = VectorFieldSpTor2DMu_host<double, Dims...>;
template <class... Dims>
using DVectorFieldTor2DVpar_host = VectorFieldTor2DVpar_host<double, Dims...>;
template <class... Dims>
using DVectorFieldMuTor2D_host = VectorFieldMuTor2D_host<double, Dims...>;
template <class... Dims>
using DVectorFieldTor2DMu_host = VectorFieldTor2DMu_host<double, Dims...>;
template <class... Dims>
using DVectorFieldSpTor2D_host = VectorFieldSpTor2D_host<double, Dims...>;
template <class... Dims>
using DVectorFieldTor2D_host = VectorFieldTor2D_host<double, Dims...>;
template <class... Dims>
using DVectorFieldV2D_host = VectorFieldV2D_host<double, Dims...>;

// ----- VectorConstField on host --
template <class... Dims>
using DVectorConstFieldSpV2DTor2D_host = VectorConstFieldSpV2DTor2D_host<double, Dims...>;
template <class... Dims>
using DVectorConstFieldSpTor2DV2D_host = VectorConstFieldSpTor2DV2D_host<double, Dims...>;
template <class... Dims>
using DVectorConstFieldV2DTor2D_host = VectorConstFieldV2DTor2D_host<double, Dims...>;
template <class... Dims>
using DVectorConstFieldSpMuTor2D_host = VectorConstFieldSpMuTor2D_host<double, Dims...>;
template <class... Dims>
using DVectorConstFieldTor2DV2D_host = VectorConstFieldTor2DV2D_host<double, Dims...>;
template <class... Dims>
using DVectorConstFieldSpTor2DVpar_host = VectorConstFieldSpTor2DVpar_host<double, Dims...>;
template <class... Dims>
using DVectorConstFieldSpTor2DMu_host = VectorConstFieldSpTor2DMu_host<double, Dims...>;
template <class... Dims>
using DVectorConstFieldTor2DVpar_host = VectorConstFieldTor2DVpar_host<double, Dims...>;
template <class... Dims>
using DVectorConstFieldMuTor2D_host = VectorConstFieldMuTor2D_host<double, Dims...>;
template <class... Dims>
using DVectorConstFieldTor2DMu_host = VectorConstFieldTor2DMu_host<double, Dims...>;
template <class... Dims>
using DVectorConstFieldSpTor2D_host = VectorConstFieldSpTor2D_host<double, Dims...>;
template <class... Dims>
using DVectorConstFieldTor2D_host = VectorConstFieldTor2D_host<double, Dims...>;
template <class... Dims>
using DVectorConstFieldV2D_host = VectorConstFieldV2D_host<double, Dims...>;
