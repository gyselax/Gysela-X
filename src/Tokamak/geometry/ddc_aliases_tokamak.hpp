// SPDX-License-Identifier: MIT
#pragma once
#include <ddc/ddc.hpp>

#include "ddc_aliases.hpp"
#include "ddc_helper.hpp"
#include "geometry_tokamak.hpp"
#include "vector_field.hpp"
#include "vector_field_mem.hpp"

//-----------------------------------------------------
// This file is generated using
// python bin/generate_ddc_shortcuts.py geometry_tokamak.hpp ddc_aliases_tokamak.hpp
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

using IdxSpTor3DV2D = typename IdxRangeSpTor3DV2D::discrete_element_type;
using IdxSpV2DTor3D = typename IdxRangeSpV2DTor3D::discrete_element_type;
using IdxV2DTor3D = typename IdxRangeV2DTor3D::discrete_element_type;
using IdxSpMuTor3D = typename IdxRangeSpMuTor3D::discrete_element_type;
using IdxTor3DV2D = typename IdxRangeTor3DV2D::discrete_element_type;
using IdxSpTor3DVpar = typename IdxRangeSpTor3DVpar::discrete_element_type;
using IdxSpTor3DMu = typename IdxRangeSpTor3DMu::discrete_element_type;
using IdxTor3DVpar = typename IdxRangeTor3DVpar::discrete_element_type;
using IdxMuTor3D = typename IdxRangeMuTor3D::discrete_element_type;
using IdxTor3DMu = typename IdxRangeTor3DMu::discrete_element_type;
using IdxSpTor3D = typename IdxRangeSpTor3D::discrete_element_type;
using IdxTor3D = typename IdxRangeTor3D::discrete_element_type;
using IdxTor2D = typename IdxRangeTor2D::discrete_element_type;
using IdxV2D = typename IdxRangeV2D::discrete_element_type;

//-----------------------------------------------------
// Define all IdxStep types for each IdxRange
//-----------------------------------------------------

using IdxStepSpTor3DV2D = typename IdxRangeSpTor3DV2D::discrete_vector_type;
using IdxStepSpV2DTor3D = typename IdxRangeSpV2DTor3D::discrete_vector_type;
using IdxStepV2DTor3D = typename IdxRangeV2DTor3D::discrete_vector_type;
using IdxStepSpMuTor3D = typename IdxRangeSpMuTor3D::discrete_vector_type;
using IdxStepTor3DV2D = typename IdxRangeTor3DV2D::discrete_vector_type;
using IdxStepSpTor3DVpar = typename IdxRangeSpTor3DVpar::discrete_vector_type;
using IdxStepSpTor3DMu = typename IdxRangeSpTor3DMu::discrete_vector_type;
using IdxStepTor3DVpar = typename IdxRangeTor3DVpar::discrete_vector_type;
using IdxStepMuTor3D = typename IdxRangeMuTor3D::discrete_vector_type;
using IdxStepTor3DMu = typename IdxRangeTor3DMu::discrete_vector_type;
using IdxStepSpTor3D = typename IdxRangeSpTor3D::discrete_vector_type;
using IdxStepTor3D = typename IdxRangeTor3D::discrete_vector_type;
using IdxStepTor2D = typename IdxRangeTor2D::discrete_vector_type;
using IdxStepV2D = typename IdxRangeV2D::discrete_vector_type;

//-----------------------------------------------------
// Define all Field types for each IdxRange
//-----------------------------------------------------

// ----- FieldMem ------
template <class ElementType>
using FieldMemSpTor3DV2D = FieldMem<ElementType, IdxRangeSpTor3DV2D>;
template <class ElementType>
using FieldMemSpV2DTor3D = FieldMem<ElementType, IdxRangeSpV2DTor3D>;
template <class ElementType>
using FieldMemV2DTor3D = FieldMem<ElementType, IdxRangeV2DTor3D>;
template <class ElementType>
using FieldMemSpMuTor3D = FieldMem<ElementType, IdxRangeSpMuTor3D>;
template <class ElementType>
using FieldMemTor3DV2D = FieldMem<ElementType, IdxRangeTor3DV2D>;
template <class ElementType>
using FieldMemSpTor3DVpar = FieldMem<ElementType, IdxRangeSpTor3DVpar>;
template <class ElementType>
using FieldMemSpTor3DMu = FieldMem<ElementType, IdxRangeSpTor3DMu>;
template <class ElementType>
using FieldMemTor3DVpar = FieldMem<ElementType, IdxRangeTor3DVpar>;
template <class ElementType>
using FieldMemMuTor3D = FieldMem<ElementType, IdxRangeMuTor3D>;
template <class ElementType>
using FieldMemTor3DMu = FieldMem<ElementType, IdxRangeTor3DMu>;
template <class ElementType>
using FieldMemSpTor3D = FieldMem<ElementType, IdxRangeSpTor3D>;
template <class ElementType>
using FieldMemTor3D = FieldMem<ElementType, IdxRangeTor3D>;
template <class ElementType>
using FieldMemTor2D = FieldMem<ElementType, IdxRangeTor2D>;
template <class ElementType>
using FieldMemV2D = FieldMem<ElementType, IdxRangeV2D>;

// ----- Field ---------
template <class ElementType>
using FieldSpTor3DV2D = Field<ElementType, IdxRangeSpTor3DV2D>;
template <class ElementType>
using FieldSpV2DTor3D = Field<ElementType, IdxRangeSpV2DTor3D>;
template <class ElementType>
using FieldV2DTor3D = Field<ElementType, IdxRangeV2DTor3D>;
template <class ElementType>
using FieldSpMuTor3D = Field<ElementType, IdxRangeSpMuTor3D>;
template <class ElementType>
using FieldTor3DV2D = Field<ElementType, IdxRangeTor3DV2D>;
template <class ElementType>
using FieldSpTor3DVpar = Field<ElementType, IdxRangeSpTor3DVpar>;
template <class ElementType>
using FieldSpTor3DMu = Field<ElementType, IdxRangeSpTor3DMu>;
template <class ElementType>
using FieldTor3DVpar = Field<ElementType, IdxRangeTor3DVpar>;
template <class ElementType>
using FieldMuTor3D = Field<ElementType, IdxRangeMuTor3D>;
template <class ElementType>
using FieldTor3DMu = Field<ElementType, IdxRangeTor3DMu>;
template <class ElementType>
using FieldSpTor3D = Field<ElementType, IdxRangeSpTor3D>;
template <class ElementType>
using FieldTor3D = Field<ElementType, IdxRangeTor3D>;
template <class ElementType>
using FieldTor2D = Field<ElementType, IdxRangeTor2D>;
template <class ElementType>
using FieldV2D = Field<ElementType, IdxRangeV2D>;

// ----- ConstField ----
template <class ElementType>
using ConstFieldSpTor3DV2D = ConstField<ElementType, IdxRangeSpTor3DV2D>;
template <class ElementType>
using ConstFieldSpV2DTor3D = ConstField<ElementType, IdxRangeSpV2DTor3D>;
template <class ElementType>
using ConstFieldV2DTor3D = ConstField<ElementType, IdxRangeV2DTor3D>;
template <class ElementType>
using ConstFieldSpMuTor3D = ConstField<ElementType, IdxRangeSpMuTor3D>;
template <class ElementType>
using ConstFieldTor3DV2D = ConstField<ElementType, IdxRangeTor3DV2D>;
template <class ElementType>
using ConstFieldSpTor3DVpar = ConstField<ElementType, IdxRangeSpTor3DVpar>;
template <class ElementType>
using ConstFieldSpTor3DMu = ConstField<ElementType, IdxRangeSpTor3DMu>;
template <class ElementType>
using ConstFieldTor3DVpar = ConstField<ElementType, IdxRangeTor3DVpar>;
template <class ElementType>
using ConstFieldMuTor3D = ConstField<ElementType, IdxRangeMuTor3D>;
template <class ElementType>
using ConstFieldTor3DMu = ConstField<ElementType, IdxRangeTor3DMu>;
template <class ElementType>
using ConstFieldSpTor3D = ConstField<ElementType, IdxRangeSpTor3D>;
template <class ElementType>
using ConstFieldTor3D = ConstField<ElementType, IdxRangeTor3D>;
template <class ElementType>
using ConstFieldTor2D = ConstField<ElementType, IdxRangeTor2D>;
template <class ElementType>
using ConstFieldV2D = ConstField<ElementType, IdxRangeV2D>;

// ----- FieldMem on host ---
template <class ElementType>
using FieldMemSpTor3DV2D_host = host_t<FieldMemSpTor3DV2D<ElementType>>;
template <class ElementType>
using FieldMemSpV2DTor3D_host = host_t<FieldMemSpV2DTor3D<ElementType>>;
template <class ElementType>
using FieldMemV2DTor3D_host = host_t<FieldMemV2DTor3D<ElementType>>;
template <class ElementType>
using FieldMemSpMuTor3D_host = host_t<FieldMemSpMuTor3D<ElementType>>;
template <class ElementType>
using FieldMemTor3DV2D_host = host_t<FieldMemTor3DV2D<ElementType>>;
template <class ElementType>
using FieldMemSpTor3DVpar_host = host_t<FieldMemSpTor3DVpar<ElementType>>;
template <class ElementType>
using FieldMemSpTor3DMu_host = host_t<FieldMemSpTor3DMu<ElementType>>;
template <class ElementType>
using FieldMemTor3DVpar_host = host_t<FieldMemTor3DVpar<ElementType>>;
template <class ElementType>
using FieldMemMuTor3D_host = host_t<FieldMemMuTor3D<ElementType>>;
template <class ElementType>
using FieldMemTor3DMu_host = host_t<FieldMemTor3DMu<ElementType>>;
template <class ElementType>
using FieldMemSpTor3D_host = host_t<FieldMemSpTor3D<ElementType>>;
template <class ElementType>
using FieldMemTor3D_host = host_t<FieldMemTor3D<ElementType>>;
template <class ElementType>
using FieldMemTor2D_host = host_t<FieldMemTor2D<ElementType>>;
template <class ElementType>
using FieldMemV2D_host = host_t<FieldMemV2D<ElementType>>;

// ----- Field on host ------
template <class ElementType>
using FieldSpTor3DV2D_host = host_t<FieldSpTor3DV2D<ElementType>>;
template <class ElementType>
using FieldSpV2DTor3D_host = host_t<FieldSpV2DTor3D<ElementType>>;
template <class ElementType>
using FieldV2DTor3D_host = host_t<FieldV2DTor3D<ElementType>>;
template <class ElementType>
using FieldSpMuTor3D_host = host_t<FieldSpMuTor3D<ElementType>>;
template <class ElementType>
using FieldTor3DV2D_host = host_t<FieldTor3DV2D<ElementType>>;
template <class ElementType>
using FieldSpTor3DVpar_host = host_t<FieldSpTor3DVpar<ElementType>>;
template <class ElementType>
using FieldSpTor3DMu_host = host_t<FieldSpTor3DMu<ElementType>>;
template <class ElementType>
using FieldTor3DVpar_host = host_t<FieldTor3DVpar<ElementType>>;
template <class ElementType>
using FieldMuTor3D_host = host_t<FieldMuTor3D<ElementType>>;
template <class ElementType>
using FieldTor3DMu_host = host_t<FieldTor3DMu<ElementType>>;
template <class ElementType>
using FieldSpTor3D_host = host_t<FieldSpTor3D<ElementType>>;
template <class ElementType>
using FieldTor3D_host = host_t<FieldTor3D<ElementType>>;
template <class ElementType>
using FieldTor2D_host = host_t<FieldTor2D<ElementType>>;
template <class ElementType>
using FieldV2D_host = host_t<FieldV2D<ElementType>>;

// ----- ConstField on host --
template <class ElementType>
using ConstFieldSpTor3DV2D_host = host_t<ConstFieldSpTor3DV2D<ElementType>>;
template <class ElementType>
using ConstFieldSpV2DTor3D_host = host_t<ConstFieldSpV2DTor3D<ElementType>>;
template <class ElementType>
using ConstFieldV2DTor3D_host = host_t<ConstFieldV2DTor3D<ElementType>>;
template <class ElementType>
using ConstFieldSpMuTor3D_host = host_t<ConstFieldSpMuTor3D<ElementType>>;
template <class ElementType>
using ConstFieldTor3DV2D_host = host_t<ConstFieldTor3DV2D<ElementType>>;
template <class ElementType>
using ConstFieldSpTor3DVpar_host = host_t<ConstFieldSpTor3DVpar<ElementType>>;
template <class ElementType>
using ConstFieldSpTor3DMu_host = host_t<ConstFieldSpTor3DMu<ElementType>>;
template <class ElementType>
using ConstFieldTor3DVpar_host = host_t<ConstFieldTor3DVpar<ElementType>>;
template <class ElementType>
using ConstFieldMuTor3D_host = host_t<ConstFieldMuTor3D<ElementType>>;
template <class ElementType>
using ConstFieldTor3DMu_host = host_t<ConstFieldTor3DMu<ElementType>>;
template <class ElementType>
using ConstFieldSpTor3D_host = host_t<ConstFieldSpTor3D<ElementType>>;
template <class ElementType>
using ConstFieldTor3D_host = host_t<ConstFieldTor3D<ElementType>>;
template <class ElementType>
using ConstFieldTor2D_host = host_t<ConstFieldTor2D<ElementType>>;
template <class ElementType>
using ConstFieldV2D_host = host_t<ConstFieldV2D<ElementType>>;

//-----------------------------------------------------
// Define all Field types on doubles for each IdxRange
//-----------------------------------------------------

// ----- FieldMem ------
using DFieldMemSpTor3DV2D = FieldMemSpTor3DV2D<double>;
using DFieldMemSpV2DTor3D = FieldMemSpV2DTor3D<double>;
using DFieldMemV2DTor3D = FieldMemV2DTor3D<double>;
using DFieldMemSpMuTor3D = FieldMemSpMuTor3D<double>;
using DFieldMemTor3DV2D = FieldMemTor3DV2D<double>;
using DFieldMemSpTor3DVpar = FieldMemSpTor3DVpar<double>;
using DFieldMemSpTor3DMu = FieldMemSpTor3DMu<double>;
using DFieldMemTor3DVpar = FieldMemTor3DVpar<double>;
using DFieldMemMuTor3D = FieldMemMuTor3D<double>;
using DFieldMemTor3DMu = FieldMemTor3DMu<double>;
using DFieldMemSpTor3D = FieldMemSpTor3D<double>;
using DFieldMemTor3D = FieldMemTor3D<double>;
using DFieldMemTor2D = FieldMemTor2D<double>;
using DFieldMemV2D = FieldMemV2D<double>;

// ----- Field ---------
using DFieldSpTor3DV2D = FieldSpTor3DV2D<double>;
using DFieldSpV2DTor3D = FieldSpV2DTor3D<double>;
using DFieldV2DTor3D = FieldV2DTor3D<double>;
using DFieldSpMuTor3D = FieldSpMuTor3D<double>;
using DFieldTor3DV2D = FieldTor3DV2D<double>;
using DFieldSpTor3DVpar = FieldSpTor3DVpar<double>;
using DFieldSpTor3DMu = FieldSpTor3DMu<double>;
using DFieldTor3DVpar = FieldTor3DVpar<double>;
using DFieldMuTor3D = FieldMuTor3D<double>;
using DFieldTor3DMu = FieldTor3DMu<double>;
using DFieldSpTor3D = FieldSpTor3D<double>;
using DFieldTor3D = FieldTor3D<double>;
using DFieldTor2D = FieldTor2D<double>;
using DFieldV2D = FieldV2D<double>;

// ----- ConstField ----
using DConstFieldSpTor3DV2D = ConstFieldSpTor3DV2D<double>;
using DConstFieldSpV2DTor3D = ConstFieldSpV2DTor3D<double>;
using DConstFieldV2DTor3D = ConstFieldV2DTor3D<double>;
using DConstFieldSpMuTor3D = ConstFieldSpMuTor3D<double>;
using DConstFieldTor3DV2D = ConstFieldTor3DV2D<double>;
using DConstFieldSpTor3DVpar = ConstFieldSpTor3DVpar<double>;
using DConstFieldSpTor3DMu = ConstFieldSpTor3DMu<double>;
using DConstFieldTor3DVpar = ConstFieldTor3DVpar<double>;
using DConstFieldMuTor3D = ConstFieldMuTor3D<double>;
using DConstFieldTor3DMu = ConstFieldTor3DMu<double>;
using DConstFieldSpTor3D = ConstFieldSpTor3D<double>;
using DConstFieldTor3D = ConstFieldTor3D<double>;
using DConstFieldTor2D = ConstFieldTor2D<double>;
using DConstFieldV2D = ConstFieldV2D<double>;

// ----- FieldMem on host ---
using DFieldMemSpTor3DV2D_host = FieldMemSpTor3DV2D_host<double>;
using DFieldMemSpV2DTor3D_host = FieldMemSpV2DTor3D_host<double>;
using DFieldMemV2DTor3D_host = FieldMemV2DTor3D_host<double>;
using DFieldMemSpMuTor3D_host = FieldMemSpMuTor3D_host<double>;
using DFieldMemTor3DV2D_host = FieldMemTor3DV2D_host<double>;
using DFieldMemSpTor3DVpar_host = FieldMemSpTor3DVpar_host<double>;
using DFieldMemSpTor3DMu_host = FieldMemSpTor3DMu_host<double>;
using DFieldMemTor3DVpar_host = FieldMemTor3DVpar_host<double>;
using DFieldMemMuTor3D_host = FieldMemMuTor3D_host<double>;
using DFieldMemTor3DMu_host = FieldMemTor3DMu_host<double>;
using DFieldMemSpTor3D_host = FieldMemSpTor3D_host<double>;
using DFieldMemTor3D_host = FieldMemTor3D_host<double>;
using DFieldMemTor2D_host = FieldMemTor2D_host<double>;
using DFieldMemV2D_host = FieldMemV2D_host<double>;

// ----- Field on host ------
using DFieldSpTor3DV2D_host = FieldSpTor3DV2D_host<double>;
using DFieldSpV2DTor3D_host = FieldSpV2DTor3D_host<double>;
using DFieldV2DTor3D_host = FieldV2DTor3D_host<double>;
using DFieldSpMuTor3D_host = FieldSpMuTor3D_host<double>;
using DFieldTor3DV2D_host = FieldTor3DV2D_host<double>;
using DFieldSpTor3DVpar_host = FieldSpTor3DVpar_host<double>;
using DFieldSpTor3DMu_host = FieldSpTor3DMu_host<double>;
using DFieldTor3DVpar_host = FieldTor3DVpar_host<double>;
using DFieldMuTor3D_host = FieldMuTor3D_host<double>;
using DFieldTor3DMu_host = FieldTor3DMu_host<double>;
using DFieldSpTor3D_host = FieldSpTor3D_host<double>;
using DFieldTor3D_host = FieldTor3D_host<double>;
using DFieldTor2D_host = FieldTor2D_host<double>;
using DFieldV2D_host = FieldV2D_host<double>;

// ----- ConstField on host --
using DConstFieldSpTor3DV2D_host = ConstFieldSpTor3DV2D_host<double>;
using DConstFieldSpV2DTor3D_host = ConstFieldSpV2DTor3D_host<double>;
using DConstFieldV2DTor3D_host = ConstFieldV2DTor3D_host<double>;
using DConstFieldSpMuTor3D_host = ConstFieldSpMuTor3D_host<double>;
using DConstFieldTor3DV2D_host = ConstFieldTor3DV2D_host<double>;
using DConstFieldSpTor3DVpar_host = ConstFieldSpTor3DVpar_host<double>;
using DConstFieldSpTor3DMu_host = ConstFieldSpTor3DMu_host<double>;
using DConstFieldTor3DVpar_host = ConstFieldTor3DVpar_host<double>;
using DConstFieldMuTor3D_host = ConstFieldMuTor3D_host<double>;
using DConstFieldTor3DMu_host = ConstFieldTor3DMu_host<double>;
using DConstFieldSpTor3D_host = ConstFieldSpTor3D_host<double>;
using DConstFieldTor3D_host = ConstFieldTor3D_host<double>;
using DConstFieldTor2D_host = ConstFieldTor2D_host<double>;
using DConstFieldV2D_host = ConstFieldV2D_host<double>;

//-----------------------------------------------------
// Define all VectorField types for each IdxRange
//-----------------------------------------------------

// ----- VectorFieldMem ------
template <class ElementType, class... Dims>
using VectorFieldMemSpTor3DV2D
        = VectorFieldMem<ElementType, IdxRangeSpTor3DV2D, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMemSpV2DTor3D
        = VectorFieldMem<ElementType, IdxRangeSpV2DTor3D, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMemV2DTor3D
        = VectorFieldMem<ElementType, IdxRangeV2DTor3D, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMemSpMuTor3D
        = VectorFieldMem<ElementType, IdxRangeSpMuTor3D, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMemTor3DV2D
        = VectorFieldMem<ElementType, IdxRangeTor3DV2D, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMemSpTor3DVpar
        = VectorFieldMem<ElementType, IdxRangeSpTor3DVpar, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMemSpTor3DMu
        = VectorFieldMem<ElementType, IdxRangeSpTor3DMu, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMemTor3DVpar
        = VectorFieldMem<ElementType, IdxRangeTor3DVpar, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMemMuTor3D = VectorFieldMem<ElementType, IdxRangeMuTor3D, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMemTor3DMu = VectorFieldMem<ElementType, IdxRangeTor3DMu, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMemSpTor3D = VectorFieldMem<ElementType, IdxRangeSpTor3D, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMemTor3D = VectorFieldMem<ElementType, IdxRangeTor3D, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMemTor2D = VectorFieldMem<ElementType, IdxRangeTor2D, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMemV2D = VectorFieldMem<ElementType, IdxRangeV2D, VectorIndexSet<Dims...>>;

// ----- VectorField ---------
template <class ElementType, class... Dims>
using VectorFieldSpTor3DV2D = VectorField<ElementType, IdxRangeSpTor3DV2D, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldSpV2DTor3D = VectorField<ElementType, IdxRangeSpV2DTor3D, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldV2DTor3D = VectorField<ElementType, IdxRangeV2DTor3D, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldSpMuTor3D = VectorField<ElementType, IdxRangeSpMuTor3D, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldTor3DV2D = VectorField<ElementType, IdxRangeTor3DV2D, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldSpTor3DVpar
        = VectorField<ElementType, IdxRangeSpTor3DVpar, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldSpTor3DMu = VectorField<ElementType, IdxRangeSpTor3DMu, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldTor3DVpar = VectorField<ElementType, IdxRangeTor3DVpar, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMuTor3D = VectorField<ElementType, IdxRangeMuTor3D, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldTor3DMu = VectorField<ElementType, IdxRangeTor3DMu, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldSpTor3D = VectorField<ElementType, IdxRangeSpTor3D, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldTor3D = VectorField<ElementType, IdxRangeTor3D, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldTor2D = VectorField<ElementType, IdxRangeTor2D, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldV2D = VectorField<ElementType, IdxRangeV2D, VectorIndexSet<Dims...>>;

// ----- VectorConstField ----
template <class ElementType, class... Dims>
using VectorConstFieldSpTor3DV2D
        = VectorConstField<ElementType, IdxRangeSpTor3DV2D, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorConstFieldSpV2DTor3D
        = VectorConstField<ElementType, IdxRangeSpV2DTor3D, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorConstFieldV2DTor3D
        = VectorConstField<ElementType, IdxRangeV2DTor3D, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorConstFieldSpMuTor3D
        = VectorConstField<ElementType, IdxRangeSpMuTor3D, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorConstFieldTor3DV2D
        = VectorConstField<ElementType, IdxRangeTor3DV2D, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorConstFieldSpTor3DVpar
        = VectorConstField<ElementType, IdxRangeSpTor3DVpar, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorConstFieldSpTor3DMu
        = VectorConstField<ElementType, IdxRangeSpTor3DMu, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorConstFieldTor3DVpar
        = VectorConstField<ElementType, IdxRangeTor3DVpar, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorConstFieldMuTor3D
        = VectorConstField<ElementType, IdxRangeMuTor3D, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorConstFieldTor3DMu
        = VectorConstField<ElementType, IdxRangeTor3DMu, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorConstFieldSpTor3D
        = VectorConstField<ElementType, IdxRangeSpTor3D, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorConstFieldTor3D = VectorConstField<ElementType, IdxRangeTor3D, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorConstFieldTor2D = VectorConstField<ElementType, IdxRangeTor2D, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorConstFieldV2D = VectorConstField<ElementType, IdxRangeV2D, VectorIndexSet<Dims...>>;

// ----- VectorFieldMem on host ---
template <class ElementType, class... Dims>
using VectorFieldMemSpTor3DV2D_host = host_t<VectorFieldMemSpTor3DV2D<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMemSpV2DTor3D_host = host_t<VectorFieldMemSpV2DTor3D<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMemV2DTor3D_host = host_t<VectorFieldMemV2DTor3D<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMemSpMuTor3D_host = host_t<VectorFieldMemSpMuTor3D<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMemTor3DV2D_host = host_t<VectorFieldMemTor3DV2D<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMemSpTor3DVpar_host = host_t<VectorFieldMemSpTor3DVpar<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMemSpTor3DMu_host = host_t<VectorFieldMemSpTor3DMu<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMemTor3DVpar_host = host_t<VectorFieldMemTor3DVpar<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMemMuTor3D_host = host_t<VectorFieldMemMuTor3D<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMemTor3DMu_host = host_t<VectorFieldMemTor3DMu<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMemSpTor3D_host = host_t<VectorFieldMemSpTor3D<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMemTor3D_host = host_t<VectorFieldMemTor3D<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMemTor2D_host = host_t<VectorFieldMemTor2D<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMemV2D_host = host_t<VectorFieldMemV2D<ElementType, Dims...>>;

// ----- VectorField on host ------
template <class ElementType, class... Dims>
using VectorFieldSpTor3DV2D_host = host_t<VectorFieldSpTor3DV2D<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldSpV2DTor3D_host = host_t<VectorFieldSpV2DTor3D<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldV2DTor3D_host = host_t<VectorFieldV2DTor3D<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldSpMuTor3D_host = host_t<VectorFieldSpMuTor3D<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldTor3DV2D_host = host_t<VectorFieldTor3DV2D<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldSpTor3DVpar_host = host_t<VectorFieldSpTor3DVpar<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldSpTor3DMu_host = host_t<VectorFieldSpTor3DMu<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldTor3DVpar_host = host_t<VectorFieldTor3DVpar<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMuTor3D_host = host_t<VectorFieldMuTor3D<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldTor3DMu_host = host_t<VectorFieldTor3DMu<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldSpTor3D_host = host_t<VectorFieldSpTor3D<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldTor3D_host = host_t<VectorFieldTor3D<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldTor2D_host = host_t<VectorFieldTor2D<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldV2D_host = host_t<VectorFieldV2D<ElementType, Dims...>>;

// ----- VectorConstField on host --
template <class ElementType, class... Dims>
using VectorConstFieldSpTor3DV2D_host = host_t<VectorConstFieldSpTor3DV2D<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorConstFieldSpV2DTor3D_host = host_t<VectorConstFieldSpV2DTor3D<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorConstFieldV2DTor3D_host = host_t<VectorConstFieldV2DTor3D<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorConstFieldSpMuTor3D_host = host_t<VectorConstFieldSpMuTor3D<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorConstFieldTor3DV2D_host = host_t<VectorConstFieldTor3DV2D<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorConstFieldSpTor3DVpar_host = host_t<VectorConstFieldSpTor3DVpar<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorConstFieldSpTor3DMu_host = host_t<VectorConstFieldSpTor3DMu<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorConstFieldTor3DVpar_host = host_t<VectorConstFieldTor3DVpar<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorConstFieldMuTor3D_host = host_t<VectorConstFieldMuTor3D<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorConstFieldTor3DMu_host = host_t<VectorConstFieldTor3DMu<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorConstFieldSpTor3D_host = host_t<VectorConstFieldSpTor3D<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorConstFieldTor3D_host = host_t<VectorConstFieldTor3D<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorConstFieldTor2D_host = host_t<VectorConstFieldTor2D<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorConstFieldV2D_host = host_t<VectorConstFieldV2D<ElementType, Dims...>>;

//-----------------------------------------------------
// Define all VectorField types on doubles for each IdxRange
//-----------------------------------------------------

// ----- VectorFieldMem ------
template <class... Dims>
using DVectorFieldMemSpTor3DV2D = VectorFieldMemSpTor3DV2D<double, Dims...>;
template <class... Dims>
using DVectorFieldMemSpV2DTor3D = VectorFieldMemSpV2DTor3D<double, Dims...>;
template <class... Dims>
using DVectorFieldMemV2DTor3D = VectorFieldMemV2DTor3D<double, Dims...>;
template <class... Dims>
using DVectorFieldMemSpMuTor3D = VectorFieldMemSpMuTor3D<double, Dims...>;
template <class... Dims>
using DVectorFieldMemTor3DV2D = VectorFieldMemTor3DV2D<double, Dims...>;
template <class... Dims>
using DVectorFieldMemSpTor3DVpar = VectorFieldMemSpTor3DVpar<double, Dims...>;
template <class... Dims>
using DVectorFieldMemSpTor3DMu = VectorFieldMemSpTor3DMu<double, Dims...>;
template <class... Dims>
using DVectorFieldMemTor3DVpar = VectorFieldMemTor3DVpar<double, Dims...>;
template <class... Dims>
using DVectorFieldMemMuTor3D = VectorFieldMemMuTor3D<double, Dims...>;
template <class... Dims>
using DVectorFieldMemTor3DMu = VectorFieldMemTor3DMu<double, Dims...>;
template <class... Dims>
using DVectorFieldMemSpTor3D = VectorFieldMemSpTor3D<double, Dims...>;
template <class... Dims>
using DVectorFieldMemTor3D = VectorFieldMemTor3D<double, Dims...>;
template <class... Dims>
using DVectorFieldMemTor2D = VectorFieldMemTor2D<double, Dims...>;
template <class... Dims>
using DVectorFieldMemV2D = VectorFieldMemV2D<double, Dims...>;

// ----- VectorField ---------
template <class... Dims>
using DVectorFieldSpTor3DV2D = VectorFieldSpTor3DV2D<double, Dims...>;
template <class... Dims>
using DVectorFieldSpV2DTor3D = VectorFieldSpV2DTor3D<double, Dims...>;
template <class... Dims>
using DVectorFieldV2DTor3D = VectorFieldV2DTor3D<double, Dims...>;
template <class... Dims>
using DVectorFieldSpMuTor3D = VectorFieldSpMuTor3D<double, Dims...>;
template <class... Dims>
using DVectorFieldTor3DV2D = VectorFieldTor3DV2D<double, Dims...>;
template <class... Dims>
using DVectorFieldSpTor3DVpar = VectorFieldSpTor3DVpar<double, Dims...>;
template <class... Dims>
using DVectorFieldSpTor3DMu = VectorFieldSpTor3DMu<double, Dims...>;
template <class... Dims>
using DVectorFieldTor3DVpar = VectorFieldTor3DVpar<double, Dims...>;
template <class... Dims>
using DVectorFieldMuTor3D = VectorFieldMuTor3D<double, Dims...>;
template <class... Dims>
using DVectorFieldTor3DMu = VectorFieldTor3DMu<double, Dims...>;
template <class... Dims>
using DVectorFieldSpTor3D = VectorFieldSpTor3D<double, Dims...>;
template <class... Dims>
using DVectorFieldTor3D = VectorFieldTor3D<double, Dims...>;
template <class... Dims>
using DVectorFieldTor2D = VectorFieldTor2D<double, Dims...>;
template <class... Dims>
using DVectorFieldV2D = VectorFieldV2D<double, Dims...>;

// ----- VectorConstField ----
template <class... Dims>
using DVectorConstFieldSpTor3DV2D = VectorConstFieldSpTor3DV2D<double, Dims...>;
template <class... Dims>
using DVectorConstFieldSpV2DTor3D = VectorConstFieldSpV2DTor3D<double, Dims...>;
template <class... Dims>
using DVectorConstFieldV2DTor3D = VectorConstFieldV2DTor3D<double, Dims...>;
template <class... Dims>
using DVectorConstFieldSpMuTor3D = VectorConstFieldSpMuTor3D<double, Dims...>;
template <class... Dims>
using DVectorConstFieldTor3DV2D = VectorConstFieldTor3DV2D<double, Dims...>;
template <class... Dims>
using DVectorConstFieldSpTor3DVpar = VectorConstFieldSpTor3DVpar<double, Dims...>;
template <class... Dims>
using DVectorConstFieldSpTor3DMu = VectorConstFieldSpTor3DMu<double, Dims...>;
template <class... Dims>
using DVectorConstFieldTor3DVpar = VectorConstFieldTor3DVpar<double, Dims...>;
template <class... Dims>
using DVectorConstFieldMuTor3D = VectorConstFieldMuTor3D<double, Dims...>;
template <class... Dims>
using DVectorConstFieldTor3DMu = VectorConstFieldTor3DMu<double, Dims...>;
template <class... Dims>
using DVectorConstFieldSpTor3D = VectorConstFieldSpTor3D<double, Dims...>;
template <class... Dims>
using DVectorConstFieldTor3D = VectorConstFieldTor3D<double, Dims...>;
template <class... Dims>
using DVectorConstFieldTor2D = VectorConstFieldTor2D<double, Dims...>;
template <class... Dims>
using DVectorConstFieldV2D = VectorConstFieldV2D<double, Dims...>;

// ----- VectorFieldMem on host ---
template <class... Dims>
using DVectorFieldMemSpTor3DV2D_host = VectorFieldMemSpTor3DV2D_host<double, Dims...>;
template <class... Dims>
using DVectorFieldMemSpV2DTor3D_host = VectorFieldMemSpV2DTor3D_host<double, Dims...>;
template <class... Dims>
using DVectorFieldMemV2DTor3D_host = VectorFieldMemV2DTor3D_host<double, Dims...>;
template <class... Dims>
using DVectorFieldMemSpMuTor3D_host = VectorFieldMemSpMuTor3D_host<double, Dims...>;
template <class... Dims>
using DVectorFieldMemTor3DV2D_host = VectorFieldMemTor3DV2D_host<double, Dims...>;
template <class... Dims>
using DVectorFieldMemSpTor3DVpar_host = VectorFieldMemSpTor3DVpar_host<double, Dims...>;
template <class... Dims>
using DVectorFieldMemSpTor3DMu_host = VectorFieldMemSpTor3DMu_host<double, Dims...>;
template <class... Dims>
using DVectorFieldMemTor3DVpar_host = VectorFieldMemTor3DVpar_host<double, Dims...>;
template <class... Dims>
using DVectorFieldMemMuTor3D_host = VectorFieldMemMuTor3D_host<double, Dims...>;
template <class... Dims>
using DVectorFieldMemTor3DMu_host = VectorFieldMemTor3DMu_host<double, Dims...>;
template <class... Dims>
using DVectorFieldMemSpTor3D_host = VectorFieldMemSpTor3D_host<double, Dims...>;
template <class... Dims>
using DVectorFieldMemTor3D_host = VectorFieldMemTor3D_host<double, Dims...>;
template <class... Dims>
using DVectorFieldMemTor2D_host = VectorFieldMemTor2D_host<double, Dims...>;
template <class... Dims>
using DVectorFieldMemV2D_host = VectorFieldMemV2D_host<double, Dims...>;

// ----- VectorField on host ------
template <class... Dims>
using DVectorFieldSpTor3DV2D_host = VectorFieldSpTor3DV2D_host<double, Dims...>;
template <class... Dims>
using DVectorFieldSpV2DTor3D_host = VectorFieldSpV2DTor3D_host<double, Dims...>;
template <class... Dims>
using DVectorFieldV2DTor3D_host = VectorFieldV2DTor3D_host<double, Dims...>;
template <class... Dims>
using DVectorFieldSpMuTor3D_host = VectorFieldSpMuTor3D_host<double, Dims...>;
template <class... Dims>
using DVectorFieldTor3DV2D_host = VectorFieldTor3DV2D_host<double, Dims...>;
template <class... Dims>
using DVectorFieldSpTor3DVpar_host = VectorFieldSpTor3DVpar_host<double, Dims...>;
template <class... Dims>
using DVectorFieldSpTor3DMu_host = VectorFieldSpTor3DMu_host<double, Dims...>;
template <class... Dims>
using DVectorFieldTor3DVpar_host = VectorFieldTor3DVpar_host<double, Dims...>;
template <class... Dims>
using DVectorFieldMuTor3D_host = VectorFieldMuTor3D_host<double, Dims...>;
template <class... Dims>
using DVectorFieldTor3DMu_host = VectorFieldTor3DMu_host<double, Dims...>;
template <class... Dims>
using DVectorFieldSpTor3D_host = VectorFieldSpTor3D_host<double, Dims...>;
template <class... Dims>
using DVectorFieldTor3D_host = VectorFieldTor3D_host<double, Dims...>;
template <class... Dims>
using DVectorFieldTor2D_host = VectorFieldTor2D_host<double, Dims...>;
template <class... Dims>
using DVectorFieldV2D_host = VectorFieldV2D_host<double, Dims...>;

// ----- VectorConstField on host --
template <class... Dims>
using DVectorConstFieldSpTor3DV2D_host = VectorConstFieldSpTor3DV2D_host<double, Dims...>;
template <class... Dims>
using DVectorConstFieldSpV2DTor3D_host = VectorConstFieldSpV2DTor3D_host<double, Dims...>;
template <class... Dims>
using DVectorConstFieldV2DTor3D_host = VectorConstFieldV2DTor3D_host<double, Dims...>;
template <class... Dims>
using DVectorConstFieldSpMuTor3D_host = VectorConstFieldSpMuTor3D_host<double, Dims...>;
template <class... Dims>
using DVectorConstFieldTor3DV2D_host = VectorConstFieldTor3DV2D_host<double, Dims...>;
template <class... Dims>
using DVectorConstFieldSpTor3DVpar_host = VectorConstFieldSpTor3DVpar_host<double, Dims...>;
template <class... Dims>
using DVectorConstFieldSpTor3DMu_host = VectorConstFieldSpTor3DMu_host<double, Dims...>;
template <class... Dims>
using DVectorConstFieldTor3DVpar_host = VectorConstFieldTor3DVpar_host<double, Dims...>;
template <class... Dims>
using DVectorConstFieldMuTor3D_host = VectorConstFieldMuTor3D_host<double, Dims...>;
template <class... Dims>
using DVectorConstFieldTor3DMu_host = VectorConstFieldTor3DMu_host<double, Dims...>;
template <class... Dims>
using DVectorConstFieldSpTor3D_host = VectorConstFieldSpTor3D_host<double, Dims...>;
template <class... Dims>
using DVectorConstFieldTor3D_host = VectorConstFieldTor3D_host<double, Dims...>;
template <class... Dims>
using DVectorConstFieldTor2D_host = VectorConstFieldTor2D_host<double, Dims...>;
template <class... Dims>
using DVectorConstFieldV2D_host = VectorConstFieldV2D_host<double, Dims...>;
