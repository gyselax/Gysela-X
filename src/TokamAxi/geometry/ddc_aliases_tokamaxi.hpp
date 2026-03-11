// SPDX-License-Identifier: MIT
#pragma once
#include <ddc/ddc.hpp>

#include "ddc_aliases.hpp"
#include "ddc_helper.hpp"
#include "vector_field.hpp"
#include "vector_field_mem.hpp"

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
using IdxTor2DV2D = typename IdxRangeTor2DV2D::discrete_element_type;
using IdxSpTor2DVpar = typename IdxRangeSpTor2DVpar::discrete_element_type;
using IdxTor2DVpar = typename IdxRangeTor2DVpar::discrete_element_type;
using IdxSpTor2D = typename IdxRangeSpTor2D::discrete_element_type;
using IdxTor2D = typename IdxRangeTor2D::discrete_element_type;
using IdxV2D = typename IdxRangeV2D::discrete_element_type;

//-----------------------------------------------------
// Define all IdxStep types for each IdxRange
//-----------------------------------------------------

using IdxStepSpV2DTor2D = typename IdxRangeSpV2DTor2D::discrete_element_type;
using IdxStepSpTor2DV2D = typename IdxRangeSpTor2DV2D::discrete_element_type;
using IdxStepV2DTor2D = typename IdxRangeV2DTor2D::discrete_element_type;
using IdxStepTor2DV2D = typename IdxRangeTor2DV2D::discrete_element_type;
using IdxStepSpTor2DVpar = typename IdxRangeSpTor2DVpar::discrete_element_type;
using IdxStepTor2DVpar = typename IdxRangeTor2DVpar::discrete_element_type;
using IdxStepSpTor2D = typename IdxRangeSpTor2D::discrete_element_type;
using IdxStepTor2D = typename IdxRangeTor2D::discrete_element_type;
using IdxStepV2D = typename IdxRangeV2D::discrete_element_type;

//-----------------------------------------------------
// Define all Field types for each IdxRange
//-----------------------------------------------------
// ----- Field mem -----

template <class ElementType>
using FieldMemSpV2DTor2D = FieldMem<ElementType, IdxRangeSpV2DTor2D>;
template <class ElementType>
using FieldMemSpTor2DV2D = FieldMem<ElementType, IdxRangeSpTor2DV2D>;
template <class ElementType>
using FieldMemV2DTor2D = FieldMem<ElementType, IdxRangeV2DTor2D>;
template <class ElementType>
using FieldMemTor2DV2D = FieldMem<ElementType, IdxRangeTor2DV2D>;
template <class ElementType>
using FieldMemSpTor2DVpar = FieldMem<ElementType, IdxRangeSpTor2DVpar>;
template <class ElementType>
using FieldMemTor2DVpar = FieldMem<ElementType, IdxRangeTor2DVpar>;
template <class ElementType>
using FieldMemSpTor2D = FieldMem<ElementType, IdxRangeSpTor2D>;
template <class ElementType>
using FieldMemTor2D = FieldMem<ElementType, IdxRangeTor2D>;
template <class ElementType>
using FieldMemV2D = FieldMem<ElementType, IdxRangeV2D>;

// ----- Field -----
template <class ElementType>
using FieldSpV2DTor2D = Field<ElementType, IdxRangeSpV2DTor2D>;
template <class ElementType>
using FieldSpTor2DV2D = Field<ElementType, IdxRangeSpTor2DV2D>;
template <class ElementType>
using FieldV2DTor2D = Field<ElementType, IdxRangeV2DTor2D>;
template <class ElementType>
using FieldTor2DV2D = Field<ElementType, IdxRangeTor2DV2D>;
template <class ElementType>
using FieldSpTor2DVpar = Field<ElementType, IdxRangeSpTor2DVpar>;
template <class ElementType>
using FieldTor2DVpar = Field<ElementType, IdxRangeTor2DVpar>;
template <class ElementType>
using FieldSpTor2D = Field<ElementType, IdxRangeSpTor2D>;
template <class ElementType>
using FieldTor2D = Field<ElementType, IdxRangeTor2D>;
template <class ElementType>
using FieldV2D = Field<ElementType, IdxRangeV2D>;

// ----- ConstField -----
template <class ElementType>
using ConstFieldSpV2DTor2D = ConstField<ElementType, IdxRangeSpV2DTor2D>;
template <class ElementType>
using ConstFieldSpTor2DV2D = ConstField<ElementType, IdxRangeSpTor2DV2D>;
template <class ElementType>
using ConstFieldV2DTor2D = ConstField<ElementType, IdxRangeV2DTor2D>;
template <class ElementType>
using ConstFieldTor2DV2D = ConstField<ElementType, IdxRangeTor2DV2D>;
template <class ElementType>
using ConstFieldSpTor2DVpar = ConstField<ElementType, IdxRangeSpTor2DVpar>;
template <class ElementType>
using ConstFieldTor2DVpar = ConstField<ElementType, IdxRangeTor2DVpar>;
template <class ElementType>
using ConstFieldSpTor2D = ConstField<ElementType, IdxRangeSpTor2D>;
template <class ElementType>
using ConstFieldTor2D = ConstField<ElementType, IdxRangeTor2D>;
template <class ElementType>
using ConstFieldV2D = ConstField<ElementType, IdxRangeV2D>;

// ----- Field mem on host -----
template <class ElementType>
using FieldMemSpV2DTor2D_host = host_t<FieldMem<ElementType, IdxRangeSpV2DTor2D>>;
template <class ElementType>
using FieldMemSpTor2DV2D_host = host_t<FieldMem<ElementType, IdxRangeSpTor2DV2D>>;
template <class ElementType>
using FieldMemV2DTor2D_host = host_t<FieldMem<ElementType, IdxRangeV2DTor2D>>;
template <class ElementType>
using FieldMemTor2DV2D_host = host_t<FieldMem<ElementType, IdxRangeTor2DV2D>>;
template <class ElementType>
using FieldMemSpTor2DVpar_host = host_t<FieldMem<ElementType, IdxRangeSpTor2DVpar>>;
template <class ElementType>
using FieldMemTor2DVpar_host = host_t<FieldMem<ElementType, IdxRangeTor2DVpar>>;
template <class ElementType>
using FieldMemSpTor2D_host = host_t<FieldMem<ElementType, IdxRangeSpTor2D>>;
template <class ElementType>
using FieldMemTor2D_host = host_t<FieldMem<ElementType, IdxRangeTor2D>>;
template <class ElementType>
using FieldMemV2D_host = host_t<FieldMem<ElementType, IdxRangeV2D>>;

// ----- Field on host -----
template <class ElementType>
using FieldSpV2DTor2D_host = host_t<Field<ElementType, IdxRangeSpV2DTor2D>>;
template <class ElementType>
using FieldSpTor2DV2D_host = host_t<Field<ElementType, IdxRangeSpTor2DV2D>>;
template <class ElementType>
using FieldV2DTor2D_host = host_t<Field<ElementType, IdxRangeV2DTor2D>>;
template <class ElementType>
using FieldTor2DV2D_host = host_t<Field<ElementType, IdxRangeTor2DV2D>>;
template <class ElementType>
using FieldSpTor2DVpar_host = host_t<Field<ElementType, IdxRangeSpTor2DVpar>>;
template <class ElementType>
using FieldTor2DVpar_host = host_t<Field<ElementType, IdxRangeTor2DVpar>>;
template <class ElementType>
using FieldSpTor2D_host = host_t<Field<ElementType, IdxRangeSpTor2D>>;
template <class ElementType>
using FieldTor2D_host = host_t<Field<ElementType, IdxRangeTor2D>>;
template <class ElementType>
using FieldV2D_host = host_t<Field<ElementType, IdxRangeV2D>>;

// ----- ConstField on host -----
template <class ElementType>
using ConstFieldSpV2DTor2D_host = host_t<ConstField<ElementType, IdxRangeSpV2DTor2D>>;
template <class ElementType>
using ConstFieldSpTor2DV2D_host = host_t<ConstField<ElementType, IdxRangeSpTor2DV2D>>;
template <class ElementType>
using ConstFieldV2DTor2D_host = host_t<ConstField<ElementType, IdxRangeV2DTor2D>>;
template <class ElementType>
using ConstFieldTor2DV2D_host = host_t<ConstField<ElementType, IdxRangeTor2DV2D>>;
template <class ElementType>
using ConstFieldSpTor2DVpar_host = host_t<ConstField<ElementType, IdxRangeSpTor2DVpar>>;
template <class ElementType>
using ConstFieldTor2DVpar_host = host_t<ConstField<ElementType, IdxRangeTor2DVpar>>;
template <class ElementType>
using ConstFieldSpTor2D_host = host_t<ConstField<ElementType, IdxRangeSpTor2D>>;
template <class ElementType>
using ConstFieldTor2D_host = host_t<ConstField<ElementType, IdxRangeTor2D>>;
template <class ElementType>
using ConstFieldV2D_host = host_t<ConstField<ElementType, IdxRangeV2D>>;


// ----- Field mem -----
using DFieldMemSpV2DTor2D = FieldMemSpV2DTor2D<double>;
using DFieldMemSpTor2DV2D = FieldMemSpTor2DV2D<double>;
using DFieldMemV2DTor2D = FieldMemV2DTor2D<double>;
using DFieldMemTor2DV2D = FieldMemTor2DV2D<double>;
using DFieldMemSpTor2DVpar = FieldMemSpTor2DVpar<double>;
using DFieldMemTor2DVpar = FieldMemTor2DVpar<double>;
using DFieldMemSpTor2D = FieldMemSpTor2D<double>;
using DFieldMemTor2D = FieldMemTor2D<double>;
using DFieldMemV2D = FieldMemV2D<double>;

// ----- Field -----
using DFieldSpV2DTor2D = FieldSpV2DTor2D<double>;
using DFieldSpTor2DV2D = FieldSpTor2DV2D<double>;
using DFieldV2DTor2D = FieldV2DTor2D<double>;
using DFieldTor2DV2D = FieldTor2DV2D<double>;
using DFieldSpTor2DVpar = FieldSpTor2DVpar<double>;
using DFieldTor2DVpar = FieldTor2DVpar<double>;
using DFieldSpTor2D = FieldSpTor2D<double>;
using DFieldTor2D = FieldTor2D<double>;
using DFieldV2D = FieldV2D<double>;

// ----- ConstField -----
using DConstFieldSpV2DTor2D = ConstFieldSpV2DTor2D<double>;
using DConstFieldSpTor2DV2D = ConstFieldSpTor2DV2D<double>;
using DConstFieldV2DTor2D = ConstFieldV2DTor2D<double>;
using DConstFieldTor2DV2D = ConstFieldTor2DV2D<double>;
using DConstFieldSpTor2DVpar = ConstFieldSpTor2DVpar<double>;
using DConstFieldTor2DVpar = ConstFieldTor2DVpar<double>;
using DConstFieldSpTor2D = ConstFieldSpTor2D<double>;
using DConstFieldTor2D = ConstFieldTor2D<double>;
using DConstFieldV2D = ConstFieldV2D<double>;

// ----- Field mem on host -----
using DFieldMemSpV2DTor2D_host = FieldMemSpV2DTor2D_host<double>;
using DFieldMemSpTor2DV2D_host = FieldMemSpTor2DV2D_host<double>;
using DFieldMemV2DTor2D_host = FieldMemV2DTor2D_host<double>;
using DFieldMemTor2DV2D_host = FieldMemTor2DV2D_host<double>;
using DFieldMemSpTor2DVpar_host = FieldMemSpTor2DVpar_host<double>;
using DFieldMemTor2DVpar_host = FieldMemTor2DVpar_host<double>;
using DFieldMemSpTor2D_host = FieldMemSpTor2D_host<double>;
using DFieldMemTor2D_host = FieldMemTor2D_host<double>;
using DFieldMemV2D_host = FieldMemV2D_host<double>;

// ----- Field on host -----
using DFieldSpV2DTor2D_host = FieldSpV2DTor2D_host<double>;
using DFieldSpTor2DV2D_host = FieldSpTor2DV2D_host<double>;
using DFieldV2DTor2D_host = FieldV2DTor2D_host<double>;
using DFieldTor2DV2D_host = FieldTor2DV2D_host<double>;
using DFieldSpTor2DVpar_host = FieldSpTor2DVpar_host<double>;
using DFieldTor2DVpar_host = FieldTor2DVpar_host<double>;
using DFieldSpTor2D_host = FieldSpTor2D_host<double>;
using DFieldTor2D_host = FieldTor2D_host<double>;
using DFieldV2D_host = FieldV2D_host<double>;

// ----- ConstField on host -----
using DConstFieldSpV2DTor2D_host = ConstFieldSpV2DTor2D_host<double>;
using DConstFieldSpTor2DV2D_host = ConstFieldSpTor2DV2D_host<double>;
using DConstFieldV2DTor2D_host = ConstFieldV2DTor2D_host<double>;
using DConstFieldTor2DV2D_host = ConstFieldTor2DV2D_host<double>;
using DConstFieldSpTor2DVpar_host = ConstFieldSpTor2DVpar_host<double>;
using DConstFieldTor2DVpar_host = ConstFieldTor2DVpar_host<double>;
using DConstFieldSpTor2D_host = ConstFieldSpTor2D_host<double>;
using DConstFieldTor2D_host = ConstFieldTor2D_host<double>;
using DConstFieldV2D_host = ConstFieldV2D_host<double>;

//-----------------------------------------------------
// Define Vector Field
//-----------------------------------------------------
using VectorIndexSetTor3D = VectorIndexSet<Tor1, Tor2, Tor3>;
using VectorIndexSetTor3D_cov = VectorIndexSet<Tor1_cov, Tor2_cov, Tor3_cov>;

template <class... Dims>
using DVectorFieldMemTor2D_host
        = host_t<VectorFieldMem<double, IdxRangeTor2D, VectorIndexSet<Dims...>>>;

template <class... Dims>
using DVectorFieldTor2D_host = host_t<VectorField<double, IdxRangeTor2D, VectorIndexSet<Dims...>>>;

template <class... Dims>
using DVectorFieldMemTor2D = VectorFieldMem<double, IdxRangeTor2D, VectorIndexSet<Dims...>>;

template <class... Dims>
using DVectorFieldTor2D = VectorField<double, IdxRangeTor2D, VectorIndexSet<Dims...>>;

template <class... Dims>
using DVectorConstFieldTor2D = VectorConstField<double, IdxRangeTor2D, VectorIndexSet<Dims...>>;

template <class... Dims>
using DVectorFieldMemSpTor2DVpar
        = VectorFieldMem<double, IdxRangeSpTor2DVpar, VectorIndexSet<Dims...>>;

template <class... Dims>
using DVectorFieldSpTor2DVpar = VectorField<double, IdxRangeSpTor2DVpar, VectorIndexSet<Dims...>>;

template <class... Dims>
using DVectorFieldMemSpTor2DV2D
        = VectorFieldMem<double, IdxRangeSpTor2DV2D, VectorIndexSet<Dims...>>;

template <class... Dims>
using DVectorFieldSpTor2DV2D = VectorField<double, IdxRangeSpTor2DV2D, VectorIndexSet<Dims...>>;

template <class... Dims>
using DVectorFieldMemSpV2DTor2D
        = VectorFieldMem<double, IdxRangeSpV2DTor2D, VectorIndexSet<Dims...>>;

template <class... Dims>
using DVectorFieldSpV2DTor2D = VectorField<double, IdxRangeSpV2DTor2D, VectorIndexSet<Dims...>>;

template <class... Dims>
using DVectorFieldMemSpTor2DV2D
        = VectorFieldMem<double, IdxRangeSpTor2DV2D, VectorIndexSet<Dims...>>;

template <class... Dims>
using DVectorFieldSpTor2DV2D = VectorField<double, IdxRangeSpTor2DV2D, VectorIndexSet<Dims...>>;
