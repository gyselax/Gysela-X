// SPDX-License-Identifier: MIT
#pragma once
#include <ddc/ddc.hpp>

#include "ddc_aliases.hpp"
#include "ddc_helper.hpp"
#include "geometry_torus.hpp"
#include "vector_field.hpp"
#include "vector_field_mem.hpp"

//-----------------------------------------------------
// This file is generated using
// python bin/generate_ddc_shortcuts.py geometry_torus.hpp ddc_aliases_torus.hpp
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

using IdxTor1 = typename IdxRangeTor1::discrete_element_type;
using IdxTor2 = typename IdxRangeTor2::discrete_element_type;
using IdxTor3 = typename IdxRangeTor3::discrete_element_type;
using IdxTor12 = typename IdxRangeTor12::discrete_element_type;
using IdxTor123 = typename IdxRangeTor123::discrete_element_type;

//-----------------------------------------------------
// Define all IdxStep types for each IdxRange
//-----------------------------------------------------

using IdxStepTor1 = typename IdxRangeTor1::discrete_vector_type;
using IdxStepTor2 = typename IdxRangeTor2::discrete_vector_type;
using IdxStepTor3 = typename IdxRangeTor3::discrete_vector_type;
using IdxStepTor12 = typename IdxRangeTor12::discrete_vector_type;
using IdxStepTor123 = typename IdxRangeTor123::discrete_vector_type;

//-----------------------------------------------------
// Define all Field types for each IdxRange
//-----------------------------------------------------

// ----- FieldMem ------
template <class ElementType>
using FieldMemTor1 = FieldMem<ElementType, IdxRangeTor1>;
template <class ElementType>
using FieldMemTor2 = FieldMem<ElementType, IdxRangeTor2>;
template <class ElementType>
using FieldMemTor3 = FieldMem<ElementType, IdxRangeTor3>;
template <class ElementType>
using FieldMemTor12 = FieldMem<ElementType, IdxRangeTor12>;
template <class ElementType>
using FieldMemTor123 = FieldMem<ElementType, IdxRangeTor123>;

// ----- Field ---------
template <class ElementType>
using FieldTor1 = Field<ElementType, IdxRangeTor1>;
template <class ElementType>
using FieldTor2 = Field<ElementType, IdxRangeTor2>;
template <class ElementType>
using FieldTor3 = Field<ElementType, IdxRangeTor3>;
template <class ElementType>
using FieldTor12 = Field<ElementType, IdxRangeTor12>;
template <class ElementType>
using FieldTor123 = Field<ElementType, IdxRangeTor123>;

// ----- ConstField ----
template <class ElementType>
using ConstFieldTor1 = ConstField<ElementType, IdxRangeTor1>;
template <class ElementType>
using ConstFieldTor2 = ConstField<ElementType, IdxRangeTor2>;
template <class ElementType>
using ConstFieldTor3 = ConstField<ElementType, IdxRangeTor3>;
template <class ElementType>
using ConstFieldTor12 = ConstField<ElementType, IdxRangeTor12>;
template <class ElementType>
using ConstFieldTor123 = ConstField<ElementType, IdxRangeTor123>;

// ----- FieldMem on host ---
template <class ElementType>
using FieldMemTor1_host = host_t<FieldMemTor1<ElementType>>;
template <class ElementType>
using FieldMemTor2_host = host_t<FieldMemTor2<ElementType>>;
template <class ElementType>
using FieldMemTor3_host = host_t<FieldMemTor3<ElementType>>;
template <class ElementType>
using FieldMemTor12_host = host_t<FieldMemTor12<ElementType>>;
template <class ElementType>
using FieldMemTor123_host = host_t<FieldMemTor123<ElementType>>;

// ----- Field on host ------
template <class ElementType>
using FieldTor1_host = host_t<FieldTor1<ElementType>>;
template <class ElementType>
using FieldTor2_host = host_t<FieldTor2<ElementType>>;
template <class ElementType>
using FieldTor3_host = host_t<FieldTor3<ElementType>>;
template <class ElementType>
using FieldTor12_host = host_t<FieldTor12<ElementType>>;
template <class ElementType>
using FieldTor123_host = host_t<FieldTor123<ElementType>>;

// ----- ConstField on host --
template <class ElementType>
using ConstFieldTor1_host = host_t<ConstFieldTor1<ElementType>>;
template <class ElementType>
using ConstFieldTor2_host = host_t<ConstFieldTor2<ElementType>>;
template <class ElementType>
using ConstFieldTor3_host = host_t<ConstFieldTor3<ElementType>>;
template <class ElementType>
using ConstFieldTor12_host = host_t<ConstFieldTor12<ElementType>>;
template <class ElementType>
using ConstFieldTor123_host = host_t<ConstFieldTor123<ElementType>>;

//-----------------------------------------------------
// Define all Field types on doubles for each IdxRange
//-----------------------------------------------------

// ----- FieldMem ------
using DFieldMemTor1 = FieldMemTor1<double>;
using DFieldMemTor2 = FieldMemTor2<double>;
using DFieldMemTor3 = FieldMemTor3<double>;
using DFieldMemTor12 = FieldMemTor12<double>;
using DFieldMemTor123 = FieldMemTor123<double>;

// ----- Field ---------
using DFieldTor1 = FieldTor1<double>;
using DFieldTor2 = FieldTor2<double>;
using DFieldTor3 = FieldTor3<double>;
using DFieldTor12 = FieldTor12<double>;
using DFieldTor123 = FieldTor123<double>;

// ----- ConstField ----
using DConstFieldTor1 = ConstFieldTor1<double>;
using DConstFieldTor2 = ConstFieldTor2<double>;
using DConstFieldTor3 = ConstFieldTor3<double>;
using DConstFieldTor12 = ConstFieldTor12<double>;
using DConstFieldTor123 = ConstFieldTor123<double>;

// ----- FieldMem on host ---
using DFieldMemTor1_host = FieldMemTor1_host<double>;
using DFieldMemTor2_host = FieldMemTor2_host<double>;
using DFieldMemTor3_host = FieldMemTor3_host<double>;
using DFieldMemTor12_host = FieldMemTor12_host<double>;
using DFieldMemTor123_host = FieldMemTor123_host<double>;

// ----- Field on host ------
using DFieldTor1_host = FieldTor1_host<double>;
using DFieldTor2_host = FieldTor2_host<double>;
using DFieldTor3_host = FieldTor3_host<double>;
using DFieldTor12_host = FieldTor12_host<double>;
using DFieldTor123_host = FieldTor123_host<double>;

// ----- ConstField on host --
using DConstFieldTor1_host = ConstFieldTor1_host<double>;
using DConstFieldTor2_host = ConstFieldTor2_host<double>;
using DConstFieldTor3_host = ConstFieldTor3_host<double>;
using DConstFieldTor12_host = ConstFieldTor12_host<double>;
using DConstFieldTor123_host = ConstFieldTor123_host<double>;

//-----------------------------------------------------
// Define all VectorField types for each IdxRange
//-----------------------------------------------------

// ----- VectorFieldMem ------
template <class ElementType, class... Dims>
using VectorFieldMemTor1 = VectorFieldMem<ElementType, IdxRangeTor1, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMemTor2 = VectorFieldMem<ElementType, IdxRangeTor2, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMemTor3 = VectorFieldMem<ElementType, IdxRangeTor3, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMemTor12 = VectorFieldMem<ElementType, IdxRangeTor12, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMemTor123 = VectorFieldMem<ElementType, IdxRangeTor123, VectorIndexSet<Dims...>>;

// ----- VectorField ---------
template <class ElementType, class... Dims>
using VectorFieldTor1 = VectorField<ElementType, IdxRangeTor1, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldTor2 = VectorField<ElementType, IdxRangeTor2, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldTor3 = VectorField<ElementType, IdxRangeTor3, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldTor12 = VectorField<ElementType, IdxRangeTor12, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldTor123 = VectorField<ElementType, IdxRangeTor123, VectorIndexSet<Dims...>>;

// ----- VectorConstField ----
template <class ElementType, class... Dims>
using VectorConstFieldTor1 = VectorConstField<ElementType, IdxRangeTor1, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorConstFieldTor2 = VectorConstField<ElementType, IdxRangeTor2, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorConstFieldTor3 = VectorConstField<ElementType, IdxRangeTor3, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorConstFieldTor12 = VectorConstField<ElementType, IdxRangeTor12, VectorIndexSet<Dims...>>;
template <class ElementType, class... Dims>
using VectorConstFieldTor123
        = VectorConstField<ElementType, IdxRangeTor123, VectorIndexSet<Dims...>>;

// ----- VectorFieldMem on host ---
template <class ElementType, class... Dims>
using VectorFieldMemTor1_host = host_t<VectorFieldMemTor1<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMemTor2_host = host_t<VectorFieldMemTor2<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMemTor3_host = host_t<VectorFieldMemTor3<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMemTor12_host = host_t<VectorFieldMemTor12<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldMemTor123_host = host_t<VectorFieldMemTor123<ElementType, Dims...>>;

// ----- VectorField on host ------
template <class ElementType, class... Dims>
using VectorFieldTor1_host = host_t<VectorFieldTor1<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldTor2_host = host_t<VectorFieldTor2<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldTor3_host = host_t<VectorFieldTor3<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldTor12_host = host_t<VectorFieldTor12<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorFieldTor123_host = host_t<VectorFieldTor123<ElementType, Dims...>>;

// ----- VectorConstField on host --
template <class ElementType, class... Dims>
using VectorConstFieldTor1_host = host_t<VectorConstFieldTor1<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorConstFieldTor2_host = host_t<VectorConstFieldTor2<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorConstFieldTor3_host = host_t<VectorConstFieldTor3<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorConstFieldTor12_host = host_t<VectorConstFieldTor12<ElementType, Dims...>>;
template <class ElementType, class... Dims>
using VectorConstFieldTor123_host = host_t<VectorConstFieldTor123<ElementType, Dims...>>;

//-----------------------------------------------------
// Define all VectorField types on doubles for each IdxRange
//-----------------------------------------------------

// ----- VectorFieldMem ------
template <class... Dims>
using DVectorFieldMemTor1 = VectorFieldMemTor1<double, Dims...>;
template <class... Dims>
using DVectorFieldMemTor2 = VectorFieldMemTor2<double, Dims...>;
template <class... Dims>
using DVectorFieldMemTor3 = VectorFieldMemTor3<double, Dims...>;
template <class... Dims>
using DVectorFieldMemTor12 = VectorFieldMemTor12<double, Dims...>;
template <class... Dims>
using DVectorFieldMemTor123 = VectorFieldMemTor123<double, Dims...>;

// ----- VectorField ---------
template <class... Dims>
using DVectorFieldTor1 = VectorFieldTor1<double, Dims...>;
template <class... Dims>
using DVectorFieldTor2 = VectorFieldTor2<double, Dims...>;
template <class... Dims>
using DVectorFieldTor3 = VectorFieldTor3<double, Dims...>;
template <class... Dims>
using DVectorFieldTor12 = VectorFieldTor12<double, Dims...>;
template <class... Dims>
using DVectorFieldTor123 = VectorFieldTor123<double, Dims...>;

// ----- VectorConstField ----
template <class... Dims>
using DVectorConstFieldTor1 = VectorConstFieldTor1<double, Dims...>;
template <class... Dims>
using DVectorConstFieldTor2 = VectorConstFieldTor2<double, Dims...>;
template <class... Dims>
using DVectorConstFieldTor3 = VectorConstFieldTor3<double, Dims...>;
template <class... Dims>
using DVectorConstFieldTor12 = VectorConstFieldTor12<double, Dims...>;
template <class... Dims>
using DVectorConstFieldTor123 = VectorConstFieldTor123<double, Dims...>;

// ----- VectorFieldMem on host ---
template <class... Dims>
using DVectorFieldMemTor1_host = VectorFieldMemTor1_host<double, Dims...>;
template <class... Dims>
using DVectorFieldMemTor2_host = VectorFieldMemTor2_host<double, Dims...>;
template <class... Dims>
using DVectorFieldMemTor3_host = VectorFieldMemTor3_host<double, Dims...>;
template <class... Dims>
using DVectorFieldMemTor12_host = VectorFieldMemTor12_host<double, Dims...>;
template <class... Dims>
using DVectorFieldMemTor123_host = VectorFieldMemTor123_host<double, Dims...>;

// ----- VectorField on host ------
template <class... Dims>
using DVectorFieldTor1_host = VectorFieldTor1_host<double, Dims...>;
template <class... Dims>
using DVectorFieldTor2_host = VectorFieldTor2_host<double, Dims...>;
template <class... Dims>
using DVectorFieldTor3_host = VectorFieldTor3_host<double, Dims...>;
template <class... Dims>
using DVectorFieldTor12_host = VectorFieldTor12_host<double, Dims...>;
template <class... Dims>
using DVectorFieldTor123_host = VectorFieldTor123_host<double, Dims...>;

// ----- VectorConstField on host --
template <class... Dims>
using DVectorConstFieldTor1_host = VectorConstFieldTor1_host<double, Dims...>;
template <class... Dims>
using DVectorConstFieldTor2_host = VectorConstFieldTor2_host<double, Dims...>;
template <class... Dims>
using DVectorConstFieldTor3_host = VectorConstFieldTor3_host<double, Dims...>;
template <class... Dims>
using DVectorConstFieldTor12_host = VectorConstFieldTor12_host<double, Dims...>;
template <class... Dims>
using DVectorConstFieldTor123_host = VectorConstFieldTor123_host<double, Dims...>;
