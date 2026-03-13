// SPDX-License-Identifier: MIT
#pragma once

#include "coordinates_velocity.hpp"
#include "ddc_aliases.hpp"

struct GridVpar : UniformGridBase<Vpar>
{
};
struct GridMu : UniformGridBase<Mu>
{
};

//-----------------------------------------------------
// Define useful IdxRange
//-----------------------------------------------------

using IdxRangeVpar = IdxRange<GridVpar>;
using IdxRangeMu = IdxRange<GridMu>;
using IdxRangeVparMu = IdxRange<GridVpar, GridMu>;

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

// Device
template <class ElementType>
using FieldMemVpar = FieldMem<ElementType, IdxRangeVpar>;
template <class ElementType>
using FieldMemMu = FieldMem<ElementType, IdxRangeMu>;
template <class ElementType>
using FieldMemVparMu = FieldMem<ElementType, IdxRangeVparMu>;

template <class ElementType>
using FieldVpar = Field<ElementType, IdxRangeVpar>;
template <class ElementType>
using FieldMu = Field<ElementType, IdxRangeMu>;
template <class ElementType>
using FieldVparMu = Field<ElementType, IdxRangeVparMu>;

template <class ElementType>
using ConstFieldVpar = ConstField<ElementType, IdxRangeVpar>;
template <class ElementType>
using ConstFieldMu = ConstField<ElementType, IdxRangeMu>;
template <class ElementType>
using ConstFieldVparMu = ConstField<ElementType, IdxRangeVparMu>;

// Host
template <class ElementType>
using FieldMemVpar_host = host_t<FieldMem<ElementType, IdxRangeVpar>>;
template <class ElementType>
using FieldMemMu_host = host_t<FieldMem<ElementType, IdxRangeMu>>;
template <class ElementType>
using FieldMemVparMu_host = host_t<FieldMem<ElementType, IdxRangeVparMu>>;

template <class ElementType>
using FieldVpar_host = host_t<Field<ElementType, IdxRangeVpar>>;
template <class ElementType>
using FieldMu_host = host_t<Field<ElementType, IdxRangeMu>>;
template <class ElementType>
using FieldVparMu_host = host_t<Field<ElementType, IdxRangeVparMu>>;

template <class ElementType>
using ConstFieldVpar_host = host_t<ConstField<ElementType, IdxRangeVpar>>;
template <class ElementType>
using ConstFieldMu_host = host_t<ConstField<ElementType, IdxRangeMu>>;
template <class ElementType>
using ConstFieldVparMu_host = host_t<ConstField<ElementType, IdxRangeVparMu>>;

//-----------------------------------------------------
// Define all Field types on doubles for each IdxRange
//-----------------------------------------------------

// Device
using DFieldMemVpar = FieldMemVpar<double>;
using DFieldMemMu = FieldMemMu<double>;
using DFieldMemVparMu = FieldMemVparMu<double>;

using DFieldVpar = FieldVpar<double>;
using DFieldMu = FieldMu<double>;
using DFieldVparMu = FieldVparMu<double>;

using DConstFieldVpar = ConstFieldVpar<double>;
using DConstFieldMu = ConstFieldMu<double>;
using DConstFieldVparMu = ConstFieldVparMu<double>;

// Host
using DFieldMemVpar_host = FieldMemVpar_host<double>;
using DFieldMemMu_host = FieldMemMu_host<double>;
using DFieldMemVparMu_host = FieldMemVparMu_host<double>;

using DFieldVpar_host = FieldVpar_host<double>;
using DFieldMu_host = FieldMu_host<double>;
using DFieldVparMu_host = FieldVparMu_host<double>;

using DConstFieldVpar_host = ConstFieldVpar_host<double>;
using DConstFieldMu_host = ConstFieldMu_host<double>;
using DConstFieldVparMu_host = ConstFieldVparMu_host<double>;
