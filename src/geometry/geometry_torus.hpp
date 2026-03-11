// SPDX-License-Identifier: MIT
#pragma once

#include "coordinates_torus.hpp"
#include "non_uniform_interpolation_points.hpp"

struct GridTor1 : NonUniformGridBase<Tor1>
{
};
struct GridTor2 : NonUniformGridBase<Tor2>
{
};
struct GridTor3 : NonUniformGridBase<Tor3>
{
};

//-----------------------------------------------------
// Define useful IdxRange
//-----------------------------------------------------

using IdxRangeTor1 = IdxRange<GridTor1>;
using IdxRangeTor2 = IdxRange<GridTor2>;
using IdxRangeTor3 = IdxRange<GridTor3>;
using IdxRangeTor12 = IdxRange<GridTor1, GridTor2>;
using IdxRangeTor123 = IdxRange<GridTor1, GridTor2, GridTor3>;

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

// Device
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

// Host
template <class ElementType>
using FieldMemTor1_host = host_t<FieldMem<ElementType, IdxRangeTor1>>;
template <class ElementType>
using FieldMemTor2_host = host_t<FieldMem<ElementType, IdxRangeTor2>>;
template <class ElementType>
using FieldMemTor3_host = host_t<FieldMem<ElementType, IdxRangeTor3>>;
template <class ElementType>
using FieldMemTor12_host = host_t<FieldMem<ElementType, IdxRangeTor12>>;
template <class ElementType>
using FieldMemTor123_host = host_t<FieldMem<ElementType, IdxRangeTor123>>;

template <class ElementType>
using FieldTor1_host = host_t<Field<ElementType, IdxRangeTor1>>;
template <class ElementType>
using FieldTor2_host = host_t<Field<ElementType, IdxRangeTor2>>;
template <class ElementType>
using FieldTor3_host = host_t<Field<ElementType, IdxRangeTor3>>;
template <class ElementType>
using FieldTor12_host = host_t<Field<ElementType, IdxRangeTor12>>;
template <class ElementType>
using FieldTor123_host = host_t<Field<ElementType, IdxRangeTor123>>;

template <class ElementType>
using ConstFieldTor1_host = host_t<ConstField<ElementType, IdxRangeTor1>>;
template <class ElementType>
using ConstFieldTor2_host = host_t<ConstField<ElementType, IdxRangeTor2>>;
template <class ElementType>
using ConstFieldTor3_host = host_t<ConstField<ElementType, IdxRangeTor3>>;
template <class ElementType>
using ConstFieldTor12_host = host_t<ConstField<ElementType, IdxRangeTor12>>;
template <class ElementType>
using ConstFieldTor123_host = host_t<ConstField<ElementType, IdxRangeTor123>>;

//-----------------------------------------------------
// Define all Field types on doubles for each IdxRange
//-----------------------------------------------------

// Device
using DFieldMemTor1 = FieldMemTor1<double>;
using DFieldMemTor2 = FieldMemTor2<double>;
using DFieldMemTor3 = FieldMemTor3<double>;
using DFieldMemTor12 = FieldMemTor12<double>;
using DFieldMemTor123 = FieldMemTor123<double>;

using DFieldTor1 = FieldTor1<double>;
using DFieldTor2 = FieldTor2<double>;
using DFieldTor3 = FieldTor3<double>;
using DFieldTor12 = FieldTor12<double>;
using DFieldTor123 = FieldTor123<double>;

using DConstFieldTor1 = ConstFieldTor1<double>;
using DConstFieldTor2 = ConstFieldTor2<double>;
using DConstFieldTor3 = ConstFieldTor3<double>;
using DConstFieldTor12 = ConstFieldTor12<double>;
using DConstFieldTor123 = ConstFieldTor123<double>;

// Host
using DFieldMemTor1_host = FieldMemTor1_host<double>;
using DFieldMemTor2_host = FieldMemTor2_host<double>;
using DFieldMemTor3_host = FieldMemTor3_host<double>;
using DFieldMemTor12_host = FieldMemTor12_host<double>;
using DFieldMemTor123_host = FieldMemTor123_host<double>;

using DFieldTor1_host = FieldTor1_host<double>;
using DFieldTor2_host = FieldTor2_host<double>;
using DFieldTor3_host = FieldTor3_host<double>;
using DFieldTor12_host = FieldTor12_host<double>;
using DFieldTor123_host = FieldTor123_host<double>;

using DConstFieldTor1_host = ConstFieldTor1_host<double>;
using DConstFieldTor2_host = ConstFieldTor2_host<double>;
using DConstFieldTor3_host = ConstFieldTor3_host<double>;
using DConstFieldTor12_host = ConstFieldTor12_host<double>;
using DConstFieldTor123_host = ConstFieldTor123_host<double>;
