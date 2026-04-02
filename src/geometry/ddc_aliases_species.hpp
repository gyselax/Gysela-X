// SPDX-License-Identifier: MIT
#pragma once
#include <ddc/ddc.hpp>

#include "ddc_aliases.hpp"
#include "ddc_helper.hpp"
#include "species_info.hpp"
#include "vector_field.hpp"
#include "vector_field_mem.hpp"

//-----------------------------------------------------
//VG// [TODO] Put in species_info.hpp
//-----------------------------------------------------
template <class ElementType>
using FieldMemSp_host = host_t<FieldMem<ElementType, IdxRangeSp>>;
using DFieldMemSp_host = FieldMemSp_host<double>;
using IFieldMemSp_host = FieldMemSp_host<int>;

template <class ElementType>
using ConstFieldSp_host = host_t<ConstField<ElementType, IdxRangeSp>>;
using DConstFieldSp_host = ConstFieldSp_host<double>;

template <class ElementType>
using FieldSp_host = host_t<Field<ElementType, IdxRangeSp>>;
using DFieldSp_host = FieldSp_host<double>;
