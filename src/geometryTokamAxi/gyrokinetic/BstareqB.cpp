// SPDX-License-Identifier: MIT

#include <ddc/ddc.hpp>

#include "BstareqB.hpp"

BstarEqB::BstarEqB(DConstFieldTor2D magnetic_field) : IBstar(magnetic_field) {}


void BstarEqB::operator()(DFieldSpTor2DVpar const Bstar_s) const
{
    IdxRangeSpTor2DVpar idxrange_Bstar(get_idx_range(Bstar_s));
    ddc::parallel_for_each(
            Kokkos::DefaultExecutionSpace(),
            idxrange_Bstar,
            KOKKOS_CLASS_LAMBDA(IdxSpTor2DVpar const idx_Bstar) {
                Bstar_s(idx_Bstar) = (*this)(idx_Bstar);
            });
}
