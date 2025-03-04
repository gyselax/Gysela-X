// SPDX-License-Identifier: MIT

#include <ddc/ddc.hpp>

#include "BstareqB.hpp"

BstarEqB::BstarEqB(DFieldTor2D const magnetic_field)
    : m_magnetic_field(get_idx_range(magnetic_field))
{
    ddc::parallel_deepcopy(m_magnetic_field, magnetic_field);
}

DFieldSpTor2DVpar BstarEqB::operator()(DFieldSpTor2DVpar const Bstar_s) const
{
    IdxRangeSpTor2DVpar idxrange_Bstar(get_idx_range(Bstar_s));
    ddc::parallel_for_each(
            Kokkos::DefaultExecutionSpace(),
            idxrange_Bstar,
            KOKKOS_LAMBDA(IdxSpTor2DVpar const idx_Bstar) {
                IdxTor2D idx_tor2Dsplit(idx_Bstar);
                Bstar_s(idx_Bstar) = m_magnetic_field(idx_tor2Dsplit);
            });

    return Bstar_s;
}
