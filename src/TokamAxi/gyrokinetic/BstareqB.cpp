// SPDX-License-Identifier: MIT

#include <ddc/ddc.hpp>

#include "BstareqB.hpp"

BstarEqB::BstarEqB(DConstFieldTor2D magnetic_field) : IBstar(magnetic_field) {}


void BstarEqB::operator()(DFieldSpTor2DVpar const Bstar_s) const
{
    IdxRangeSpTor2DVpar idxrange_Bstar(get_idx_range(Bstar_s));
    DConstFieldTor2D magnetic_field_proxy = m_magnetic_field;
    const std::source_location location = std::source_location::current();
    ddc::parallel_for_each(
            location.function_name(),
            Kokkos::DefaultExecutionSpace(),
            idxrange_Bstar,
            KOKKOS_LAMBDA(IdxSpTor2DVpar const idx_Bstar) {
                Bstar_s(idx_Bstar) = BstarEqB::compute_bstar(idx_Bstar, magnetic_field_proxy);
            });
}
