// SPDX-License-Identifier: MIT

#pragma once

#include <paraconf.h>

#include "collision_common_configuration.hpp"
#include "geometry_tokamaxi.hpp"
#include "paraconfpp.hpp"

/**
 * @brief Class to collect information to initialise the collision operator for a TokamAxi geometry.
 */
class CollisionConfigurationSpTor2DV2D
{
public:
    /**
     * @brief Distribution function index range, define the distribution function layout (layout right).
     */
    using IdxRangeDistributionFunctionType
            = IdxRange<Species, GridTor1, GridTor2, GridVpar, GridMu>;

    /**
     * @brief Container for the operator input data.
     */
    using CollisionConfigurationDataType = detail::CollisionConfigurationData<
            IdxRangeDistributionFunctionType,
            detail::InternalSpoofGridTor3,
            GridTor2,
            GridTor1,
            GridVpar,
            GridMu>;

public:
    /**
     * @brief The constructor for the CollisionConfigurationSpTor2DV2D class.
     *
     * @param yaml_input_file yaml namelist file object.
     * @param index_range_fdistribution index range of the whole distribution
     * function.
     * @param coeff_intdmu quadrature coefficients.
     * @param coeff_intdvpar quadrature coefficients.
     * @param[in] B_norm The norm of the magnetic field defined over the polar
     * (r,theta) slice.
     * @param[in] Bstar_s Bstar defined on the coordinates
     * (species,r,theta,vpar).
     */
    CollisionConfigurationSpTor2DV2D(
            PC_tree_t const& yaml_input_file,
            IdxRangeDistributionFunctionType index_range_fdistribution,
            DConstField<IdxRange<GridMu>> coeff_intdmu,
            DConstField<IdxRange<GridVpar>> coeff_intdvpar,
            DConstField<IdxRange<GridTor1, GridTor2>> B_norm,
            DConstField<IdxRange<Species, GridTor1, GridTor2, GridVpar>> Bstar_s)
        : m_operator_quantities {
                yaml_input_file,
                index_range_fdistribution,
                coeff_intdmu,
                coeff_intdvpar}
    {
        CollisionConfigurationDataType::transpose_replicate_deep_copy(
                get_field(m_operator_quantities.m_B_norm_allocation),
                B_norm);

        CollisionConfigurationDataType::transpose_replicate_deep_copy(
                get_field(m_operator_quantities.m_Bstar_s_allocation),
                Bstar_s);
        ddc::parallel_fill(
                Kokkos::DefaultExecutionSpace(),
                get_field(m_operator_quantities.m_coeff_AD_allocation),
                m_operator_quantities.m_nu_ref * Kokkos::sqrt(2.0));
        Kokkos::fence();
    }

    /**
     * @brief Can be used to obtain the quantities the operator needs for its
     * initialisation, modification is not authorised.
     *
     * @return const CollisionConfigurationDataType&
     */
    const CollisionConfigurationDataType& configuration() const
    {
        return m_operator_quantities;
    }

protected:
    /**
     * @brief Container for the arrays the quantities the operator needs.
     */
    CollisionConfigurationDataType m_operator_quantities;
};
