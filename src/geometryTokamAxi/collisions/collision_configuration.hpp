// SPDX-License-Identifier: MIT

#pragma once

#include <paraconf.h>

#include "collision_common_configuration.hpp"
#include "paraconfpp.hpp"

/**
 * @brief Class to collect information to initialise the collision operator for
 * a TokamAxi geometry.
 *
 * NOTE: Thanks to C++17 template constructor argument type deduction, we do not
 * need to give the 3 template arguments. Giving a correct
 * index_range_fdistribution is sufficient.
 */
template <class GridSp, class GridR, class GridTheta, class GridVpar, class GridMu>
class CollisionConfiguration
{
public:
    /**
     * @brief Mu grid.
     */
    using GridMuType = GridMu;
    /**
     * @brief Vpar grid.
     */
    using GridVparType = GridVpar;
    /**
     * @brief Theta grid.
     */
    using GridThetaType = GridTheta;
    /**
     * @brief R grid.
     */
    using GridRType = GridR;
    /**
     * @brief Phi grid.
     */
    using GridPhiType = detail::InternalSpoofGridPhi;
    /**
     * @brief Sp grid.
     */
    using GridSpType = GridSp;

    /**
     * @brief Mu index range.
     */
    using IdxRangeMuType = IdxRange<GridMuType>;
    /**
     * @brief Vpar index range.
     */
    using IdxRangeVparType = IdxRange<GridVparType>;
    /**
     * @brief Theta,R index range.
     * TODO(Etienne M): Change that when the simulation ends up using
     * Sp,R,Theta,Vpar,Mu.
     */
    using IdxRangeRThetaType = IdxRange<GridRType, GridThetaType>;
    /**
     * @brief Sp,Vpar index range.
     * TODO(Etienne M): Change that when the simulation ends up using
     * Sp,R,Theta,Vpar,Mu.
     */
    using IdxRangeSpRThetaVparType = IdxRange<GridSpType, GridRType, GridThetaType, GridVparType>;
    /**
     * @brief Distribution function index range.
     * TODO(Etienne M): Change that when the simulation ends up using
     * Sp,R,Theta,Vpar,Mu.
     */
    using IdxRangeDistributionFunctionType
            = IdxRange<GridSpType, GridRType, GridThetaType, GridVparType, GridMuType>;

    /**
     * @brief Container for the operator input data.
     */
    using CollisionConfigurationDataType = detail::CollisionConfigurationData<
            IdxRangeDistributionFunctionType,
            GridSpType,
            GridPhiType,
            GridRType,
            GridThetaType,
            GridVparType,
            GridMuType>;

public:
    /**
     * @brief The constructor for the CollisionConfiguration class.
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
    CollisionConfiguration(
            PC_tree_t const& yaml_input_file,
            IdxRangeDistributionFunctionType index_range_fdistribution,
            DConstField<IdxRangeMuType> coeff_intdmu,
            DConstField<IdxRangeVparType> coeff_intdvpar,
            DConstField<IdxRangeRThetaType> B_norm,
            DConstField<IdxRangeSpRThetaVparType> Bstar_s)
        : m_operator_quantities {
                yaml_input_file,
                index_range_fdistribution,
                coeff_intdmu,
                coeff_intdvpar}
    {
        do_configuration_data_initialisation(
                B_norm,
                Bstar_s,
                PCpp_double(yaml_input_file, ".Collisions.nu_ref"));
    }

    /**
     * @brief Can be used to obtain the quantities the operator needs for its
     * initialization, modification is not authorized.
     *
     * @return const CollisionConfigurationDataType&
     */
    const CollisionConfigurationDataType& configuration() const
    {
        return m_operator_quantities;
    }

protected:
    /**
     * @brief Does the initialization specific to this geometry.
     *
     * @param[in] input_B_norm
     * @param[in] input_Bstar_s
     * @param[in] nu_ref the collision reference value
     */
    void do_configuration_data_initialisation(
            DConstField<IdxRangeRThetaType> input_B_norm,
            DConstField<IdxRangeSpRThetaVparType> input_Bstar_s,
            double const nu_ref)
    {
        {
            CollisionConfigurationDataType::transpose_replicate_deep_copy(
                    get_field(m_operator_quantities.m_B_norm_allocation),
                    input_B_norm);
            //[DELETE: begin]
            IdxRangeRThetaType idxrange_B(get_idx_range(input_B_norm));
            ddc::parallel_for_each(
                    Kokkos::DefaultExecutionSpace(),
                    idxrange_B,
                    KOKKOS_LAMBDA(typename IdxRangeRThetaType::discrete_element_type idx) {
                        double diff = m_operator_quantities.m_B_norm_allocation(idx)
                                      - input_B_norm(idx);
                        if (diff > 0.) {
                            Kokkos::printf("error B = %lf\n", diff);
                        };
                    });
            //[DELETE: end]
        }

        {
            /* Koliop's Bstar_s is needed in a format layout different from the
             * rest of the code. It is needed in layout right
             * [sp, theta, r, vpar] where as the input is in [sp, vpar].
             * We simply iterate over [sp, theta, r, vpar] and copy the input
             * [sp, vpar] for every theta, r.
             */
            CollisionConfigurationDataType::transpose_replicate_deep_copy(
                    get_field(m_operator_quantities.m_Bstar_s_allocation),
                    input_Bstar_s);

            //[DELETE: begin]
            IdxRangeSpRThetaVparType idxrange_Bstar(get_idx_range(input_Bstar_s));
            ddc::parallel_for_each(
                    Kokkos::DefaultExecutionSpace(),
                    idxrange_Bstar,
                    KOKKOS_LAMBDA(typename IdxRangeSpRThetaVparType::discrete_element_type idx) {
                        double diff = input_Bstar_s(idx)
                                      - m_operator_quantities.m_Bstar_s_allocation(idx);
                        if (diff > 0.) {
                            Kokkos::printf("error Bstar_s = %lf\n", diff);
                        }
                    });
            //[DELETE: end]
        }

        {
            /* [TODO] According to P. Donnel, the coeff_AD value defined in Fortran code as 
             *  @f[ AD(rpeak) = \sqrt(2)*eps_rpeak^(3/2)/(q_rpeak R0)*nustar0_rpeak @f]
             * where R0, q_rpeak, nustar0_rpeak are given as input data and
             * eps_rpeak = eps(rpeak) with eps(r) = r/R0 is the aspect ratio.
             * can be replaced by a scalar fields that koliop is already aware of. This change has not
             * landed in Gysela Fortran yet. For koliop to make do with a scalar
             * and not a radial profile, it would require koliop to modify its
             * interface and the Cpar koliop operator computation to be modified
             * slightly. For now, the uniform coeff_AD_rpeak is applied to
             * produce a koliop compatible radial profile.
             */
            ddc::parallel_fill(
                    Kokkos::DefaultExecutionSpace(),
                    get_field(m_operator_quantities.m_coeff_AD_allocation),
                    nu_ref);

            //[DELETE: begin]
            IdxRange<GridRType> idxrange_AD(
                    get_idx_range(m_operator_quantities.m_coeff_AD_allocation));
            ddc::parallel_for_each(
                    Kokkos::DefaultExecutionSpace(),
                    idxrange_AD,
                    KOKKOS_LAMBDA(typename IdxRange<GridRType>::discrete_element_type idx) {
                        double diff = nu_ref - m_operator_quantities.m_coeff_AD_allocation(idx);
                        if (diff < 0.) {
                            Kokkos::printf("error nu_ref = %lf\n", diff);
                        }
                    });
            //[DELETE: end]
        }

        Kokkos::fence();
    }

    /**
     * @brief Container for the arrays the quantities the operator needs.
     */
    CollisionConfigurationDataType m_operator_quantities;
};
