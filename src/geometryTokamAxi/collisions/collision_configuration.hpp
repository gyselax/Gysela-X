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
    using IdxRangeThetaRType = IdxRange<GridThetaType, GridRType>;
    /**
     * @brief Sp,Vpar index range.
     * TODO(Etienne M): Change that when the simulation ends up using
     * Sp,R,Theta,Vpar,Mu.
     */
    using IdxRangeSpThetaRVparType = IdxRange<GridSpType, GridThetaType, GridRType, GridVparType>;
    /**
     * @brief Distribution function index range.
     * TODO(Etienne M): Change that when the simulation ends up using
     * Sp,R,Theta,Vpar,Mu.
     */
    using IdxRangeDistributionFunctionType
            = IdxRange<GridSpType, GridThetaType, GridRType, GridVparType, GridMuType>;

    /**
     * @brief Container for the operator input data.
     */
    using CollisionConfigurationDataType = detail::CollisionConfigurationData<
            IdxRangeDistributionFunctionType,
            GridSpType,
            GridPhiType,
            GridThetaType,
            GridRType,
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
     * slice.
     * @param[in] Bstar_s Bstar defined on the coordinates
     * (species,r,theta,theta,vpar).
     * @param[in] rpeak rpeak the radial reference position r = rpeak.
     * @param[in] q_rpeak q_rpeak the safety factor value at r = rpeak.
     * @param[in] R0 R0 the major radius at the magnetic axis.
     */
    CollisionConfiguration(
            PC_tree_t const& yaml_input_file,
            IdxRangeDistributionFunctionType index_range_fdistribution,
            DConstField<IdxRangeMuType> coeff_intdmu,
            DConstField<IdxRangeVparType> coeff_intdvpar,
            DConstField<IdxRangeThetaRType> B_norm,
            DConstField<IdxRangeSpThetaRVparType> Bstar_s,
            double rpeak,
            double q_rpeak,
            double R0)
        : m_operator_quantities {
                yaml_input_file,
                index_range_fdistribution,
                coeff_intdmu,
                coeff_intdvpar}
    {
        do_configuration_data_initialisation(
                B_norm,
                Bstar_s,
                rpeak,
                q_rpeak,
                R0,
                PCpp_double(yaml_input_file, ".Collisions.nustar0_rpeak"));
    }

    /**
     * @brief Can be used to obtain the quantities the operator needs for its
     * initialization, modification is not authorized.
     * TODO(Etienne M): AFAIK, the DFieldMem behave like pointers, we may need
     * accessors to enforce constness propagation.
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
     * @param[in] rpeak the radial reference position r = rpeak
     * @param[in] q_rpeak the safety factor value at r = rpeak
     * @param[in] R0 the major radius at the magnetic axis
     * @param[in] nustar0_rpeak the value of nustar at r = rpeak
     */
    void do_configuration_data_initialisation(
            DConstField<IdxRangeThetaRType> input_B_norm,
            DConstField<IdxRangeSpThetaRVparType> input_Bstar_s,
            double rpeak,
            double q_rpeak,
            double R0,
            double nustar0_rpeak)
    {
        {
            CollisionConfigurationDataType::transpose_replicate_deep_copy(
                    get_field(m_operator_quantities.m_B_norm_allocation),
                    input_B_norm);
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
        }

        {
            /* Computation of the radial profile of AD
             *  @f[ AD(rpeak) = \sqrt(2)*eps_rpeak^(3/2)/(q_rpeak R0)*nustar0_rpeak @f]
             * where R0, q_rpeak, nustar0_rpeak are given as input data and
             * eps_rpeak = eps(rpeak) with eps(r) = r/R0 is the aspect ratio.
            */
            double const eps_rpeak = rpeak / R0;
            double const coeff_AD_rpeak = std::sqrt(2.0) * eps_rpeak * std::sqrt(eps_rpeak)
                                          * nustar0_rpeak / (q_rpeak * R0);

            /* [TODO] According to Peter D., the places where coeff_AD is needed
             * can resynthesise the quantities from a scalar and some other
             * fields that koliop is already aware of. This change has not
             * landed in Gysela Fortran yet. For koliop to make do with a scalar
             * and not a radial profile, it would require koliop to modify its
             * interface and the Cpar koliop operator computation to be modified
             * slightly. For now, the uniform coeff_AD_rpeak is applied to
             * produce a koliop compatible radial profile.
             */
            ddc::parallel_fill(
                    Kokkos::DefaultExecutionSpace(),
                    get_field(m_operator_quantities.m_coeff_AD_allocation),
                    coeff_AD_rpeak);
        }

        Kokkos::fence();
    }

    /**
     * @brief Container for the arrays the quantities the operator needs.
     */
    CollisionConfigurationDataType m_operator_quantities;
};
