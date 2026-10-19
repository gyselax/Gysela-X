// SPDX-License-Identifier: MIT
/**
 * @brief Compute the divergence of a vector field in toroidal coordinates
 * (axisymmetric case).
 *
 * The divergence of a vector field @f$ \vec{v} @f$ given by its contravariant
 * components @f$ v^{\rho}, v^{\theta} @f$ in a curvilinear coordinate system
 * @f$ (\rho, \theta) @f$ is computed via the Piola-transformed formula:
 *
 * @f[
 *      \nabla \cdot \vec{v}
 *      = \frac{1}{\sqrt{g}}
 *        \left[
 *          \frac{\partial \left( \sqrt{g}\, v^{\rho} \right)}{\partial \rho}
 *        + \frac{\partial \left( \sqrt{g}\, v^{\theta} \right)}{\partial \theta}
 *        \right],
 * @f]
 *
 * where @f$ g @f$ is the determinant of the metric tensor (so that
 * @f$ \sqrt{g} @f$ is the Jacobian of the coordinate transformation).
 *
 * This formula holds for the **axisymmetric** case: the field and the mapping
 * are assumed independent of the toroidal angle @f$ \varphi @f$, i.e.
 * @f$ \partial / \partial \varphi = 0 @f$. As a result, the @f$ \varphi @f$
 * component of the divergence,
 * @f$ \partial \left( \sqrt{g}\, v^{\varphi} \right) / \partial \varphi @f$,
 * does not contribute and is omitted.
 */

#include "divergence_tokamaxi.hpp"
#include "geometry_tokamaxi.hpp"

DivergenceContravariantTokamAxi::DivergenceContravariantTokamAxi(
        IPartialDerivativeCreator<IdxRangeTor2D, Rho> const& creator_partial_derivative_rho,
        IPartialDerivativeCreator<IdxRangeTor2D, Theta> const& creator_partial_derivative_theta,
        DConstFieldTor2D jacobian)
    : m_creator_partial_derivative_rho(creator_partial_derivative_rho)
    , m_creator_partial_derivative_theta(creator_partial_derivative_theta)
    , m_jacobian(jacobian)
{
}

void DivergenceContravariantTokamAxi::operator()(
        DFieldTor2D div_func,
        DVectorConstField<IdxRangeTor2D, VectorIndexSet<Rho, Theta, Phi>> const& vec_contra) const
{
    DVectorFieldMem<IdxRangeTor2D, VectorIndexSet<Rho, Theta, Phi>>
            sqrt_g_vec_alloc("sqrt_g_vec", get_idx_range(vec_contra));
    DVectorField<IdxRangeTor2D, VectorIndexSet<Rho, Theta, Phi>> sqrt_g_vec
            = get_field(sqrt_g_vec_alloc);
    DConstFieldTor2D jacobian_proxy = m_jacobian;

    // Compute sqrt(g) * vec^i
    const std::source_location location = std::source_location::current();
    ddc::parallel_for_each(
            location.function_name(),
            Kokkos::DefaultExecutionSpace(),
            get_idx_range(vec_contra),
            KOKKOS_LAMBDA(IdxTor2D const idx) {
                double sqrt_g = jacobian_proxy(idx);
                ddcHelper::assign_vector_field_element(sqrt_g_vec, idx, sqrt_g * vec_contra(idx));
            });

    // Compute partial derivatives of (sqrt(g) * vec^i)
    DVectorFieldMem<IdxRangeTor2D, VectorIndexSet<Rho, Theta>>
            partial_sqrt_g_vec_alloc("partial_sqrt_g_vec", get_idx_range(vec_contra));
    DVectorField<IdxRangeTor2D, VectorIndexSet<Rho, Theta>> partial_sqrt_g_vec
            = get_field(partial_sqrt_g_vec_alloc);

    std::unique_ptr<IPartialDerivative<IdxRangeTor2D, Rho>> const ptr_d_sqrt_g_vec_rho_drho
            = m_creator_partial_derivative_rho.create_instance(
                    get_const_field(ddcHelper::get<Rho>(sqrt_g_vec)));
    IPartialDerivative<IdxRangeTor2D, Rho> const& op_d_sqrt_g_vec_rho_drho
            = *ptr_d_sqrt_g_vec_rho_drho;
    op_d_sqrt_g_vec_rho_drho(ddcHelper::get<Rho>(partial_sqrt_g_vec));

    std::unique_ptr<IPartialDerivative<IdxRangeTor2D, Theta>> const ptr_d_sqrt_g_vec_theta_dtheta
            = m_creator_partial_derivative_theta.create_instance(
                    get_const_field(ddcHelper::get<Theta>(sqrt_g_vec)));
    IPartialDerivative<IdxRangeTor2D, Theta> const& op_d_sqrt_g_vec_theta_dtheta
            = *ptr_d_sqrt_g_vec_theta_dtheta;
    op_d_sqrt_g_vec_theta_dtheta(ddcHelper::get<Theta>(partial_sqrt_g_vec));

    // Compute divergence
    ddc::parallel_for_each(
            location.function_name(),
            Kokkos::DefaultExecutionSpace(),
            get_idx_range(vec_contra),
            KOKKOS_LAMBDA(IdxTor2D const idx) {
                double sqrt_g = jacobian_proxy(idx);
                div_func(idx) = (ddcHelper::get<Rho>(partial_sqrt_g_vec)(idx)
                                 + ddcHelper::get<Theta>(partial_sqrt_g_vec)(idx))
                                / sqrt_g;
            });
}
