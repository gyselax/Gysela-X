# SPDX-License-Identifier: MIT

add_executable(Gysela-Stellarator gysela_stellarator.cpp)
target_link_libraries(Gysela-Stellarator PUBLIC
  DDC::core
  DDC::pdi
  gyselalibxx::advection
  gyselalibxx::collisions
  gyselalibxx::interpolation
  gyselalibxx::io
  gyselalibxx::mpi_parallelisation
  gyselalibxx::paraconfpp
  gyselalibxx::pde_solvers
  gyselalibxx::quadrature
  gyselalibxx::speciesinfo
  gyselalibxx::timestepper
  gyselalibxx::utils
  gyselax::coord_transformations_stellarator
  gyselax::geometry_stellarator
  gyselax::math_tools
  gyselax::vlasov_gyselax
  gyselax::vlasov_stellarator
  gyselax::coord_transformations_gyselax
  gyselax::io_helpers

  PDI::PDI_C
  paraconf::paraconf
  )

install(TARGETS Gysela-Stellarator)
