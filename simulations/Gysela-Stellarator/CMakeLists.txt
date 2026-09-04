# SPDX-License-Identifier: MIT

add_executable(Gysela-Stellarator gysela_stellarator.cpp)
target_link_libraries(Gysela-Stellarator PUBLIC
  DDC::core
  DDC::pdi
  gslx::advection
  gslx::collisions
  gslx::interpolation
  gslx::io
  gslx::mpi_parallelisation
  gslx::paraconfpp
  gslx::pde_solvers
  gslx::quadrature
  gslx::speciesinfo
  gslx::timestepper
  gslx::utils
  gyselax::geometry_stellarator
  gyselax::vlasov_gyselax
  gyselax::collisions_tokamaxi 
  gyselax::time_integration_tokamaxi
  gyselax::io_helpers
  gyselax::coord_transformations_stellarator
# gyselax::fluidmoments_gyselax
#  gyselax::gyrokinetic_tokamaxi
#  gyselax::math_tools_tokamaxi
#  gyselax::poisson_tokamaxi

  PDI::PDI_C
  paraconf::paraconf
  )

install(TARGETS Gysela-Stellarator)
