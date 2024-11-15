# SPDX-License-Identifier: MIT

add_executable(Gysela-TokamAxi gysela_tokamaxi.cpp)
target_link_libraries(Gysela-TokamAxi PUBLIC
  DDC::DDC
  DDC::PDI_Wrapper
  gslx::advection
  gslx::collisions
  gslx::geometry_tokamaxi_tmp
  gslx::interpolation
  gslx::io
  gslx::mpi_parallelisation
  gslx::paraconfpp
  gslx::quadrature
  gslx::speciesinfo
  gslx::timestepper
  gslx::utils

  PDI::pdi
  paraconf::paraconf
  )

install(TARGETS Gysela-TokamAxi)

