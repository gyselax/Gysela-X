# SPDX-License-Identifier: MIT

add_executable(Gysela-Xpoint gysela_xpoint.cpp)
target_link_libraries(Gysela-Xpoint PUBLIC
  DDC::core
  DDC::pdi
  gyselax::geometry_tokamaxi
  gyselax::coord_transformations_tokamaxi
  PDI::pdi
  paraconf::paraconf
  )

install(TARGETS Gysela-Xpoint)

