# SPDX-License-Identifier: MIT

add_library("fluidmoments_tokamaxi" STATIC
    fluid_moments.cpp
)

target_include_directories("fluidmoments_tokamaxi"
    PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}"
)

target_link_libraries("fluidmoments_tokamaxi"
    PUBLIC
        DDC::core
        gslx::quadrature
        gslx::speciesinfo
        gyselax::geometry_tokamaxi
)

add_library("gyselax::fluidmoments_tokamaxi" ALIAS "fluidmoments_tokamaxi")
