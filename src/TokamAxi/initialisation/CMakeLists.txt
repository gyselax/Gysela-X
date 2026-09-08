# SPDX-License-Identifier: MIT

add_library("initialisation_tokamaxi" STATIC
    maxwellianequilibrium.cpp
)

target_include_directories("initialisation_tokamaxi"
    PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}"
)

target_link_libraries("initialisation_tokamaxi"
    PUBLIC
        DDC::core
        gyselalibxx::speciesinfo
        gyselax::geometry_tokamaxi
)

add_library("gyselax::initialisation_tokamaxi" ALIAS "initialisation_tokamaxi")
