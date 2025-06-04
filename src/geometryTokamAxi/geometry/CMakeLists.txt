# SPDX-License-Identifier: MIT

add_library("geometry_tokamaxi" INTERFACE)
target_include_directories("geometry_tokamaxi"
    INTERFACE
        "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>"
)
target_link_libraries("geometry_tokamaxi" INTERFACE
    DDC::core
    gslx::data_types
    gslx::polar_splines
    gslx::speciesinfo
    gslx::mpi_parallelisation
)
add_library("gyselax::geometry_tokamaxi" ALIAS "geometry_tokamaxi")

