# SPDX-License-Identifier: MIT

add_library("geometry_stellarator" INTERFACE)
target_include_directories("geometry_stellarator"
    INTERFACE
        "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>"
)
target_link_libraries("geometry_stellarator" INTERFACE
    DDC::core
    gslx::data_types
    gslx::mpi_parallelisation
    gslx::polar_splines
    gslx::speciesinfo
    gyselax::spline_extrapolation
    gyselax::geometry_tokamaxi
)
add_library("gyselax::geometry_stellarator" ALIAS "geometry_stellarator")
