# SPDX-License-Identifier: MIT

add_library("geometry_tokamaxi" INTERFACE)
target_include_directories("geometry_tokamaxi"
    INTERFACE
        "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>"
)
target_link_libraries("geometry_tokamaxi" INTERFACE
    DDC::core
    gyselalibxx::data_types
    gyselalibxx::mpi_parallelisation
    gyselalibxx::polar_splines
    gyselalibxx::speciesinfo
    gyselax::coord_transformations_tokamaxi
    gyselax::geometry_gyselax
    gyselax::spline_helpers
)
add_library("gyselax::geometry_tokamaxi" ALIAS "geometry_tokamaxi")

