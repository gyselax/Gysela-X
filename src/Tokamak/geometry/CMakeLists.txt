# SPDX-License-Identifier: MIT

add_library("geometry_tokamak" INTERFACE)
target_include_directories("geometry_tokamak"
    INTERFACE
        "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>"
)
target_link_libraries("geometry_tokamak" INTERFACE
    DDC::core
    gyselalibxx::data_types
    gyselalibxx::mpi_parallelisation
    gyselalibxx::polar_splines
    gyselalibxx::speciesinfo
    gyselax::geometry_gyselax
    gyselax::spline_helpers
    gyselax::geometry_tokamaxi
)
add_library("gyselax::geometry_tokamak" ALIAS "geometry_tokamak")

