# SPDX-License-Identifier: MIT

add_library("geometry_stellarator" INTERFACE)
target_include_directories("geometry_stellarator"
    INTERFACE
        "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>"
)
target_link_libraries("geometry_stellarator" INTERFACE
    DDC::core
    gyselalibxx::data_types
    gyselalibxx::mpi_parallelisation
    gyselalibxx::polar_splines
    gyselalibxx::speciesinfo
    gyselax::spline_helpers
    gyselax::geometry_tokamaxi
)
add_library("gyselax::geometry_stellarator" ALIAS "geometry_stellarator")
