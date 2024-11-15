# SPDX-License-Identifier: MIT

add_library("geometry_tokamaxi_tmp" INTERFACE)
target_include_directories("geometry_tokamaxi_tmp"
    INTERFACE
        "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>"
)
target_link_libraries("geometry_tokamaxi_tmp" INTERFACE
    DDC::DDC
    gslx::speciesinfo
    gslx::mpi_parallelisation
)
add_library("gslx::geometry_tokamaxi_tmp" ALIAS "geometry_tokamaxi_tmp")

