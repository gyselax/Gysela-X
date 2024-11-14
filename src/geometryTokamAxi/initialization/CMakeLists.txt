# SPDX-License-Identifier: MIT

add_library("initialization_tokamaxi_tmp" STATIC
    maxwellianequilibrium.cpp
)

target_include_directories("initialization_tokamaxi_tmp"
    PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}"
)

target_link_libraries("initialization_tokamaxi_tmp"
    PUBLIC
        DDC::DDC
        gslx::speciesinfo
        gslx::geometry_tokamaxi_tmp
)

add_library("gslx::initialization_tokamaxi_tmp" ALIAS "initialization_tokamaxi_tmp")
