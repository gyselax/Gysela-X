# Gysela-X++ 

This repository will contain all semi-Lagrangian kinetic simulations for plasma turbulence. The idea is to extend the capabilities of the GYSELA code [^GYSELA] to exascale architecture and more physics.
The simulations are built using the gyselalibxx library [^gyselalibxx]. The objective is to built a framework for exascale simulations that will contain:
- Gysela-TokamAxi
- Gysela-Tokamak
- Gysela-Stellarator

## Installing

## Building

```
cmake -S . -B build -DCMAKE_TOOLCHAIN_FILE=toolchains/<MACHINE>/toolchain.cmake
cmake --build build -j 4
cmake --install build
```

## Running

```
```

***
[^GYSELA]: https://gyselax.github.io/

[^gyselalibxx]: https://github.com/gyselax/gyselalibxx

