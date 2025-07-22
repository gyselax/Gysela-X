Folder that contains Python scripts to generate the input file (HDF5 or NetCDF) for Gysela-X++ initialisation, 
 i.e containing: the mesh, the magnetic configuration and the initial distribution function.
 - `func_culham_equilibrium.py`: all functions to define a Culham equilibrium
 - `init_culham_magnetconfig.py`: all functions to initialise the magnetic configuration (grid, breakpoints, geometry and magnetic field, ...) and generate the Xarray Dataset associated
 - `init_distribution_function.py`: all functions to initialise the distribution function as a Maxwellian and generate the Xarray Dataset associated
 - `gyselaX_init.py` is the main program that calls both the initialisation of the magnetic configuration and of the distribution function.

So, to create the initialisation file for Gysela-X++, you just need to use the command: 
`python gyselaX_init.py --help` for help
or
`python gyselaX_init.py`
which is equivalent to:
`python gyselaX_init.py -i input_examples/input_paramsTokamAxi_culham.yaml`
or
`python gyselaX_init.py -i input_examples/input_paramsTokamAxi_culham.yaml -o GyselaX_TokamAxi_00000.nc`

By default the results is saved in NetCDF format. If you want to save the results in HDF5 format you have to specify an '.h5' extension for the output file name as for instance:
`python gyselaX_init.py -i <YAMLinputFileName> -o GyselaX_TokamAxi_00000.h5`

You can activate the generation of figures by adding the option "-p" when calling `gyselaX_init.py`, i.e:
`python gyselaX_init.py -i <YAMLinputFileName> -o GyselaX_TokamAxi_00000.h5 -p`


Rk: This script `gyselaX_init.py` is generic for 2D axi-symmetric geometry or 3D tokamak geometry. For the Tokamak geometry, you can use the dedicated input file `input_examples/input_params_forTokamak.yaml` as for instance:
`python gyselaX_init.py -i  input_examples/input_params_forTokamak.yaml -o GyselaX_Tokamak_00000.nc -p`