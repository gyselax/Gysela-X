init_forTokamAxi.py: Create an initial TokamAxi file for GyselaX

`python init_forTokamAxi.py --help` for help
or
`python init_forTokamAxi.py`
which is equivalent to:
`python init_forTokamAxi.py -i input_examples/input_params_forTokamAxi.yaml`
or
`python init_forTokamAxi.py -i input_examples/input_params_forTokamAxi.yaml -o GyselaX_TokamAxi_00000.nc`

By default the results is saved in NetCDF format. If you want to save the results in HDF5 format you have to specify an '.h5' extension for the output file name as for instance:
`python init_forTokamAxi.py -i <YAMLinputFileName> -o GyselaX_TokamAxi_00000.h5`

You can activate the generation of graphs by adding the option "-p" when calling init_forTokamAxi.py
`python init_forTokamAxi.py -i <YAMLinputFileName> -o GyselaX_TokamAxi_00000.h5 -p`
