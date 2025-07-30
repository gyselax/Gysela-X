# Usage

In order to be able to launch the simulation and use the diagnostics class, follow these instructions: 
```bash
cd processing/initialisation
python gyselaX_init.py -o quantities.h5
mv *.h5 ../..
cd ../..
./build/simulations/Gysela-TokamAxi/Gysela-TokamAxi --dump-config config.yaml
./build/simulations/Gysela-TokamAxi/Gysela-TokamAxi config.yaml
cd processing/diagnostics
python group_fdistribu_datasets.py ../.. ../../quantities.h5
python example.py --data_tor2 quantities.h5 --str_select "species=0,tor1=0,tor2=0" --data_tor3 quantities_wtor3.h5
```

Modify examples.py in order to remove the part concerning the 3D python diagnostics if no dataset including tor3 was generated (here named 'quantities_wtor3.h5').
