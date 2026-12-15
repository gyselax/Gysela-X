# Gysela-X SimDB Tools
This directory contains tools for managing simulation manifests in **Gysela-X**. A manifest file is a YAML file that describes the inputs, outputs, and metadata of a Gysela-X simulation run. These manifests are designed to be **ingested into SimDB**.


## Available Tools

### `create_manifest.py`
A Python script to generate a **manifest file** for a Gysela-X simulation run. The manifest file includes:
- Simulation inputs (init_*.yaml, run_*.yaml, and pdi_*.yaml files used to do the simulation)
- Simulation outputs (the outputs files of the simulation)
- Metadata 

---

## Usage

### As a Standalone Script
You can run `create_manifest.py` directly:

```bash
python create_manifest.py \
  -u False \
  -s /path/to/simulation_directory \
  -i /path/to/init_*.yaml \
  -r /path/to/run_*.yaml \
  -p /path/to/pdi_*.yaml \
  -a simulation_alias \
  -uc "Your comment about the simulation"
```

---

### As a Command-Line Tool
After installing the `gyselax` package (from the `processing/` directory), you can use the `gys-simdb` command:

```bash
gys-simdb create-manifest \
  -u False \
  -s /path/to/simulation_directory \
  -i /path/to/init_*.yaml \
  -r /path/to/run_*.yaml \
  -p /path/to/pdi_*.yaml \
  -a simulation_alias \
  -uc "Your comment about the simulation"
```

To see the help for the `gys-simdb` command:
```bash
gys-simdb --help
gys-simdb create-manifest --help
```

---

## Output
The script generates a **YAML manifest file** named `manifest_<alias>.yaml` in the current working directory. This file contains:
- `manifest_version`: Version of the manifest format.
- `alias`: Simulation alias.
- `inputs`: List of input files (init, run, PDI YAML files).
- `outputs`: List of output files from the simulation.
- `metadata`: Simulation metadata, including user comments.