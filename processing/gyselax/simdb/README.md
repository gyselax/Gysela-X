# Gysela-X SimDB Tools

This directory contains tools for managing **manifest files** for Gysela-X simulations. A manifest is a YAML file that describes the **inputs, outputs, and metadata** of a simulation run. These manifests are designed to be ingested into **SimDB**, the Simulation Database of ITER for fusion research.

## Available Tools

### `create_manifest.py`
A Python script to generate a manifest file for a Gysela-X simulation. The manifest includes:
- **Inputs**: `init_*.yaml`, `run_*.yaml`, and `pdi_*.yaml` files used for the simulation.
- **Outputs**: Output files produced by the simulation.
- **Metadata**: Simulation metadata

## Usage

### As a Standalone Script
Run `create_manifest.py` directly with the required arguments:

```bash
python create_manifest.py -s /path/to/simulation_directory -a simulation_alias -uc "Your description of the simulation"
```

#### Options:
- Use `-u True` to enable an **interactive prompt** for filling in the options:
  ```bash
  python create_manifest.py -u True -s /path/to/simulation_directory -a simulation_alias
  ```
- Explicitly specify input files:
  ```bash
  python create_manifest.py \
    -s /path/to/simulation_directory \
    -i /path/to/init_*.yaml \
    -r /path/to/run_*.yaml \
    -p /path/to/pdi_*.yaml \
    -a simulation_alias \
    -uc "Your description of the simulation"
  ```

### As a Command-Line Tool
After installing the `gyselax` package (from the `processing/` directory), use the `gys-simdb` command:

```bash
gys-simdb create-manifest -s /path/to/simulation_directory -a simulation_alias -uc "Your description of the simulation"
```

To see the help:
```bash
gys-simdb --help
gys-simdb create-manifest --help
```

---
## Output
The script generates a YAML file named `manifest_<alias>.yaml` in the current directory. This file contains:
- `manifest_version`: Version of the manifest format.
- `alias`: Simulation alias.
- `inputs`: List of input files (`init_*.yaml`, `run_*.yaml`, `pdi_*.yaml`).
- `outputs`: List of output files from the simulation.
- `metadata`: Simulation metadata, including user comments.
```