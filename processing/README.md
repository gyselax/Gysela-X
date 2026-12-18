# Gysela-X Python Package

This package provides Python tools for Gysela-X++ processing, including initialisation, diagnostics, and utility functions.

## Installation

Install the package in editable mode from the `processing/` directory:

```bash
pip install -e processing/[devel-tools]
```

This will install the `gyselax-tools` command-line tool and all required dependencies.

## Usage

After installation, you can use the `gyselax-tools` command from anywhere.
To see the available options simply run

```bash
gyselax-tools --help
```

or

```bash
gyselax-tools
```

Further information about the subcommands can also be obtained by running:

```bash
gyselax-tools <SUBCOMMAND> --help
```

This will also install the `gys-init`, `gys-diags`, `gys-utils` and `gys_simdb` command-line tools:

```bash
# Initialisation shortcut
gys-init <command-options> --help

# Diagnostics shortcut
gys-diags {extract_slice, compare_slice} <command-options> --help

# Utilities shortcut
gys-utils {copy_to_netcdf, copy_to_hdf5} <command-options> --help

# SimDB shortcut
gys_simdb create_manifest <command-options> --help
```

## Further Documentation

For more detailed documentation, see:

- [Initialisation README](gyselax/initialisation/README.md) - Detailed initialisation guide
- [Diagnostics README](gyselax/diagnostics/README.md) - Diagnostic tools documentation
- [SimDB README](../simdb/README.md) - SimDB and manifest tools documentation
