# SPDX-License-Identifier: MIT
"""
Script to check that the current python environment satistifes the minimum requirements.
"""

import importlib.util
import os
import sys
import tomllib

module_names = {
    "iops-benchmark": "iops",
    "h5netcdf": "h5py",
    "ipython": "IPython",
    "netcdf4": "netCDF4",
    "pyyaml": "yaml",
}

# Get the dependencies to be checked
if len(sys.argv) > 1:
    # ... either from the command line if some are provided
    dependencies = sys.argv[1:]
else:
    # ... or from ../processing/pyproject.toml
    path_toml = os.path.join(os.path.dirname(__file__), "..", "processing", "pyproject.toml")
    with open(path_toml, "rb") as f:
        toml_data = tomllib.load(f)
        dependencies = toml_data["project"]["dependencies"]

# Go through the dependencies and see which one can be loaded
failed_imports = []
for lib in dependencies:
    if lib.startswith("clang-format"):
        continue
    # ... remove version specifiers etc from the module names
    for c in "<> [":
        if c in lib:
            lib = lib[: lib.index(c)]
    # ... convert the module name into what needs to be imported when necessary
    if lib in module_names:  # pylint: disable=consider-using-get
        lib = module_names[lib]
    if importlib.util.find_spec(lib) is None:
        failed_imports.append(lib)

if len(failed_imports) == 0:
    sys.exit(0)
else:
    # print(f"Unable to load: {', '.join(failed_imports)}")
    sys.exit(1)
