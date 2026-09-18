"""
A script used in the CI to check that geometry agnostic source files do not use geometry specific aliases.
"""

import shutil
import subprocess
import sys
from pathlib import Path

GYSELAX_ROOT = Path(__file__).parent.parent.parent
grep = shutil.which("grep")

geometry_dirs = []
geometry_specific_aliases = set()

# Search for geometry-specific aliases in src/ directory
for fd in (GYSELAX_ROOT / "src").iterdir():
    if fd.is_dir():
        # A subfolder represents a geometry if it contains a geometry folder
        is_geom = any(sfd.is_dir() and sfd.stem == "geometry" for sfd in fd.iterdir())

        if is_geom:
            geometry_dirs.append(fd)
            hpp_files = [str(f) for f in (fd / "geometry").iterdir() if f.suffix == ".hpp"]
            # Search in all .hpp files in the src/<GEOMETRY>/geometry/ folder to find all defined aliases
            cmd = [grep, "--no-filename", "using "] + hpp_files
            p = subprocess.run(cmd, text=True, capture_output=True, check=True)
            geometry_specific_aliases.update(
                s.removeprefix("using ").split(" = ", 1)[0] for s in p.stdout.split("\n") if s
            )

problem_aliases = {}

# For each geometry-specific alias check that there are no files using the alias
for a in geometry_specific_aliases:
    # Use grep to search for uses of the alias
    cmd = [grep, "-r", "-w", a, "src"] + [f"--exclude-dir={d.stem}" for d in geometry_dirs]
    p = subprocess.run(cmd, text=True, capture_output=True, check=False, cwd=GYSELAX_ROOT)
    output = [f.split(":", 1) for f in p.stdout.split("\n") if f]
    output = [(f, m.lstrip()) for f, m in output]
    # Remove uses in comments
    # Single-line comments all start with //.
    # Multi-line comments start with /*, or *. We can preclude everything beginning with * as types should not be used in multi-line arithmetic expressions
    non_geom_files = {f for f, m in output if not (m.startswith(("/*", "//", "*")))}

    # If an alias is found
    if non_geom_files:
        # Exclude cases where the operator defines its own alias with the same name
        cmd = [grep, "-l", f"using {a} "] + list(non_geom_files)
        p = subprocess.run(cmd, text=True, capture_output=True, check=False)
        files_with_own_alias = [f for f in p.stdout.split("\n") if f]
        non_geom_files = [f for f in non_geom_files if f not in files_with_own_alias]

        # Save all poor alias usage
        if non_geom_files:
            for f in non_geom_files:
                problem_aliases.setdefault(f, []).append(a)

# Report errors
for f, a in problem_aliases.items():
    rel_f = Path(f).relative_to(GYSELAX_ROOT)
    print(f"The file {rel_f} contains aliases that are not defined for arbitrary geometry:")
    print("    ", " ".join(a))
    print()


problem_includes = {}

geometry_specific_files = (GYSELAX_ROOT / "src" / "TokamAxi").glob("**/*.hpp")
for f in geometry_specific_files:
    cmd = [grep, "-l", "-r", f'#include "{f.name}"', "src"] + [f"--exclude-dir={d.stem}" for d in geometry_dirs]
    p = subprocess.run(cmd, text=True, capture_output=True, check=False, cwd=GYSELAX_ROOT)
    if p.returncode == 0:
        problem_includes.setdefault(f, []).extend(p.stdout.split("\n"))

# Report errors
for f, a in problem_includes.items():
    rel_f = Path(f).relative_to(GYSELAX_ROOT)
    print(f"The geometry-specific file {rel_f} is imported from a file designed to work for arbitrary geometry:")
    print("    ", " ".join(a))
    print()

# Cause CI crash in case of errors
if problem_aliases or problem_includes:
    sys.exit(1)
