# SPDX-License-Identifier: MIT
"""
Script to generate DDC shortcuts that depend on index ranges.
"""

import subprocess
from argparse import ArgumentParser
from pathlib import Path

parser = ArgumentParser("Generate DDC shortcuts that depend on index ranges")
parser.add_argument(
    "input_file",
    help="File containing the declarations of the IdxRange shortcuts",
    type=Path,
)
parser.add_argument(
    "output_file",
    help="Output file containing the declarations of the Idx, IdxStep, FieldMem, Field, and ConstField shortcuts",
    type=Path,
)
args = parser.parse_args()

idx_range_filename = Path(args.input_file)
ddc_alias_filename = Path(args.output_file)

with open(idx_range_filename, "r", encoding="utf-8") as fp:
    # Save lines, stripping one-line comments and pragmas
    lines = "\n".join(line for line in fp if not line.startswith("//") and not line.startswith("#"))

# Remove multi-line comments
lines = lines.split("/*")
lines = "\n".join([lines[0], *(l.split("*/", 1)[1] for l in lines[1:])])

# Split at code breaks
lines = [line.strip() for line in lines.split(";")]

# Find all IdxRange aliases
lines = [line for line in lines if line.startswith("using IdxRange")]

idx_ranges = [line.split()[1] for line in lines]
keys = [idx_range_alias.removeprefix("IdxRange") for idx_range_alias in idx_ranges]

with open(ddc_alias_filename, "w", encoding="utf-8") as fp:
    fp.write("// SPDX-License-Identifier: MIT\n")
    fp.write("#pragma once\n")
    fp.write("#include <ddc/ddc.hpp>\n\n")
    fp.write('#include "ddc_aliases.hpp"\n')
    fp.write('#include "ddc_helper.hpp"\n')
    fp.write(f'#include "{idx_range_filename.name}"\n')
    fp.write('#include "vector_field.hpp"\n')
    fp.write('#include "vector_field_mem.hpp"\n')

    fp.write("\n")
    fp.write("//-----------------------------------------------------\n")
    fp.write("// This file is generated using\n")
    fp.write(f"// python bin/generate_ddc_shortcuts.py {args.input_file.name} {args.output_file.name}\n")
    fp.write("//-----------------------------------------------------\n\n")

    fp.write("//-----------------------------------------------------\n")
    fp.write("// Define for each dimension combinaisons:\n")
    fp.write("//  - Idx = index of the point in the point sampling\n")
    fp.write("//  - IdxStep = number of grid points between points in a sampling\n")
    fp.write("//  - FieldMem\n")
    fp.write("//  - Field\n")
    fp.write("//  - ConstField\n")
    fp.write("//  - FieldMem on host\n")
    fp.write("//  - Field on host\n")
    fp.write("//  - ConstField on host\n")
    fp.write("//-----------------------------------------------------\n\n")

    fp.write("//-----------------------------------------------------\n")
    fp.write("// Define all Idx types for each IdxRange\n")
    fp.write("//-----------------------------------------------------\n\n")

    fp.writelines(f"using Idx{k} = typename {ir}::discrete_element_type;\n" for k, ir in zip(keys, idx_ranges))

    fp.write("\n")
    fp.write("//-----------------------------------------------------\n")
    fp.write("// Define all IdxStep types for each IdxRange\n")
    fp.write("//-----------------------------------------------------\n\n")

    fp.writelines(f"using IdxStep{k} = typename {ir}::discrete_vector_type;\n" for k, ir in zip(keys, idx_ranges))

    fp.write("\n")
    fp.write("//-----------------------------------------------------\n")
    fp.write("// Define all Field types for each IdxRange\n")
    fp.write("//-----------------------------------------------------\n\n")

    fp.write("// ----- FieldMem ------\n")
    for k, ir in zip(keys, idx_ranges):
        fp.write("template <class ElementType>\n")
        fp.write(f"using FieldMem{k} = FieldMem<ElementType, {ir}>;\n")

    fp.write("\n")
    fp.write("// ----- Field ---------\n")
    for k, ir in zip(keys, idx_ranges):
        fp.write("template <class ElementType>\n")
        fp.write(f"using Field{k} = Field<ElementType, {ir}>;\n")

    fp.write("\n")
    fp.write("// ----- ConstField ----\n")
    for k, ir in zip(keys, idx_ranges):
        fp.write("template <class ElementType>\n")
        fp.write(f"using ConstField{k} = ConstField<ElementType, {ir}>;\n")

    fp.write("\n")
    fp.write("// ----- FieldMem on host ---\n")
    for k in keys:
        fp.write("template <class ElementType>\n")
        fp.write(f"using FieldMem{k}_host = host_t<FieldMem{k}<ElementType>>;\n")

    fp.write("\n")
    fp.write("// ----- Field on host ------\n")
    for k in keys:
        fp.write("template <class ElementType>\n")
        fp.write(f"using Field{k}_host = host_t<Field{k}<ElementType>>;\n")

    fp.write("\n")
    fp.write("// ----- ConstField on host --\n")
    for k in keys:
        fp.write("template <class ElementType>\n")
        fp.write(f"using ConstField{k}_host = host_t<ConstField{k}<ElementType>>;\n")

    fp.write("\n")
    fp.write("//-----------------------------------------------------\n")
    fp.write("// Define all Field types on doubles for each IdxRange\n")
    fp.write("//-----------------------------------------------------\n\n")

    fp.write("// ----- FieldMem ------\n")
    for k, ir in zip(keys, idx_ranges):
        fp.write(f"using DFieldMem{k} = FieldMem{k}<double>;\n")

    fp.write("\n")
    fp.write("// ----- Field ---------\n")
    for k, ir in zip(keys, idx_ranges):
        fp.write(f"using DField{k} = Field{k}<double>;\n")

    fp.write("\n")
    fp.write("// ----- ConstField ----\n")
    for k, ir in zip(keys, idx_ranges):
        fp.write(f"using DConstField{k} = ConstField{k}<double>;\n")

    fp.write("\n")
    fp.write("// ----- FieldMem on host ---\n")
    for k, ir in zip(keys, idx_ranges):
        fp.write(f"using DFieldMem{k}_host = FieldMem{k}_host<double>;\n")

    fp.write("\n")
    fp.write("// ----- Field on host ------\n")
    for k, ir in zip(keys, idx_ranges):
        fp.write(f"using DField{k}_host = Field{k}_host<double>;\n")

    fp.write("\n")
    fp.write("// ----- ConstField on host --\n")
    for k, ir in zip(keys, idx_ranges):
        fp.write(f"using DConstField{k}_host = ConstField{k}_host<double>;\n")

    fp.write("\n")
    fp.write("//-----------------------------------------------------\n")
    fp.write("// Define all VectorField types for each IdxRange\n")
    fp.write("//-----------------------------------------------------\n\n")

    fp.write("// ----- VectorFieldMem ------\n")
    for k, ir in zip(keys, idx_ranges):
        fp.write("template <class ElementType, class... Dims>\n")
        fp.write(f"using VectorFieldMem{k} = VectorFieldMem<ElementType, {ir}, VectorIndexSet<Dims...>>;\n")

    fp.write("\n")
    fp.write("// ----- VectorField ---------\n")
    for k, ir in zip(keys, idx_ranges):
        fp.write("template <class ElementType, class... Dims>\n")
        fp.write(f"using VectorField{k} = VectorField<ElementType, {ir}, VectorIndexSet<Dims...>>;\n")

    fp.write("\n")
    fp.write("// ----- VectorConstField ----\n")
    for k, ir in zip(keys, idx_ranges):
        fp.write("template <class ElementType, class... Dims>\n")
        fp.write(f"using VectorConstField{k} = VectorConstField<ElementType, {ir}, VectorIndexSet<Dims...>>;\n")

    fp.write("\n")
    fp.write("// ----- VectorFieldMem on host ---\n")
    for k, ir in zip(keys, idx_ranges):
        fp.write("template <class ElementType, class... Dims>\n")
        fp.write(f"using VectorFieldMem{k}_host = host_t<VectorFieldMem{k}<ElementType, Dims...>>;\n")

    fp.write("\n")
    fp.write("// ----- VectorField on host ------\n")
    for k, ir in zip(keys, idx_ranges):
        fp.write("template <class ElementType, class... Dims>\n")
        fp.write(f"using VectorField{k}_host = host_t<VectorField{k}<ElementType, Dims...>>;\n")

    fp.write("\n")
    fp.write("// ----- VectorConstField on host --\n")
    for k, ir in zip(keys, idx_ranges):
        fp.write("template <class ElementType, class... Dims>\n")
        fp.write(f"using VectorConstField{k}_host = host_t<VectorConstField{k}<ElementType, Dims...>>;\n")

    fp.write("\n")
    fp.write("//-----------------------------------------------------\n")
    fp.write("// Define all VectorField types on doubles for each IdxRange\n")
    fp.write("//-----------------------------------------------------\n\n")

    fp.write("// ----- VectorFieldMem ------\n")
    for k, ir in zip(keys, idx_ranges):
        fp.write("template <class... Dims>\n")
        fp.write(f"using DVectorFieldMem{k} = VectorFieldMem{k}<double, Dims...>;\n")

    fp.write("\n")
    fp.write("// ----- VectorField ---------\n")
    for k, ir in zip(keys, idx_ranges):
        fp.write("template <class... Dims>\n")
        fp.write(f"using DVectorField{k} = VectorField{k}<double, Dims...>;\n")

    fp.write("\n")
    fp.write("// ----- VectorConstField ----\n")
    for k, ir in zip(keys, idx_ranges):
        fp.write("template <class... Dims>\n")
        fp.write(f"using DVectorConstField{k} = VectorConstField{k}<double, Dims...>;\n")

    fp.write("\n")
    fp.write("// ----- VectorFieldMem on host ---\n")
    for k, ir in zip(keys, idx_ranges):
        fp.write("template <class... Dims>\n")
        fp.write(f"using DVectorFieldMem{k}_host = VectorFieldMem{k}_host<double, Dims...>;\n")

    fp.write("\n")
    fp.write("// ----- VectorField on host ------\n")
    for k, ir in zip(keys, idx_ranges):
        fp.write("template <class... Dims>\n")
        fp.write(f"using DVectorField{k}_host = VectorField{k}_host<double, Dims...>;\n")

    fp.write("\n")
    fp.write("// ----- VectorConstField on host --\n")
    for k, ir in zip(keys, idx_ranges):
        fp.write("template <class... Dims>\n")
        fp.write(f"using DVectorConstField{k}_host = VectorConstField{k}_host<double, Dims...>;\n")

print(f"Generated {ddc_alias_filename}")
print("Attempting to apply clang-format")

gyselalibxx_bin = Path(__file__).parent
gyselalibxx_root = gyselalibxx_bin.parent

p = subprocess.run([gyselalibxx_bin / "indent", "-d"], check=False)

if p.returncode != 0:
    print("Clang formatting failed. Please format the file manually")
else:
    print("Clang formatting succeeded!")
