import os
import fnmatch 
import yaml
import argparse 
import re
from datetime import datetime

CATEGORIES = [
    'provenance', 'run', 'Mesh', 'Geometry', 
    'SpeciesInfo', 'Electric_perturbation', 'Algorithm', 'Output', 
    'Collisions', 'Gyroaverage'
]

DESCRIPTORS_INIT = {
    'Mesh': ['npts_tor1', 'npts_tor2', 'npts_tor3', 'npts_vpar', 'npts_mu'],
    'Geometry': [
        'rhostar', 'aspect_ratio', 'kappa', 'delta', 
        'q_profile',
        'beta', 'Shafranov_shift', 'thetastar'
    ],
    'SpeciesInfo': [
        'name', 'charge', 'mass', 
        'density_profile',
        'temperature_profile'
    ],
    'Electric_perturbation': ['amplitude', 'radial_mode_number'],    
}

DESCRIPTORS_RUN = {
    'Algorithm': ['deltat', 'nbiter', 'poisson_solver', 'separated_parallel_advection', 'flux_driven'],
    'Output': ['dt_diag', 'dt_fdistribu'],
    'Collisions': ['nbstep_coll', 'interspecies', 'nu_ref'],
    'Gyroaverage': ['nb_points']
}

def print_info(message, level):
    prefix = ''
    if level == 1:
        prefix = '>'
    elif level == 2:
        prefix = '>>>'
    elif level == 3:
        prefix = '     - '
    print(prefix+ " "+message)

def find_files(path, pattern):
    """
    Sorted list of files of 'path' matching 'pattern'
    Empty list if path does not exist
    """
    if not os.path.isdir(path):
        return []

    return sorted(f for f in os.listdir(path) if fnmatch.fnmatch(f, pattern))

def uri(path, file):
    return {'uri': 'file://'+os.path.abspath(os.path.join(path, file))}

def get_inputs(input_files):
    """
    Get the inputs files to save
    """
    simulation_inputs = []
    for input_file in input_files:
        if os.path.isfile(input_file):
            simulation_inputs.append(uri(os.path.dirname(input_file), os.path.basename(input_file)))
        else:
            print_info("Input file "+input_file+" does not exist", 1)

    print_info("The input files found are: ", 2)
    for item in simulation_inputs:
        print_info('uri = '+item['uri'], 3)

    return simulation_inputs

def get_outputs(output_path):
    """
    Get simulation outpu files
    """
    simulation_outputs = []

    for pattern in ('GyselaX_d*.nc', 'GyselaX_fdistribu_d*_r*.nc', 'GyselaX_initconfig*.nc'):
        for file in find_files(output_path, pattern):
            simulation_outputs.append(uri(output_path, file))

    for file in find_files(output_path, 'Gysela_info*.out'):
        simulation_outputs.append(uri(output_path, file))

    print_info("The output files found are: ", 2)
    for item in simulation_outputs:
        print_info('uri = '+item['uri'], 3)

    return simulation_outputs

def add_descriptors(descriptors, input_data, keys, input_file, category=None):
    """
    Add descriptors to the dictionary based on the input data and keys.
    Manage the case where the input data is a list (e.g., SpeciesInfo) or a dictionary (e.g., Mesh, Geometry).
    """
    if isinstance(input_data, list):
        # list case (ex: SpeciesInfo)
        for i, item in enumerate(input_data):
            if isinstance(item, dict):
                item_descriptor = {}
                for key in keys:
                    if key in item:
                        item_descriptor[key] = item[key]
                    else:
                        category_str = f" in {category}[{i}]" if category else f" at index {i}"
                        print_info(f"WARNING: '{key}' not found{category_str} in {input_file}", 3)
                descriptors.append(item_descriptor)
            else:
                descriptors.append(item)
    else:
        # dictionary case (ex: Mesh, Geometry)
        for key in keys:
            if key in input_data:
                value = input_data[key]
                if isinstance(value, dict):
                    descriptors[key] = value
                else:
                    descriptors[key] = value
            else:
                category_str = f" in {category}" if category else ""
                if category == "Mesh" and key == "npts_tor3":
                    if key not in descriptors:
                        descriptors[key] = 1
                        print_info(f"WARNING: '{key}' not found{category_str} in {input_file}. Default value of '1' is used.", 3)
                else:
                    print_info(f"WARNING: '{key}' not found{category_str} in {input_file}", 3)

def get_descriptors(init_file, run_file):
    """
    Get the descriptors from the YAML input files.
    """
    descriptors = {cat: {} for cat in CATEGORIES}
    
    # selected keys for init_*.yaml files
    with open(init_file, 'r') as f:
        init_data = yaml.safe_load(f)
    for category, keys in DESCRIPTORS_INIT.items():
        if category in init_data:
            if isinstance(init_data[category], list):
                descriptors[category] = []
            add_descriptors(descriptors[category], init_data[category], keys, init_file, category=category)

    # selected keys for run_*.yaml files
    with open(run_file, 'r') as f:
        run_data = yaml.safe_load(f)
    for category, keys in DESCRIPTORS_RUN.items():
        if category in run_data:
            add_descriptors(descriptors[category], run_data[category], keys, run_file, category=category)

    print_info("The descriptors found are: ", 2)
    for category, desc in descriptors.items():
        if isinstance(desc, dict):
            for key, value in desc.items():
                print_info(f"{category}.{key} = {value}", 3)
        elif isinstance(desc, list):
            for i, item in enumerate(desc):
                print_info(f"{category}[{i}] = {item}", 3)
        else:
            print_info(f"{category} = {desc}", 3)

    return descriptors

def read_log(output_path):
    files = find_files(output_path, 'Gysela_info*.out')
    if len(files) == 0:
        print_info("WARNING: no Gysela_info*.out file in "+output_path+": code and run information not written", 3)
        return None
    if len(files) > 1:
        print_info("WARNING: several files match Gysela_info*.out, "+files[0]+" is used", 3)

    print_info("Out file found in "+output_path, 2)
    with open(os.path.join(output_path, files[0]), 'r', errors='replace') as input_file:
        return input_file.read()

def set_if_found(dictionary, key, value):
    """
    Write the value only if it was found: an absent information is not written in the manifest
    """
    if value is not None:
        dictionary[key] = value

def search_params(reg_ex, txt):
    """
    Return the result of the regex.
    """
    resi = re.findall(reg_ex, txt)
    if len(resi) == 0:
        res = None
    elif len(resi) == 1:
        res = resi[0]
    else:
        print_info("WARNING:\n Multiple values have been found for regex "+reg_ex, 3)
        print_info(str(resi), 3)
        res = resi
    return res

def get_code_info(content):
    """
    Extract code information from the Gysela_info.out file content and return it as a dictionary.
    """
    code_info = {}
    set_if_found(code_info, 'branch', search_params(r'Git Branch: (\w+)', content))
    set_if_found(code_info, 'commit', search_params(r'- GyselaX:\s*(\w+)', content))

    return code_info

def to_int(value):
    if isinstance(value, str):
        return int(value)
    else:
        return value

def to_float(value):
    if isinstance(value, str):
        return float(value)
    else:
        return value

def get_run_info(content):
    """
    Extract run information from the Gysela_info.out file content and return it as a dictionary.
    """
    run_info = {}
    date = re.search(r'Date: (\w+ \w+ \s* \d+ \d+:\d+:\d+ \d+)', content)
    if date:
        date_str = date.group(1)
        date_str = re.sub(r'\s+', ' ', date_str).strip() #delete extra spaces between month and day
        date_obj = datetime.strptime(date_str, "%a %b %d %H:%M:%S %Y")
        iso_date = date_obj.isoformat()
        run_info['date'] = iso_date
    set_if_found(run_info, 'number_of_runs', to_int(search_params(r'--- Run (\d+) \(\d+ \w*\) ---', content)))
    set_if_found(run_info, 'iteration_done', to_int(search_params(r'--- Run \d+ \((\d+) iterations\) ---', content)))
    set_if_found(run_info, 'total_runtime', to_float(search_params(r'Total runtime = (\d+\.\d+) s', content)))

    return run_info

def get_metadata(output_path, init_file, run_file):
    """
    Get all the metadata of a simulation, grouped by category
    SimDB flattens them into 'category.key'
    """ 
    values = {}
    for category in CATEGORIES:
        values[category.lower()] = {}

    descriptors = get_descriptors(init_file, run_file)
    for category, desc in  descriptors.items():
        if isinstance(desc, dict):
            values[category.lower()].update(desc)
        elif isinstance(desc, list):
            values[category.lower()] = desc

    content = read_log(output_path)
    if content is not None:
        set_if_found(values['provenance'], 'User', search_params(r'User: (\w+)', content))
        values['provenance'].update(get_code_info(content))
        values['run'].update(get_run_info(content))
        set_if_found(values['provenance'], 'MPI', to_int(search_params(r'MPI Processes: (\d+)', content)))
        set_if_found(values['provenance'], 'Host', search_params(r'Hostname: (\S+)', content))

    # an empty category is not written
    metadata = {}
    for category in CATEGORIES:
        if values[category.lower()]:
            metadata[category.lower()] = values[category.lower()]

    print_info("The metadata found are: ", 2)
    for category, desc in metadata.items():
        if isinstance(desc, dict):
            for key, value in desc.items():
                print_info(f"{category}.{key} = {value}", 3)
        elif isinstance(desc, list):
            for i, item in enumerate(desc):
                print_info(f"{category}[{i}] = {item}", 3)
        else:
            print_info(f"{category} = {desc}", 3)

    return [{'values': metadata}]

def get_arguments():
    parser = argparse.ArgumentParser(description='Create the manifest file for a Gysela-X run')
    # User prompt entry (or not)
    parser.add_argument('-u', '--userPrompt', nargs='?', type=str, default='True', help='Use user Prompt entry or command line. True for user prompt, False for command line')
    # Simulation directory (containing Gysela_info.out and output files)
    parser.add_argument('-s', '--runDir', nargs='?', type=str, default=None, help='Give the path to the simulation directory (containing Gysela_info.out and output files)')
    # init yaml file
    parser.add_argument('-i', '--initFile', nargs='?', type=str, default=None, help='Give the path to the init_*.yaml file')
    # run yaml file
    parser.add_argument('-r', '--runFile', nargs='?', type=str, default=None, help='Give the path to the run_*.yaml file')
    # pdi yaml file
    parser.add_argument('-p', '--pdiFile', nargs='?', type=str, default=None, help='Give the path to the pdi_*.yaml file')
    # Get alias
    parser.add_argument('-a', '--alias', nargs='?', type=str, default='test', help='Name of the gysela-x run')
    # user comment
    parser.add_argument('-uc', '--userComment', nargs='?', type=str, default='No comment', help='User comment on this simulation')
    args = parser.parse_args()

    return args 

def create_manifest(run_dir, init_file, run_file, pdi_file, alias, user_comment, user_prompt):
    """
    Core function to create the manifest file for a Gysela-X run.
    """
    if user_prompt:
        print_info("You choose user prompt entry", 2)
        print_info("Please, prepare the following information:", 3)
        print_info('   - the path of the simulation directory (containing Gysela_info.out and output files)', 3)
        print_info('   - the path of the init_*.yaml file', 3)
        print_info('   - the path of the run_*.yaml file', 3)
        print_info('   - the path of the pdi_*.yaml file', 3)
        print_info('   - the alias you want to give to the simulation in SimDB', 3)
        print_info('   - your comment on this simulation', 3)
        input('Press Enter to continue')
        run_dir = input('Give the path to the simulation directory: ')
        init_file = input('Give the path to the init_*.yaml file: ')
        run_file = input('Give the path to the run_*.yaml file: ')
        pdi_file = input('Give the path to the pdi_*.yaml file: ')
        alias = input('Give the simulation alias (default is "test"): ') or 'test'
        user_comment = input('Give a comment on this simulation (default is "No comment"): ') or 'No comment'

    print(f"Simulation directory: {run_dir}")
    print(f"init_*.yaml file: {init_file}")
    print(f"run_*.yaml file: {run_file}")
    print(f"pdi_*.yaml file: {pdi_file}")
    print(f"Simulation alias: {alias}")
    print(f"User comment: {user_comment}")

    if not os.path.isdir(run_dir):
        raise SystemExit(f"Error: Simulation directory {run_dir} does not exist")

    print("#################################")
    
    print("#################################")
    print_info("Get inputs", 1)
    inputs = get_inputs([init_file, run_file, pdi_file])
    print("#################################")

    print("#################################")
    print_info("Get metadata", 1)
    metadata = get_metadata(run_dir, init_file, run_file)
    metadata[0]['values']['comment'] = user_comment
    print("#################################")

    print("#################################")
    print_info("Get outputs", 1)
    outputs = get_outputs(run_dir)
    print("#################################")
    print_info('Build manifest', 1)
    dict_file = {}
    dict_file['manifest_version'] = 2
    dict_file['alias'] = alias
    dict_file['inputs'] = inputs
    dict_file['outputs'] = outputs
    dict_file['metadata'] = [{name: value} for name, value in metadata[0]['values'].items()]
    #one manifest per alias
    manifest_name = 'manifest_'+alias+'.yaml'
    with open(manifest_name, 'w') as file:
        yaml.dump(dict_file, file, sort_keys=False, allow_unicode=True)
    print_info("Manifest written in "+os.path.abspath(manifest_name), 2)
    print("#################################")

if __name__ == "__main__":
    print("################################")
    print("# Create Manifest for Gysela-X #")
    print("################################")
    print_info("Get arguments", 1)
    args = get_arguments()
    create_manifest(
        run_dir=args.runDir,
        init_file=args.initFile,
        run_file=args.runFile,
        pdi_file=args.pdiFile,
        alias=args.alias,
        user_comment=args.userComment,
        user_prompt=(args.userPrompt == 'True')
    )

"""
Command example:

gys-simdb create-manifest \
  -u False \
  -s ../simdir/tokamaxi_RH_init-ref_run-small \
  -i ../simulations/Gysela-TokamAxi/RH/init_RH_ref_64x64x256x32_q3.5_me1600.yaml \
  -r ../simulations/Gysela-TokamAxi/RH/run_TokamAxi_RH_small.yaml \
  -p ../simulations/Gysela-TokamAxi/pdi_tokamaxi.yaml \
  -a test \
  -uc "test manifest"
"""

