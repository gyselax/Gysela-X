import argparse
import sys
import os
import time

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from utils.function_utils import group_fdistribu_datasets 
from utils.function_utils import group_fdistribu_datasets_parallel

def main():
    parser = argparse.ArgumentParser(description="Group fdistribu datasets by timestep")
    parser.add_argument("input_dir", type=str, help="Directory containing the fdistribu*.h5 files")
    parser.add_argument("output_file", type=str, help="Folder and name of the output file")
    args = parser.parse_args()

    # start = time.time()
    # group_fdistribu_datasets_parallel(args.input_dir)
    # end = time.time()
    # print(f'Parallel version took {end-start} seconds')

    start = time.time()
    group_fdistribu_datasets(args.input_dir, args.output_file)
    end = time.time()
    print(f'Sequential version took {end - start} seconds')

if __name__ == "__main__":
    main()

