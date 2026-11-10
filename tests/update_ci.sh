#!/bin/bash

# Script to clone, compile, and run Gysela-X with an RH script
# Example usage: ./update_ci.sh Persee/v100 Gysela-TokamAxi /gysela/ci_cpp

# Check if machine, branch, simulation type, and results folder are provided
if [ "$#" -ne 4 ]; then
    echo "Usage: $0 <MACHINE> <BRANCH> <SIMULATION_TYPE> <CI_FOLDER>"
    echo "Example: $0 persee/v100 devel Gysela-TokamAxi /gysela/ci_cpp"
    exit 1
fi

GX_ARCH="$1"
BRANCH="$2"
SIMULATION_TYPE="$3"
CI_FOLDER="$4"

# Dictionary of valid simulation types
VALID_SIMULATION_TYPES=("Gysela-TokamAxi" "Gysela-Tokamak" "Gysela-Stellarator")

# 1. Test if SIMULATION_TYPE is valid
valid_type=false
for type in "${VALID_SIMULATION_TYPES[@]}"; do
    if [ "$SIMULATION_TYPE" = "$type" ]; then
        valid_type=true
        break
    fi
done

if [ "$valid_type" = false ]; then
    echo "Error: SIMULATION_TYPE must be one of: ${VALID_SIMULATION_TYPES[*]}"
    exit 1
fi

# 2. Create a temporary directory for the build and run if not already created
DATE=$(date +"%Y-%m-%d")
TEMP_DIR="${CI_FOLDER}/${GX_ARCH}/tmp_${BRANCH}_${DATE}"
echo "Temporary directory: $TEMP_DIR"
if [ -d "$TEMP_DIR" ]; then
    read -p "-- > Directory $TEMP_DIR already exists. Remove and recreate? [y/N (default N)]: " answer
    if [[ "$answer" =~ ^[Yy]$ ]]; then
        rm -rf "$TEMP_DIR"
        echo "Removed existing directory $TEMP_DIR and recreated it."
    fi
fi
mkdir -p "$TEMP_DIR"
cd "$TEMP_DIR" || exit 1

# 3. Clone the repository (specified branch)
GYSGIT_DIR="$TEMP_DIR/Gysela-X_git"
if [ ! -d "$GYSGIT_DIR" ]; then
    git clone --branch "$BRANCH" git@gitlab.maisondelasimulation.fr:gysela-developpers/Gysela-X.git "$GYSGIT_DIR" || {
        echo "Failed to clone repository (branch: $BRANCH)"
        exit 1
    }
    cd "$GYSGIT_DIR" || exit 1
else
    cd "$GYSGIT_DIR" || exit 1
    git pull origin "$BRANCH" || {
        echo "Failed to pull latest changes from branch: $BRANCH"
        exit 1
    }
fi

# 4. Compile the code
# --> Sync submodules
./bin/submodules_sync || {
    echo "Failed to sync submodules"
    exit 1
}
# --> Set up environment
export GX_ARCH="$GX_ARCH"
source ./bin/load_environment.sh || {
    echo "Failed to load environment"
    exit 1
}
# --> Generate build system with CMake and build
if [ ! -d "build-dbg" ]; then
    cmake -S . -B build-dbg -DCMAKE_TOOLCHAIN_FILE=gyselalibxx/toolchains/common_toolchains/debug_toolchain.cmake || {
        echo "CMake configuration failed"
        exit 1
    }
fi
cmake --build  build-dbg --target $SIMULATION_TYPE -j 32 || {
    echo "Build failed"
    exit 1
}

# 5. Run simulation based on type
SIMULATION_CASE="${SIMULATION_TYPE}/RH"
SIMU_DIR="${CI_FOLDER}/${GX_ARCH}/${SIMULATION_CASE}"
if [ ! -d "$SIMU_DIR" ]; then
		mkdir -p "$SIMU_DIR"
fi

# Dictionary of run scripts for each simulation type
declare -A RUN_SCRIPTS=(
    ["Gysela-TokamAxi"]="run_Gysela-TokamAxi_RH.sh"
    ["Gysela-Tokamak"]="run_Gysela-Tokamak_RH.sh"
    ["Gysela-Stellarator"]="run_Gysela-Stellarator_RH.sh"
)

# Run the appropriate script
RUN_SCRIPT="${RUN_SCRIPTS[$SIMULATION_TYPE]}"
if [ -z "$RUN_SCRIPT" ]; then
    echo "Unknown simulation type: $SIMULATION_TYPE"
    exit 1
fi

"$GYSGIT_DIR/tests/${SIMULATION_CASE}/${RUN_SCRIPT}" \
    "$GYSGIT_DIR" \
    "$GYSGIT_DIR/build-dbg/simulations/${SIMULATION_TYPE}/${SIMULATION_TYPE}" \
    "python3" \
    "$SIMU_DIR"

echo "Results saved to: $SIMU_DIR"
