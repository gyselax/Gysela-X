#!/bin/bash
#
# author: Muhammad Fahad Azeemi (Modified)
# version: 2025-08-01
#-------------------------------------------------------------------------------
set -xeu

# define your settings here
export PDIV=1.9.3
export BASE_ROOTDIR=$(pwd)
export PDI_DIR=${BASE_ROOTDIR}/pdi-$PDIV
export PDI_INSTALL=$PDI_DIR/install
export DOREISA_DIR=${BASE_ROOTDIR}/doreisa
export RAY_DEPENDENCIES=$BASE_ROOTDIR/doreisa-env
export PYTHONPATH=$DOREISA_DIR
#-------------------------------------------------------------------------------

# color codes for different logs
cnormal=$(tput sgr0)
corange=$(tput setaf 166)
ccyan=$(tput setaf 6)
cgreen=$(tput setaf 2)
cred=$(tput setaf 1)
cblue=$(tput setaf 3)

unset PYTHONPATH
source ./env_adastra.ini

cd ${BASE_ROOTDIR}

#-------------------------------1. Python Venv Setup----------------------------
# We MUST do this before building PDI so CMake finds the correct Python headers/libs
if [ ! -d "$RAY_DEPENDENCIES" ];then
    echo ${ccyan}"Creating virtual environment and installing dependencies..."${cnormal}
    which python3
    python3 --version

    # create and activate virtual env
    python3 -m venv "$RAY_DEPENDENCIES"
    source "$RAY_DEPENDENCIES"/bin/activate

    python3 -m pip install --upgrade pip "setuptools<70"
else
    echo ${corange}"Virtual environment already exists. Activating..."${cnormal}
    source "$RAY_DEPENDENCIES"/bin/activate
fi

#-------------------------------2. PDI Build------------------------------------
echo ${ccyan}"building PDI against the active venv..." ${cnormal}

if [ ! -d "./pdi-$PDIV" ];then
    echo "Downloading PDI..."
    wget https://github.com/pdidev/pdi/archive/refs/tags/$PDIV.tar.gz -P "$BASE_ROOTDIR"
    tar -xf "$BASE_ROOTDIR"/$PDIV.tar.gz -C "$BASE_ROOTDIR"
    rm "$BASE_ROOTDIR"/$PDIV.tar.gz
else
    echo "PDI directory already exists. Proceeding to rebuild."
fi

rm -rf "$PDI_DIR"/install "$PDI_DIR"/build
mkdir -p "$PDI_DIR"/install

echo "Running CMake for PDI..."
# Notice the explicit -DPython3_EXECUTABLE flag added here
cmake -DBUILD_PYTHON=ON -DBUILD_PYCALL_PLUGIN=ON -DCMAKE_INSTALL_PREFIX="$PDI_DIR"/install \
 -DPython3_EXECUTABLE=$(which python3) \
 -DBUILD_BENCHMARKING=OFF -DBUILD_DECL_NETCDF_PLUGIN=ON -DBUILD_FORTRAN=OFF -DBUILD_NETCDF_PARALLEL=ON \
 -DBUILD_SET_VALUE_PLUGIN=ON -DBUILD_USER_CODE_PLUGIN=ON -DBUILD_DECL_HDF5_PLUGIN=ON -DBUILD_HDF5_PARALLEL=ON \
 -DBUILD_MPI_PLUGIN=ON -DBUILD_TRACE_PLUGIN=ON \
 -S "$PDI_DIR" -B "$PDI_DIR"/build

make -C "$PDI_DIR"/build -j $(nproc)
make -C "$PDI_DIR"/build install

if [ $? -eq 0 ]; then
        echo ${ccyan}"PDI build successful!"${cnormal}
else
        echo ${cred}"PDI build failed!"${cnormal}
        exit 1
fi

#-------------------------------3. DoReisa & Packages---------------------------
#if [ ! -d "$DOREISA_DIR" ];then
#    echo ${ccyan}"Downloading doreisa..."${cnormal}
#    git clone -b 0.0.7 https://github.com/deisa-project/deisa-ray.git "$DOREISA_DIR"
#else
#    echo ${corange}"Doreisa already exists."${cnormal}
#fi

# Install dependencies directly from the pyproject.toml to ensure exact versions match
#echo ${ccyan}"Installing Deisa and its dependencies..."${cnormal}
#cd "$DOREISA_DIR"
#pip install -e .

pip install "deisa-ray==0.1.0"

#-------------------------------4. Gysela Processing---------------------------

cd ${BASE_ROOTDIR}
pip install -e processing

# Deactivate at the end
deactivate
echo ${cblue}"...Environment successfully built!"${cnormal}

set +xeu
exit 0
