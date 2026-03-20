#!/bin/bash
#
# author: Muhammad Fahad Azeemi
# e-mail: m.fahad@fz-juelich.de
# version: 2025-08-01
#
# Installs ParFlow
#
# USAGE:
# Install with default settings
# >> bash pfclm_install_jsc_gpus.sh --loadenv=/PATH/TO/ENV/FILE
#-------------------------------------------------------------------------------
set -xeu

# define your settings here (no need to touch other stuff)
export PDIV=1.9.3
export BASE_ROOTDIR=$(pwd)
export PDI_DIR=${BASE_ROOTDIR}/pdi-$PDIV
export PDI_INSTALL=$PDI_DIR/install
export DOREISA_DIR=${BASE_ROOTDIR}/doreisa
export PYTHONPATH=$DOREISA_DIR
#-------------------------------------------------------------------------------

# color codes for different logs
cnormal=$(tput sgr0)
corange=$(tput setaf 166)
ccyan=$(tput setaf 6)
cgreen=$(tput setaf 2)
cred=$(tput setaf 1)
cblue=$(tput setaf 3)

#-------------------------------PDI-----------------------------------------
# Download PDI
echo

# make sure it fits with other stuff

source ./env_adastra.ini

cd ${BASE_ROOTDIR}
echo ${ccyan}"building PDI..." ${cnormal}
# Download PDI
if [ ! -d "./pdi-$PDIV" ];then
	# note the release version 1.9.3
	echo "Downloading PDI..."
    wget https://github.com/pdidev/pdi/archive/refs/tags/$PDIV.tar.gz -P "$BASE_ROOTDIR"
	tar -xf "$BASE_ROOTDIR"/$PDIV.tar.gz -C $BASE_ROOTDIR
    rm "$BASE_ROOTDIR"/$PDIV.tar.gz
else
	echo "PDI directory already exists. Proceeding to rebuild."
fi

rm -rf "$PDI_DIR"/install "$PDI_DIR"/build
mkdir "$PDI_DIR"/install

echo "Building PDI..."
cmake -DBUILD_PYTHON=ON -DBUILD_PYCALL_PLUGIN=ON -DCMAKE_INSTALL_PREFIX="$PDI_DIR"/install \
 -DBUILD_BENCHMARKING=OFF -DBUILD_DECL_NETCDF_PLUGIN=ON -DBUILD_FORTRAN=OFF -DBUILD_NETCDF_PARALLEL=ON \
 -DBUILD_SET_VALUE_PLUGIN=ON -DBUILD_USER_CODE_PLUGIN=ON -DBUILD_DECL_HDF5_PLUGIN=ON -DBUILD_HDF5_PARALLEL=ON \
 -DBUILD_MPI_PLUGIN=ON -DBUILD_TRACE_PLUGIN=ON \
 -S "$PDI_DIR" -B "$PDI_DIR"/build

make -C "$PDI_DIR"/build -j $(nproc)
make -C "$PDI_DIR"/build install


if [ $? -eq 0 ]; then
        echo ${ccyan}"PDI build sucessfull!"${cnormal}
else
        echo ${cred}"PDI build failed!"${cnormal}
fi


#-------------------------------DoReisa-----------------------------------------

if [ ! -d "$DOREISA_DIR" ];then
	echo
    echo ${ccyan}"Downloading doreisa..."${cnormal}
	# checkout the v0.0.7 tag which contains the latest stable release
	git clone -b 0.0.7 https://github.com/deisa-project/deisa-ray.git "$DOREISA_DIR"
    echo ${cblue}"...finished!"${cnormal}
else
	echo ${corange}"Doreisa already exists."${cnormal}
fi

#-------------------------------ray-----------------------------------------

RAY_DEPENDENCIES=$BASE_ROOTDIR/doreisa-env
if [ ! -d "$RAY_DEPENDENCIES" ];then
	echo
    echo ${ccyan}"installing ray and dependencies"${cnormal}
    which python3
    python3 --version

    # create virtual env
    python3 -m venv doreisa-env

    # activate virtual env
    source doreisa-env/bin/activate

    python3 -m pip install --upgrade pip

    # install missing packages
    pip install "dask==2025.7.0"
    pip install h5py
    pip install imageio
    pip install matplotlib
    pip install netcdf4
    pip install numpy 
    pip install scipy
    pip install sympy
    pip install xarray
    pip install pyyaml
    pip install dask

    pip install "ray==2.47.1" --extra-index-url https://pypi.org/simple
    pip install pyarrow
    pip install pandas

    # deactivate virtual env
    deactivate

    echo ${cblue}"...finished!"${cnormal}
else
	echo ${corange}"ray and dependencies already exist!"${cnormal}
fi

exit 0

set +xeu
