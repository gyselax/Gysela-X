import pytest
import create_manifest as simdb

SIMULATION_CASES = ["../simdir/tokamaxi_RH_init-ref_run-small","../simdir/tokamaxi"]
INPUTS = [
    "../simulations/Gysela-TokamAxi/RH/init_RH_ref_64x64x256x32_q3.5_me1600.yaml", 
    "../simulations/Gysela-TokamAxi/RH/run_TokamAxi_RH_small.yaml",
    "../simulations/Gysela-TokamAxi/pdi_tokamaxi.yaml"
]

DESCRIPTORS_INPUTS = [
    "../simulations/Gysela-TokamAxi/RH/init_RH_ref_64x64x256x32_q3.5_me1600.yaml", 
    "../simulations/Gysela-TokamAxi/RH/run_TokamAxi_RH_small.yaml",
]

GET_METADATA_INPUTS = [
    "../simdir/tokamaxi_RH_init-ref_run-small",
    "../simulations/Gysela-TokamAxi/RH/init_RH_ref_64x64x256x32_q3.5_me1600.yaml", 
    "../simulations/Gysela-TokamAxi/RH/run_TokamAxi_RH_small.yaml",
]

@pytest.mark.parametrize("case", SIMULATION_CASES)
def test_get_outputs(case):
    assert simdb.get_outputs(case) is not None

def test_get_inputs():
    assert simdb.get_inputs(INPUTS) is not None

@pytest.mark.parametrize('init_file, run_file', [(DESCRIPTORS_INPUTS[0], DESCRIPTORS_INPUTS[1])])
def test_get_descriptors(init_file, run_file):
    assert simdb.get_descriptors(init_file, run_file) is not None

@pytest.mark.parametrize('output_path, init_file, run_file', [(GET_METADATA_INPUTS[0], GET_METADATA_INPUTS[1], GET_METADATA_INPUTS[2])])
def test_get_metadata(output_path, init_file, run_file):
    assert simdb.get_metadata(output_path, init_file, run_file) is not None