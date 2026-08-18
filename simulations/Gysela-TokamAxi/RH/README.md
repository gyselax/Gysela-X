The Rosenbluth-Hinton results have been successfully compared with GYSELA Fortran RH results as shown in Figure `fig_comp_GAM_evolution_q3.5_me1600_Cpp_F90_t90000.png`.
Rk: Initial tests were performed with dt=0.5 for Fortran tests but we finally realised that for q=3.5, dt=2. is sufficient.

The input files to run the C++ simulation are:
 - `init_RH_ref_64x64x256x32_perturb7em3_rhomin0.008_q3.5_me1600.yaml`
 - `run_TokamAxi_RH_noFD_iter10000_dt2.yaml`

Figure `fig_GAM_dynamics_64x64x256x32_q3.5_noFD_dt2_t200000.0.png` shows result until t = 200000. without numerical issues.
