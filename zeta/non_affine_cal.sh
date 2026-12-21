#!/bin/bash


python3 non_affine_disp.py -p ../../nd/PPC_0/production/step6.8_equilibration_dry.tpr -t ../../nd/PPC_0/production/trajs/mod/P0_nd_20us_final.xtc -out P0_nd -leaflet "upper" -sel "name PO4" -rcut 11

python3 non_affine_disp.py -p ../../nd/PPC_07/production/step6.8_equilibration_dry.tpr -t ../../nd/PPC_07/production/trajs/mod/P7_nd_20us_final.xtc -out P7_nd -leaflet "upper" -sel "name PO4" -rcut 11

python3 non_affine_disp.py -p ../../nd/PPC_10/production/step6.8_equilibration_dry.tpr -t ../../nd/PPC_10/production/trajs/mod/P10_nd_20us_final.xtc -out P10_nd -leaflet "upper" -sel "name PO4" -rcut 11

#python3 non_affine_disp.py -p ../../hm/PPC_0/production/step6.8_equilibration_dry.tpr -t ../../hm/PPC_0/production/trajs/mod/P0_hm_15us_final.xtc -out P0_hm -leaflet "upper" -sel "name PO4" -rcut 11

#python3 non_affine_disp.py -p ../../hm/PPC_07/production/step6.8_equilibration_dry.tpr -t ../../hm/PPC_07/production/trajs/mod/P7_hm_15us_final.xtc -out P7_hm -leaflet "upper" -sel "name PO4" -rcut 11

#python3 non_affine_disp.py -p ../../hm/PPC_10/production/step6.8_equilibration_dry.tpr -t ../../hm/PPC_10/production/trajs/mod/P10_hm_15us_final.xtc -out P10_hm -leaflet "upper" -sel "name PO4" -rcut 11

echo "############################# lower #####################################"

python3 non_affine_disp.py -p ../../nd/PPC_0/production/step6.8_equilibration_dry.tpr -t ../../nd/PPC_0/production/trajs/mod/P0_nd_20us_final.xtc -out P0_nd -leaflet "lower" -sel "name PO4" -rcut 11

python3 non_affine_disp.py -p ../../nd/PPC_07/production/step6.8_equilibration_dry.tpr -t ../../nd/PPC_07/production/trajs/mod/P7_nd_20us_final.xtc -out P7_nd -leaflet "lower" -sel "name PO4" -rcut 11

python3 non_affine_disp.py -p ../../nd/PPC_10/production/step6.8_equilibration_dry.tpr -t ../../nd/PPC_10/production/trajs/mod/P10_nd_20us_final.xtc -out P10_nd -leaflet "lower" -sel "name PO4" -rcut 11

#python3 non_affine_disp.py -p ../../hm/PPC_0/production/step6.8_equilibration_dry.tpr -t ../../hm/PPC_0/production/trajs/mod/P0_hm_15us_final.xtc -out P0_hm -leaflet "lower" -sel "name PO4" -rcut 11

#python3 non_affine_disp.py -p ../../hm/PPC_07/production/step6.8_equilibration_dry.tpr -t ../../hm/PPC_07/production/trajs/mod/P7_hm_15us_final.xtc -out P7_hm -leaflet "lower" -sel "name PO4" -rcut 11

#python3 non_affine_disp.py -p ../../hm/PPC_10/production/step6.8_equilibration_dry.tpr -t ../../hm/PPC_10/production/trajs/mod/P10_hm_15us_final.xtc -out P10_hm -leaflet "lower" -sel "name PO4" -rcut 11


