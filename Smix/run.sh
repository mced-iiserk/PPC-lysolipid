#!/bin/bash

######_nd_#######
echo "PPC_0"
python3 ../Bilayer_Analysis.py -mixing_entropy -lf ../apl/P0_nd_lf.pkl -s ../../nd/PPC_0/production/step6.8_equilibration_dry.tpr -f ../../nd/PPC_0/production/trajs/mod/P0_nd_20us_final.xtc -lipid_sel "(resname DAPC DPPC and name PO4) or (resname CHOL and name ROH)" -o P0_nd.png -multi_process -n_nodes 8

echo "PPC_07"
python3 ../Bilayer_Analysis.py -mixing_entropy -lf ../apl/P7_nd_lf.pkl -s ../../nd/PPC_07/production/step6.8_equilibration_dry.tpr -f ../../nd/PPC_07/production/trajs/mod/P7_nd_20us_final.xtc -lipid_sel "(resname DAPC DPPC PPC and name PO4) or (resname CHOL and name ROH)" -o P7_nd.png -multi_process -n_nodes 8

echo "PPC_10"
python3 ../Bilayer_Analysis.py -mixing_entropy -lf ../apl/P10_nd_lf.pkl -s ../../nd/PPC_10/production/step6.8_equilibration_dry.tpr -f ../../nd/PPC_10/production/trajs/mod/P10_nd_20us_final.xtc -lipid_sel "(resname DAPC DPPC PPC and name PO4) or (resname CHOL and name ROH)" -o P10_nd.png -multi_process -n_nodes 8

######_hm_#######
echo "PPC_0"
python3 ../Bilayer_Analysis.py -mixing_entropy -lf ../apl/P0_hm_lf.pkl -s ../../hm/PPC_0/production/step6.8_equilibration_dry.tpr -f ../../hm/PPC_0/production/trajs/mod/P0_hm_15us_final.xtc -lipid_sel "(resname DAPC DPPC and name PO4) or (resname CHOL and name ROH)" -o P0_hm.png -multi_process -n_nodes 8

echo "PPC_07"
python3 ../Bilayer_Analysis.py -mixing_entropy -lf ../apl/P7_hm_lf.pkl -s ../../hm/PPC_07/production/step6.8_equilibration_dry.tpr -f ../../hm/PPC_07/production/trajs/mod/P7_hm_15us_final.xtc -lipid_sel "(resname DAPC DPPC PPC and name PO4) or (resname CHOL and name ROH)" -o P7_hm.png -multi_process -n_nodes 8

echo "PPC_10"
python3 ../Bilayer_Analysis.py -mixing_entropy -lf ../apl/P10_hm_lf.pkl -s ../../hm/PPC_10/production/step6.8_equilibration_dry.tpr -f ../../hm/PPC_10/production/trajs/mod/P10_hm_15us_final.xtc -lipid_sel "(resname DAPC DPPC PPC and name PO4) or (resname CHOL and name ROH)" -o P10_hm.png -multi_process -n_nodes 8
