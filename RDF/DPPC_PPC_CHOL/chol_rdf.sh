#!/bin/bash



gmx rdf -s ../../../nd/PPC_0/production/step6.8_equilibration_dry.tpr -f ../../../nd/PPC_0/production/trajs/mod/P0_nd_20us_final.xtc -o P0_nd_rdf.xvg -n ../../../nd/PPC_0/index.ndx -ref "resname DPPC PPC and name PO4" -sel "resname CHOL and name ROH" -b 15000001 -rmax 10 -bin 0.05

gmx rdf -s ../../../nd/PPC_07/production/step6.8_equilibration_dry.tpr -f ../../../nd/PPC_07/production/trajs/mod/P7_nd_20us_final.xtc -o P7_nd_rdf.xvg -n ../../../nd/PPC_07/index.ndx -ref "resname DPPC PPC and name PO4" -sel "resname CHOL and name ROH" -b 15000001 -rmax 10 -bin 0.05

gmx rdf -s ../../../nd/PPC_10/production/step6.8_equilibration_dry.tpr -f ../../../nd/PPC_10/production/trajs/mod/P10_nd_20us_final.xtc -o P10_nd_rdf.xvg -n ../../../nd/PPC_10/index.ndx -ref "resname DPPC PPC and name PO4" -sel "resname CHOL and name ROH" -b 15000001 -rmax 10 -bin 0.05

gmx rdf -s ../../../hm/PPC_0/production/step6.8_equilibration_dry.tpr -f ../../../hm/PPC_0/production/trajs/mod/P0_hm_15us_final.xtc -o P0_hm_rdf.xvg -n ../../../hm/PPC_0/index.ndx -ref "resname DPPC PPC and name PO4" -sel "resname CHOL and name ROH" -b 10000001 -rmax 10 -bin 0.05

gmx rdf -s ../../../hm/PPC_07/production/step6.8_equilibration_dry.tpr -f ../../../hm/PPC_07/production/trajs/mod/P7_hm_15us_final.xtc -o P7_hm_rdf.xvg -n ../../../hm/PPC_07/index.ndx -ref "resname DPPC PPC and name PO4" -sel "resname CHOL and name ROH" -b 10000001 -rmax 10 -bin 0.05

gmx rdf -s ../../../hm/PPC_10/production/step6.8_equilibration_dry.tpr -f ../../../hm/PPC_10/production/trajs/mod/P10_hm_15us_final.xtc -o P10_hm_rdf.xvg -n ../../../hm/PPC_10/index.ndx -ref "resname DPPC PPC and name PO4" -sel "resname CHOL and name ROH" -b 10000001 -rmax 10 -bin 0.05

