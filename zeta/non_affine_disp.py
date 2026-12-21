#!/usr/bin/env python
# coding: utf-8


import math
import numpy as np
import scipy as sp
import pandas as pd
from tqdm import tqdm as tq
import argparse as agrp
import os
import MDAnalysis as mda
import lipyphilic as lpp

cwd = os.getcwd()

parser = agrp.ArgumentParser()

parser.add_argument("-p","--p",type=str, help="parameter file")
parser.add_argument("-t","--t",type=str,help="trajectory")
parser.add_argument("-sel","--sel",type=str,help="selection")
parser.add_argument("-start","--start",type=int,default=None,help="starting point")
parser.add_argument("-stop","--stop",type=int,default=None,help="stopping point")
parser.add_argument("-step","--step",type=int,default=1,help="step")
parser.add_argument("-out","--out",type=str,default=cwd,help="output directory")
parser.add_argument("-leaflet","--leaflet",type=str,help="which leaflet to calculate")
parser.add_argument("-rcut","--rcut",type=int,help="distance cutoff to define neighbours")
args = parser.parse_args()

def compute_pseudo_inverse(Y):
    """
    Compute the pseudo-inverse of matrix Y using SVD.
    """
    Y = np.array(Y)  # Convert to NumPy array
    U, S, VT = np.linalg.svd(Y)  # Compute SVD

    # Compute pseudo-inverse of S
    S_inv = np.diag([1/s if s > 1e-6 else 0 for s in S])

    # Compute pseudo-inverse: A⁺ = V * S⁺ * U^T
    Y_inv = VT.T @ S_inv @ U.T
    return Y_inv

print("loading trajectory")

u = mda.Universe("%s"%(args.p),"%s"%(args.t))


print("distinguishing upper and lower leaflets")

leaflet = lpp.AssignCurvedLeaflets(universe=u,lipid_sel="%s"%(args.sel))
leaflet.run(start=args.start,stop=args.stop,step=args.step,verbose=True)

ul = leaflet.leaflets[:,0] ==  1
ll = leaflet.leaflets[:,0] == -1


alpha = 1.0
beta  = 0.0

box  = np.zeros((leaflet.leaflets.shape[1],2))
i = 0
for ts in tq(u.trajectory[args.start:args.stop:args.step]):
    box[i,:] = ts.dimensions[:2]
    i+=1

print("box dimentions are calculated")


print("Getting the phosphate positions")

i=0
ul_dict = {}
ll_dict = {}
#for ts in tq(u.trajectory[args.start:args.stop:args.step]):
#    ul_resid = u.select_atoms("%s"%(args.sel)).residues.resids[ul[:,i]]
#    ll_resid = u.select_atoms("%s"%(args.sel)).residues.resids[ll[:,i]]

    #ul_lips = u.select_atoms("resid %s and %s"%(ul_resid,args.sel)).positions
    #ll_lips = u.select_atoms("resid %s and %s"%(ll_resid,args.sel)).positions
    
#    ul_dict["frame %s"%(i)] = ul_resid
#    ll_dict["frame %s"%(i)] = ll_resid
#    i+=1

#ul_common = np.intersect1d(np.ndarray.flatten(ul_dict["frame 0"]),np.ndarray.flatten(ul_dict["frame 1"]))
#ll_common = np.intersect1d(np.ndarray.flatten(ll_dict["frame 0"]),np.ndarray.flatten(ll_dict["frame 1"]))


#for i in tq(range(2,1001)):
#    ul_common = np.intersect1d(np.ndarray.flatten(ul_common),np.ndarray.flatten(ul_dict["frame %s"%(i)]))
#    ll_common = np.intersect1d(np.ndarray.flatten(ll_common),np.ndarray.flatten(ll_dict["frame %s"%(i)]))


#print(len(ul_common))
#print(len(ll_common))

ul_dict_pos = {}
ll_dict_pos = {}

ul_resids = " ".join(list(u.select_atoms("%s"%(args.sel)).residues.resids[ul].astype(str)))
ll_resids = " ".join(list(u.select_atoms("%s"%(args.sel)).residues.resids[ll].astype(str)))

#print(ul_resids)
#print(ll_resids)


i=0
for ts in tq(u.trajectory[args.start:args.stop:args.step]):
    #ul_resid = u.select_atoms("%s"%(args.sel)).residues.resids[ul[:,i]]
    #ll_resid = u.select_atoms("%s"%(args.sel)).residues.resids[ll[:,i]]

    ul_lips = u.select_atoms("resid %s and %s"%(ul_resids,args.sel)).positions
    ll_lips = u.select_atoms("resid %s and %s"%(ll_resids,args.sel)).positions
    
    ul_dict_pos["frame %s"%(i)] = ul_lips
    ll_dict_pos["frame %s"%(i)] = ll_lips
    i+=1




print("Calculating non_affine displacement")

i=0
rcut = args.rcut ##cutoff distance
dict_ = {}


if args.leaflet == "upper":
    pos = ul_dict_pos
elif args.leaflet == "lower":
    pos = ll_dict_pos
else:
    raise ValueError("leaflet must be 'upper' or 'lower'")

#np.savez("pos_%s.npz"%(args.leaflet),**pos)



for i in tq(range(leaflet.leaflets.shape[1]-1)):
    r_o = pos["frame %s"%(i)].reshape(-1,3).astype(np.float64)[:,0:2]
    r_n = pos["frame %s"%(i+1)].reshape(-1,3).astype(np.float64)[:,0:2]
    N_nodes = len(r_o[:,0])
    result = np.zeros((N_nodes,3))
    for j in range(0, N_nodes):
        pbc_coor_old = (r_o - r_o[j]) - (np.rint((r_o - r_o[j])/box[i])*box[i])
        dist = np.linalg.norm((pbc_coor_old),axis=1)
        nbr = np.sum((0 < dist) & (dist < rcut)) ## 0<dist<rcut to avoid self repetation
        mask = (0 < dist) & (dist < rcut)
        rij_old = pbc_coor_old[mask] ## coordinates of nbrs in step i
        rij_new = (r_n[mask] - r_n[j]) - (np.rint((r_n[mask] - r_n[j])/box[i])*box[i]) ## coordinates of same nbrs in step i+1

        X = np.dot(rij_new.T, rij_old)
        Y = np.dot(rij_old.T, rij_old)
        Y_inv = compute_pseudo_inverse(Y)  #np.linalg.inv(Y) ##as Y is a square matrix np.linalg.inv can be used, no need for LU decomposition here, this function handles it internally
        Y_inv_T = Y_inv.T
            
        I = np.eye(2)
        eps = np.matmul(X,Y_inv_T) - I
        sys_eps = 0.5*(eps + eps.T) ## local deformation

        chi_sqr=0
        for k in range(0,nbr):
            sum_ = np.dot(I + eps, rij_old[k].T)  # (2,)
            diff = rij_new[k] - sum_
            chi_sqr += np.sum(diff**2)
        result[j][0] = r_n[j][0]
        result[j][1] = r_n[j][1]
        result[j][2] = chi_sqr
    dict_["frame %s"%(i)] = result
np.savez(args.out+"/"+"Frame_wise_X2_%s_lf.npz"%(args.leaflet),**dict_)
