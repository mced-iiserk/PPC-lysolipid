#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Nov 21 13:02:26 2024

@author: abelxf
"""
import MDAnalysis as mda
from lipyphilic.leaflets.assign_leaflets import AssignLeaflets, AssignCurvedLeaflets
from lipyphilic.analysis.area_per_lipid import AreaPerLipid as APL
from lipyphilic.analysis.lateral_diffusion import MSD
import numpy as np
from scipy import ndimage
from matplotlib.ticker import AutoMinorLocator
import matplotlib.pyplot as plt
from tqdm import tqdm
import pickle as pkl
import pandas as pnd
import argparse
import os
from membrane_curvature.base import MembraneCurvature
import MDAnalysis.lib.NeighborSearch as NS
from scipy.spatial import Voronoi, ConvexHull, voronoi_plot_2d, convex_hull_plot_2d
from shapely.geometry import Point, Polygon
from lipyphilic.analysis.order_parameter import SCC
import scipy.constants as sc
import matplotlib
from numba import njit
import matplotlib.animation as animation
import concurrent.futures
import gc
import math


if __name__ == "__main__":
    
    parser = argparse.ArgumentParser()
    parser.add_argument('-f', '--f', type = str, help = "Provide trajectory")
    parser.add_argument('-s', "--s", type = str, help = "Provide structure")
    parser.add_argument('-lipid_sel', '--lipid_sel', type = str, help = "Provide lipid selection for APL calculation in lipyphilic")
    parser.add_argument('-save', '--save', type = str, help = "Provide output pickle file")
    parser.add_argument('-o', '--o', type = str, help = 'Provide file name to write output plot')
    parser.add_argument('-t0', '--t0', type = float, help = "Use this flag to set start point of trajectory analysis in ps")
    parser.add_argument('-tf', '--tf', type = float, help = "Use this flag to set stop point of trajectory analysis in ps")
    parser.add_argument('-step', '--step', type = float, help = "Use this flag to step size for trajectory analysis in ps")
    parser.add_argument('-control', '--control', action = "store_true", help = "For control simulation")
    parser.add_argument('-lpl', '--lpl', action = "store_true", help = "For simulations with 25LPL")
    parser.add_argument('-lf', '--lf', type = str, help = "Provide pkl file containing leaflet information")
    
    parser.add_argument('-APL', '--APL', action = "store_true", help = "Use this flag to obtain Area Per Lipid")
    parser.add_argument('-curvature', '--curvature', action = "store_true", help = "Use this flag to perform curvature analysis")
    parser.add_argument('-SCC', '--SCC', action = "store_true", help = "Use this flag to obtain SCC order parameters")
    parser.add_argument('-mixing_entropy', '--mixing_entropy', action = "store_true", help = "Use this flag to calculate binary mixing entropy")
    parser.add_argument('-lateral_diff', '--lateral_diff', action = "store_true", help  = "Use this flag to obtain lateral diffusion coefficients of lipids")
    parser.add_argument('-com_removal_sel', '--com_removal_sel', type = str, help = "Use this flag to select all residues in the membrane for removing membrane center of mass movement while calculating lateral diffusion")
    parser.add_argument('-distance_distribution', '--distance_distribution', action = "store_true", help = "Use this flag to produce mp4 files showing the time evolution intra and inter phase headgroup distance distribution")
    parser.add_argument('-line_tension', '--line_tension', action = "store_true", help = "Use this flag to calculate interfacial line tension between circular interfaces")
    
    
    parser.add_argument('-multi_process', '--multi_process', action = "store_true", help = "Use this flag to enable multiprocessing.")
    parser.add_argument('-n_nodes', '--n_nodes', type = int, default = 2, help = "Use this flag to define the number of nodes to use for multiprocess analysis. Default value is 2.")
   
    
    args = parser.parse_args()


def Calc_Area_Per_Lipid(Args):
    print("Loading universes.")
    
    u = mda.Universe(Args.s, Args.f)
    
    print("Assigning Leaflets")
    
    dt = round(u.trajectory.dt, 3)
    
    if Args.t0 == None:
        b = 0
    elif Args.t0 != None:
        b = int(Args.t0/dt)
    
    if Args.tf == None:
        e = len(u.trajectory)
    elif Args.tf != None:
        e = int(Args.tf/dt)
    
    if Args.step == None:
        st = 1
    elif Args.step != None:
        st = int(Args.step/dt)
    
    leaflets = AssignLeaflets(u, Args.lipid_sel)
    leaflets.run(verbose = True, start = b, stop = e, step = st)
    
    print("\n")
    print("Done Assigning leaflets!")
    
    Area_Per_Lipid = APL(universe = u, lipid_sel = Args.lipid_sel, leaflets = leaflets.leaflets)
    Area_Per_Lipid.run(verbose = True, start = b, stop = e, step = st)
    
    with open(Args.save, "wb") as f:
        pickle.dump(Area_Per_Lipid, f)
    
    fig = plt.figure(figsize = (22, 15), dpi = 500)
    ax1 = plt.subplot2grid((2, 1), (0, 0), rowspan = 1, colspan = 2)
    ax2 = plt.subplot2grid((2, 1), (1, 0), rowspan = 1, colspan = 2)
    
    im = {"aspect" : "equal", "interpolation" : "gaussian"}

    cb_1 = {"label" : "$\AA^{2}$", "shrink":0.7, "ax" : "ax1"}
    cb_2 = {"label" : "$\AA^{2}$", "shrink":0.7, "ax" : "ax2"}
    
    APL_Upper = Area_Per_Lipid.project_area(lipid_sel = Args.lipid_sel, filter_by = leaflets.leaflets == 1, bins = 100, cbar = True, imshow_kws = im, ax = ax1, cmap = "rocket_r", vmin = 40, vmax = 80)
    APL_Lower = Area_Per_Lipid.project_area(lipid_sel = Args.lipid_sel, filter_by = leaflets.leaflets == -1, bins = 100, cbar = True, imshow_kws = im, ax = ax2, cmap = "rocket_r", vmin = 40, vmax = 80)

    out_name =  os.path.splitext(Args.o)[0]
    
    out_up = out_name + "_Upper.pkl"
    out_low = out_name + "_Lower.pkl"
    
    with open(out_up, "wb") as f:
        pickle.dump(APL_Upper, f, protocol = 4)
    
    with open(out_low, "wb") as f:
        pickle.dump(APL_Lower, f, protocol = 4)


    ax1.set_title("Area Per Lipid", fontsize=32, weight="bold",pad=40)
    ax1.set_ylabel("Upper", fontsize=28, weight="bold", labelpad=60, rotation='horizontal')
    ax2.set_ylabel("Lower", fontsize=28, weight="bold", labelpad=60, rotation='horizontal')
    
    for ax in [ax1,ax2]:
        ax.spines['top'].set_linewidth(3)
        ax.spines['bottom'].set_linewidth(3)
        ax.spines['left'].set_linewidth(3)
        ax.spines['right'].set_linewidth(3)
        ax.xaxis.set_minor_locator(AutoMinorLocator(2))
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
        ax.tick_params(which="major",length=8,width=3, right=False, top=False)
        ax.tick_params(which="minor", length=5,width=3, right=False, top=False)
        ax.set_aspect('equal')
        ax.grid(visible=True,which='major',axis='both', color='black',linestyle='-.',alpha=0.5)
        ax.set_xlim(0)
        ax.set_ylim(0)
    
    #ax1.set_yticklabels(fontsize = 16, weight = "bold")
    #ax2.set_yticklabels(fontsize = 16, weight = "bold")
    #ax1.set_xticklabels(fontsize = 16, weight = "bold")
    #ax2.set_xticklabels(fontsize = 16, weight = "bold")

    #plt.subplots_adjust(wspace=0.5,hspace=0.05)
    
    plt.savefig(Args.o, dpi = 500)

    print("Calculating Moving Time Average")

    Avg = np.mean(Area_Per_Lipid.areas, axis = 0)

    window = 50
    
    MTA = []
    for i in tqdm(range(0,len(Avg)-window+1)):
        dt1 = np.mean(Avg[i:i+window])
        MTA.append(dt1)
        
        
    out_txt = out_name + '.txt'
    
    np.savetxt(out_txt, MTA, header = "Avg APL", comments = '')
    
    
def Calc_SCC_OP(Args):
    print("Loading universe.")
    
    u = mda.Universe(Args.s, Args.f)
    
    print("Assigning Leaflets")
    
    dt = round(u.trajectory.dt, 3)
    
    if Args.t0 == None:
        st = 0
        Args.t0 = 0
    elif Args.t0 != None:
        st = int(Args.t0/dt)
    
    if Args.tf == None:
        en = len(u.trajectory)
        Args.tf = en
    elif Args.tf != None:
        en = int(Args.tf/dt)
    
    if Args.step == None:
        stp = 1
        Args.step = stp
    elif Args.step != None:
        stp = int(Args.step/dt)
    T = list(range(st, en, stp))
    print(f"SCC order parameter to be calculated between {Args.t0} ps/Frame {T[0]} and {Args.tf} ps/Frame {T[-1]} with a time-step of {Args.step} ps/{T[1] - T[0]} frames.")
    print("\n")
    print("\n")
    print("\n")
    
    leaflets = AssignLeaflets(u, Args.lipid_sel)
    leaflets.run(verbose = True, start = st, stop = en, step = stp)
    
    #out_name, ext = os.path.splitext(Args.o)[0], os.path.splitext(Args.o)[-1]
    
    
    u_sn1 = SCC(universe = u, tail_sel = "name ??A")
    u_sn1.run(verbose = True, start = st, stop = en, step = stp)
    
    u_sn2 = SCC(universe = u, tail_sel = "name ??B")
    u_sn2.run(verbose = True, start = st, stop = en, step = stp)
    
    
    #print("sn1 OP count:", len(u_sn1.order_parameters))  # should be > 0
    #print("sn2 OP count:", len(u_sn2.order_parameters))
    #print("sn1 total weight:", np.sum(u_sn1.lipid_weights))
    #print("sn2 total weight:", np.sum(u_sn2.lipid_weights))
    #print("sn1 example OP:", u_sn1.order_parameters[0] if u_sn1.order_parameters else "None")

    
    print("Saving data \n")
    print("\n")
    print("\n")
    #out1 = Args.save + "_SCC_Order_Parameter_Sn1.npy"
    #out2 = Args.save + "_SCC_Order_Parameter_Sn2.npy"

    out = os.path.splitext(Args.save)[0]
    sn1_out = out + '_sn1.pkl'
    sn2_out = out + '_sn2.pkl'    

    with open(sn1_out, "wb") as f:
        pickle.dump(u_sn1, f, protocol = 4)
    with open(sn2_out, "wb") as f:
        pickle.dump(u_sn2, f, protocol = 4)
    
    #np.save(out1, u_sn1, protocol = 4)
    #print("Done saving 1")
    #np.save(out2, u_sn2, protocol = 4)
    #print("Done saving 2")
    
    #print("\n")
    #print("\n")
    #print("Done saving")
    
    
    scc = SCC.weighted_average(u_sn1, u_sn2)
    
    with open(Args.save, "wb") as f:
        pickle.dump(scc, f, protocol = 4)
    
    


def Calc_Memb_Curvature(Args):
    print("Loading universe.")
    
    u = mda.Universe(Args.s, Args.f)
    
    print("Assigning Leaflets")
    
    dt = round(u.trajectory.dt, 3)
    
    if Args.t0 == None:
        st = 0
        Args.t0 = 0
    elif Args.t0 != None:
        st = int(Args.t0/dt)
    
    if Args.tf == None:
        en = len(u.trajectory)
        Args.tf = en
    elif Args.tf != None:
        en = int(Args.tf/dt)
    
    if Args.step == None:
        stp = 1
        Args.step = stp
    elif Args.step != None:
        stp = int(Args.step/dt)
    T = list(range(st, en, stp))
    print(f"Membrane curvature to be calculated between {Args.t0} ps/Frame {T[0]} and {Args.tf} ps/Frame {T[-1]} with a time-step of {Args.step} ps/{T[1] - T[0]} frames.")
    print("\n")
    print("\n")
    print("\n")
    
    leaflets = AssignLeaflets(u, Args.lipid_sel)
    leaflets.run(verbose = True, start = st, stop = en, step = stp)
    
    out_name, ext = os.path.splitext(Args.o)[0], os.path.splitext(Args.o)[-1]
    
    
    #Determining which lipids are on the top and bottom leaflets
    
    upper = []
    lower = []
    mid   = []
    
    for i in range(0,len(leaflets.leaflets[:,1])):
        if (leaflets.leaflets[i,1]==1):
            upper.append(i+1)
        elif (leaflets.leaflets[i,1]==-1):
            lower.append(i+1)
        else:
            mid.append(i+1)
    print(len(upper), len(lower),len(mid))
    
    Curv_Upper = MembraneCurvature(u, select = 'resid %s and (name PO4 or name ROH)'%(" ".join(map(str,upper))),n_x_bins=10,n_y_bins=10,wrap=True).run(verbose=True, start = st, stop = en, step = stp)
    Curv_Lower = MembraneCurvature(u, select = 'resid %s and (name PO4 or name ROH)'%(" ".join(map(str,lower))),n_x_bins=10,n_y_bins=10,wrap=True).run(verbose=True, start = st, stop = en, step = stp)
    
    pkl_upper = out_name + "_Upper.pkl"
    pkl_lower = out_name + "_Lower.pkl"
    
    with open(pkl_upper, "wb") as f:
        pickle.dump(Curv_Upper, f, protocol = 4)
    
    with open(pkl_lower, "wb") as f:
        pickle.dump(Curv_Lower, f, protocol = 4)
    
    '''
    Mean_Curv_Upper_Avg = Curv_Upper.results.average_mean
    Mean_Curv_Lower_Avg = Curv_Lower.results.average_mean
    
    Gaussian_Curv_Upper_Avg = Curv_Upper.results.average_gaussian
    Gaussian_Curv_Lower_Avg = Curv_Lower.results.average_gaussian
    
    Surface_Height_Upper = Curv_Upper.results.average_z_surface
    Surface_Height_Lower = Curv_Lower.results.average_z_surface
    mc = [Mean_Curv_Upper_Avg, Mean_Curv_Lower_Avg]
    max_ = max([np.max(abs(h)) for h in mc])
    
    fig = plt.figure(num = 0, dpi = 300)
    ax1 = plt.subplot2grid((2, 1), (0, 0), rowspan = 1, colspan = 2)
    ax2 = plt.subplot2grid((2, 1), (1, 0), rowspan = 1, colspan = 2)
    
    for ax, rs in zip([ax1, ax2], mc):
        rs = ndimage.zoom(rs, 1, mode='wrap', order=1)
        levs = np.linspace(-max_, max_, 50)
        im = ax.contourf(rs.T, cmap='afmhot', origin='lower', levels=levs, vmin=-max_, vmax=max_)
    
    ax1.set_title("Mean Curvature", fontsize = 32, weight = "bold", pad = 40)
    ax1.set_ylabel("Upper", fontsize = 28, weight = "bold", labelpad = 100, rotation = "horizontal")
    ax2.set_ylabel("Lower", fontsize = 28, weight = "bold", labelpad = 100, rotation = "horizontal")
    
    for ax in [ax1,ax2]:
        ax.spines['top'].set_linewidth(3)
        ax.spines['bottom'].set_linewidth(3)
        ax.spines['left'].set_linewidth(3)  
        ax.spines['right'].set_linewidth(3)
        ax.xaxis.set_minor_locator(AutoMinorLocator(2))
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
        ax.tick_params(which="major",length=8,width=3)
        ax.tick_params(which="minor", length=5,width=3)
        ax.set_aspect('equal')
        ax.set_xlim(0)
        ax.set_ylim(0)
        ax.grid(visible=True,which='major',axis='both', color='black',linestyle='-.',alpha=0.5)
        #ax.set_xticks([0,2,4,6])
        #ax.set_yticks([0,2,4,6])
    
    plt.subplots_adjust(wspace=0.5,hspace=0.05)
    
    cbar = plt.colorbar(im, ticks=[-max_, max_], orientation='vertical', ax=ax, shrink=0.7)
    cbar.set_ticklabels([-max_, max_])
    cbar.ax.tick_params(labelsize=16, width=0.5)
    cbar.set_label(r"$\bf{\AA^{-1}}$", fontsize=18, labelpad=6)
    
    out_mean = out_name + "Mean" + ext
    
    plt.savefig(out_mean, dpi = 500)
    
    
    gc = [Gaussian_Curv_Upper_Avg, Gaussian_Curv_Lower_Avg]
    max_ = max([np.max(abs(h)) for h in gc])
    
    fig = plt.figure(num = 1, dpi = 300)
    ax1 = plt.subplot2grid((2, 1), (0, 0), rowspan = 1, colspan = 2)
    ax2 = plt.subplot2grid((2, 1), (1, 0), rowspan = 1, colspan = 2)
    
    for ax, rs in zip([ax1, ax2], gc):
        rs = ndimage.zoom(rs, 1, mode='wrap', order=1)
        levs = np.linspace(-max_, max_, 50)
        im = ax.contourf(rs.T, cmap='afmhot', origin='lower', levels=levs, vmin=-max_, vmax=max_)
    
    ax1.set_title("Gaussian Curvature", fontsize = 32, weight = "bold", pad = 40)
    ax1.set_ylabel("Upper", fontsize = 28, weight = "bold", labelpad = 100, rotation = "horizontal")
    ax2.set_ylabel("Lower", fontsize = 28, weight = "bold", labelpad = 100, rotation = "horizontal")
    
    for ax in [ax1,ax2]:
        ax.spines['top'].set_linewidth(3)
        ax.spines['bottom'].set_linewidth(3)
        ax.spines['left'].set_linewidth(3)  
        ax.spines['right'].set_linewidth(3)
        ax.xaxis.set_minor_locator(AutoMinorLocator(2))
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
        ax.tick_params(which="major",length=8,width=3)
        ax.tick_params(which="minor", length=5,width=3)
        ax.set_aspect('equal')
        ax.set_xlim(0)
        ax.set_ylim(0)
        ax.grid(visible=True,which='major',axis='both', color='black',linestyle='-.',alpha=0.5)
        #ax.set_xticks([0,2,4,6])
        #ax.set_yticks([0,2,4,6])
    
    plt.subplots_adjust(wspace=0.5,hspace=0.05)
    
    cbar = plt.colorbar(im, ticks=[-max_, max_], orientation='vertical', ax=ax, shrink=0.7)
    cbar.set_ticklabels([-max_, max_])
    cbar.ax.tick_params(labelsize=16, width=0.5)
    cbar.set_label(r"$\bf{\AA^{-1}}$", fontsize=18, labelpad=6)
    
    out_gauss = out_name + "Gaussian" + ext
    
    plt.savefig(out_gauss, dpi = 500)
    '''


            

def Calc_Mixing_Entropy_New(args):
    u, Args, n_lipids, Selections, Lipid_Names, Total_Sel, lf = args[0], args[1], args[2], args[3], args[4], args[5], args[6]
    #Taking frame as input. If not working, then do it the way they have done by selecting for 0'th frame and then shifting to the i'th frame
    tot_lipids = u.select_atoms(Total_Sel)

    lipid1, lipid2 = Lipid_Names

    lpd_atms_up = u.select_atoms("name PO4")[lf.leaflets[:,0] == 1]
    lpd_atms_down = u.select_atoms("name PO4")[lf.leaflets[:,0] == -1]
    
    LPD_Atoms = [lpd_atms_up, lpd_atms_down]
    
    Pxyz_up = lpd_atms_up.positions
    Pxyz_down = lpd_atms_down.positions
    
    Pxy_up = lpd_atms_up.positions[:,:2]
    Pxy_down = lpd_atms_down.positions[:,:2]
    
    #Creating atom lists to track voronoi cell atoms
    
    atm_list_up = []
    atm_list_down = []

    for a in range(Pxyz_up.shape[0]):
        atm_list_up.append([Pxyz_up[a,0], Pxyz_up[a,1], lpd_atms_up[a].resname])
    for a in range(Pxyz_down.shape[0]):
        atm_list_down.append([Pxyz_down[a,0], Pxyz_down[a,1], lpd_atms_down[a].resname])
    
    
    Atom_Lists = [atm_list_up, atm_list_down]
    Atom_Lists_Mod = []
    Atom_XYs = []
    #Introducing periodic boundary conditions
    
    x_box = u.dimensions[0]
    y_box = u.dimensions[1]
    
    for atm_list in Atom_Lists:
        xplus = []
        xminus = []
        xyplus = []
        xyminus = []
        
        for atm in range(len(atm_list)):
            xplus.append([atm_list[atm][0] + x_box, atm_list[atm][1], atm_list[atm][2]])
            xminus.append([atm_list[atm][0] - x_box, atm_list[atm][1], atm_list[atm][2]])
        
        atm_list_px = atm_list + xplus + xminus
        
        for atm in range(len(atm_list_px)):
            xyplus.append([atm_list_px[atm][0], atm_list_px[atm][1] + y_box, atm_list_px[atm][2]])
            xyminus.append([atm_list_px[atm][0], atm_list_px[atm][1] - y_box, atm_list_px[atm][2]])
        
        atm_list_p = atm_list_px + xyplus + xyminus
        
        Atom_Lists_Mod.append(atm_list_p)
        
        atm_xy = []
        
        for i in range(len(atm_list_p)):
            atm_xy.append([atm_list_p[i][0], atm_list_p[i][1]])
        
        Atom_XYs.append(atm_xy)
    
    atm_xy_up, atm_xy_down = Atom_XYs
    atm_list_p_up, atm_list_p_down = Atom_Lists_Mod
    
    vor_up = Voronoi(atm_xy_up)
    vor_s_up = Voronoi(Pxy_up)
    vertices_up = vor_up.vertices
    ridge_points_up = vor_up.ridge_points
    
    vor_down = Voronoi(atm_xy_down)
    vor_s_down = Voronoi(Pxy_down)
    vertices_down = vor_down.vertices
    ridge_points_down = vor_down.ridge_points
    
    Vor = [vor_up, vor_down]
    Vor_s = [vor_s_up, vor_s_down]
    Vertices = [vertices_up, vertices_down]
    Ridge_Points = [ridge_points_up, ridge_points_down]
    R_Lengths = [len(ridge_points_up), len(ridge_points_down)]
    
    
    Similar_Contacts = []
    Dissimilar_Contacts = []
    Total_Contacts = []
    Contact_Fractions = []
    Mixing_Entropy = []
    Avg_Contacts = []
    
    for r in range(len(R_Lengths)):
        Lpd1_Lpd1_I = 0
        Lpd2_Lpd2_I = 0
        Lpd1_Lpd2_I = 0
    
        Lpd1_Lpd1_E = 0
        Lpd2_Lpd2_E = 0
        Lpd1_Lpd2_E = 0

        r_length = R_Lengths[r]
        atm_list_p = Atom_Lists_Mod[r]
        atm_list = Atom_Lists[r]
        ridge_points = Ridge_Points[r]
        
        
        for k in range(r_length):
            ridge_k = ridge_points[k]
            Li = atm_list_p[int(ridge_k[0])]
            Lj = atm_list_p[int(ridge_k[1])]
        
            #Lipids within the box
            if 0 < Li[0] < x_box and 0 < Li[1] < y_box and 0 < Lj[0] < x_box and 0 < Lj[1] < y_box:
            
                if Li[2] == lipid1 and Lj[2] == lipid1:
                    Lpd1_Lpd1_I += 1
                
                if Li[2] == lipid2 and Lj[2] == lipid2:
                    Lpd2_Lpd2_I += 1
                
                if Li[2] == lipid1 and Lj[2] == lipid2:
                    Lpd1_Lpd2_I += 1
                
                if Li[2] == lipid2 and Lj[2] == lipid1:
                    Lpd1_Lpd2_I += 1
    
            #Lipids at the edge of the box
            if 0 <= Li[0] < x_box and 0 <= Li[1] < y_box or 0 <= Lj[0] < x_box and 0 <= Lj[1] < y_box :

                if Li[2] == lipid1 and Lj[2] == lipid1:
                    Lpd1_Lpd1_E = Lpd1_Lpd1_E + 1
                    
                if Li[2] == lipid2 and Lj[2] == lipid2:
                    Lpd2_Lpd2_E = Lpd2_Lpd2_E + 1
                    
                if Li[2] == lipid1 and Lj[2] == lipid2:
                    Lpd1_Lpd2_E  = Lpd1_Lpd2_E + 1
                    
                if Li[2] == lipid2 and Lj[2] == lipid1:
                    Lpd1_Lpd2_E = Lpd1_Lpd2_E + 1

            
        #Total Contacts
        Lpd1_Lpd1 = Lpd1_Lpd1_I + (Lpd1_Lpd1_E - Lpd1_Lpd1_I)/2
        Lpd2_Lpd2 = Lpd2_Lpd2_I + (Lpd2_Lpd2_E - Lpd2_Lpd2_I)/2
        Lpd1_Lpd2 = Lpd1_Lpd2_I + (Lpd1_Lpd2_E - Lpd1_Lpd2_I)/2
        
        sum_bonds = Lpd1_Lpd1 + Lpd2_Lpd2 + Lpd1_Lpd2
        
        SL = Lpd1_Lpd1 + Lpd2_Lpd2
        DL = Lpd1_Lpd2
        
        X_SL = float(SL)/float(sum_bonds)
        X_DL = float(DL)/float(sum_bonds)
        
        mix_entropy = -(X_SL*np.log2(X_SL) + X_DL*np.log2(X_DL))
        
        sum_bonds = Lpd1_Lpd1 + Lpd2_Lpd2
        avg_bonds = float(sum_bonds)/float(len(atm_list))
        
        Similar_Contacts.append([Lpd1_Lpd1, Lpd2_Lpd2])
        Dissimilar_Contacts.append([Lpd1_Lpd2])
        Total_Contacts.append(sum_bonds)
        Contact_Fractions.append([X_SL, X_DL])
        Mixing_Entropy.append(mix_entropy)
        Avg_Contacts.append(avg_bonds)
    
    return(Similar_Contacts, Dissimilar_Contacts, Total_Contacts, Avg_Contacts, Mixing_Entropy)


def Calc_Mixing_Entropy_New_4(args):
    u, Args, n_lipids, Selections, Lipid_Names, Total_Sel,lf = args[0], args[1], args[2], args[3], args[4], args[5], args[6]
    #Taking frame as input. If not working, then do it the way they have done by selecting for 0'th frame and then shifting to the i'th frame
    tot_lipids = u.select_atoms(Total_Sel)
    
    
    lipid1, lipid2, lipid3 = Lipid_Names

    lpd_atms_up = u.select_atoms("name PO4")[lf.leaflets[:,0] == 1]
    lpd_atms_down = u.select_atoms("name PO4")[lf.leaflets[:,0] == -1]
    
    LPD_Atoms = [lpd_atms_up, lpd_atms_down]
    
    Pxyz_up = lpd_atms_up.positions
    Pxyz_down = lpd_atms_down.positions
    
    Pxy_up = lpd_atms_up.positions[:,:2]
    Pxy_down = lpd_atms_down.positions[:,:2]
    
    #Creating atom lists to track voronoi cell atoms
    
    atm_list_up = []
    atm_list_down = []

    for a in range(len(Pxyz_up)):
        atm_list_up.append([Pxyz_up[a,0], Pxyz_up[a,1], lpd_atms_up[a].resname])
    for a in range(len(Pxyz_down)):
        atm_list_down.append([Pxyz_down[a,0], Pxyz_down[a,1], lpd_atms_down[a].resname])
    
    
    Atom_Lists = [atm_list_up, atm_list_down]
    Atom_Lists_Mod = []
    Atom_XYs = []
    #Introducing periodic boundary conditions
    
    x_box = u.dimensions[0]
    y_box = u.dimensions[1]
    
    for atm_list in Atom_Lists:
        xplus = []
        xminus = []
        xyplus = []
        xyminus = []
        
        for atm in range(len(atm_list)):
            xplus.append([atm_list[atm][0] + x_box, atm_list[atm][1], atm_list[atm][2]])
            xminus.append([atm_list[atm][0] - x_box, atm_list[atm][1], atm_list[atm][2]])
        
        atm_list_px = atm_list + xplus + xminus
        
        for atm in range(len(atm_list_px)):
            xyplus.append([atm_list_px[atm][0], atm_list_px[atm][1] + y_box, atm_list_px[atm][2]])
            xyminus.append([atm_list_px[atm][0], atm_list_px[atm][1] - y_box, atm_list_px[atm][2]])
        
        atm_list_p = atm_list_px + xyplus + xyminus
        
        Atom_Lists_Mod.append(atm_list_p)
        
        atm_xy = []
        
        for i in range(len(atm_list_p)):
            atm_xy.append([atm_list_p[i][0], atm_list_p[i][1]])
        
        Atom_XYs.append(atm_xy)
    
    atm_xy_up, atm_xy_down = Atom_XYs
    atm_list_p_up, atm_list_p_down = Atom_Lists_Mod
    
    vor_up = Voronoi(atm_xy_up)
    vor_s_up = Voronoi(Pxy_up)
    vertices_up = vor_up.vertices
    ridge_points_up = vor_up.ridge_points
    
    vor_down = Voronoi(atm_xy_down)
    vor_s_down = Voronoi(Pxy_down)
    vertices_down = vor_down.vertices
    ridge_points_down = vor_down.ridge_points
    
    Vor = [vor_up, vor_down]
    Vor_s = [vor_s_up, vor_s_down]
    Vertices = [vertices_up, vertices_down]
    Ridge_Points = [ridge_points_up, ridge_points_down]
    R_Lengths = [len(ridge_points_up), len(ridge_points_down)]
    
    
    Similar_Contacts = []
    Dissimilar_Contacts = []
    Total_Contacts = []
    Contact_Fractions = []
    Mixing_Entropy = []
    Avg_Contacts = []
    
    for r in range(len(R_Lengths)):
        Lpd1_Lpd1_I = 0
        Lpd2_Lpd2_I = 0
        Lpd3_Lpd3_I = 0
        Lpd1_Lpd2_I = 0
        Lpd1_Lpd3_I = 0
        Lpd2_Lpd3_I = 0
    
        Lpd1_Lpd1_E = 0
        Lpd2_Lpd2_E = 0
        Lpd3_Lpd3_E = 0
        Lpd1_Lpd2_E = 0
        Lpd1_Lpd3_E = 0
        Lpd2_Lpd3_E = 0
        

        r_length = R_Lengths[r]
        atm_list_p = Atom_Lists_Mod[r]
        atm_list = Atom_Lists[r]
        ridge_points = Ridge_Points[r]
        
        
        for k in range(r_length):
            ridge_k = ridge_points[k]
            Li = atm_list_p[int(ridge_k[0])]
            Lj = atm_list_p[int(ridge_k[1])]
        
            #Lipids within the box
            if 0 < Li[0] < x_box and 0 < Li[1] < y_box and 0 < Lj[0] < x_box and 0 < Lj[1] < y_box:
            
                if Li[2] == lipid1 and Lj[2] == lipid1:
                    Lpd1_Lpd1_I += 1
                
                if Li[2] == lipid2 and Lj[2] == lipid2:
                    Lpd2_Lpd2_I += 1
                
                if Li[2] == lipid3 and Lj[2] == lipid3:
                    Lpd3_Lpd3_I += 1
                
                
                if Li[2] == lipid1 and Lj[2] == lipid2:
                    Lpd1_Lpd2_I += 1
                
                if Li[2] == lipid2 and Lj[2] == lipid1:
                    Lpd1_Lpd2_I += 1
                
                if Li[2] == lipid2 and Lj[2] == lipid3:
                    Lpd2_Lpd3_I += 1
                
                if Li[2] == lipid3 and Lj[2] == lipid2:
                    Lpd2_Lpd3_I += 1
                
                if Li[2] == lipid1 and Lj[2] == lipid3:
                    Lpd1_Lpd3_I += 1
                
                if Li[2] == lipid3 and Lj[2] == lipid1:
                    Lpd1_Lpd3_I += 1
                
                
    
            #Lipids at the edge of the box
            if 0 <= Li[0] < x_box and 0 <= Li[1] < y_box or 0 <= Lj[0] < x_box and 0 <= Lj[1] < y_box :

                if Li[2] == lipid1 and Lj[2] == lipid1:
                    Lpd1_Lpd1_E += 1
                
                if Li[2] == lipid2 and Lj[2] == lipid2:
                    Lpd2_Lpd2_E += 1
                
                if Li[2] == lipid3 and Lj[2] == lipid3:
                    Lpd3_Lpd3_E += 1
                
                
                if Li[2] == lipid1 and Lj[2] == lipid2:
                    Lpd1_Lpd2_E += 1
                
                if Li[2] == lipid2 and Lj[2] == lipid1:
                    Lpd1_Lpd2_E += 1
                
                if Li[2] == lipid2 and Lj[2] == lipid3:
                    Lpd2_Lpd3_E += 1
                
                if Li[2] == lipid3 and Lj[2] == lipid2:
                    Lpd2_Lpd3_E += 1
                
                if Li[2] == lipid1 and Lj[2] == lipid3:
                    Lpd1_Lpd3_E += 1
                
                if Li[2] == lipid3 and Lj[2] == lipid1:
                    Lpd1_Lpd3_E += 1
                
                
            
        #Total Contacts. Must modify from here on!!
        Lpd1_Lpd1 = Lpd1_Lpd1_I + (Lpd1_Lpd1_E - Lpd1_Lpd1_I)/2
        Lpd2_Lpd2 = Lpd2_Lpd2_I + (Lpd2_Lpd2_E - Lpd2_Lpd2_I)/2
        Lpd3_Lpd3 = Lpd3_Lpd3_I + (Lpd3_Lpd3_E - Lpd3_Lpd3_I)/2
        Lpd1_Lpd2 = Lpd1_Lpd2_I + (Lpd1_Lpd2_E - Lpd1_Lpd2_I)/2
        Lpd1_Lpd3 = Lpd1_Lpd3_I + (Lpd1_Lpd3_E - Lpd1_Lpd3_I)/2
        Lpd2_Lpd3 = Lpd2_Lpd3_I + (Lpd2_Lpd3_E - Lpd2_Lpd3_I)/2
        
        sum_bonds = Lpd1_Lpd1 + Lpd2_Lpd2 + Lpd3_Lpd3 + Lpd1_Lpd2 + Lpd1_Lpd3 + Lpd2_Lpd3
        
        SL = Lpd1_Lpd1 + Lpd2_Lpd2 + Lpd3_Lpd3
        DL = Lpd1_Lpd2 + Lpd1_Lpd3 + Lpd2_Lpd3
        
        X_SL = float(SL)/float(sum_bonds)
        X_DL = float(DL)/float(sum_bonds)
        
        mix_entropy = -(X_SL*np.log2(X_SL) + X_DL*np.log2(X_DL))
        
        sum_bonds = Lpd1_Lpd1 + Lpd2_Lpd2 + Lpd3_Lpd3
        avg_bonds = float(sum_bonds)/float(len(atm_list))
        
        Similar_Contacts.append([Lpd1_Lpd1, Lpd2_Lpd2, Lpd3_Lpd3])
        Dissimilar_Contacts.append([Lpd1_Lpd2, Lpd1_Lpd3, Lpd2_Lpd3])
        Total_Contacts.append(sum_bonds)
        Contact_Fractions.append([X_SL, X_DL])
        Mixing_Entropy.append(mix_entropy)
        Avg_Contacts.append(avg_bonds)
    
    return(Similar_Contacts, Dissimilar_Contacts, Total_Contacts, Avg_Contacts, Mixing_Entropy)



def Calc_Mix_Entropy(Args):
    u = mda.Universe(Args.s, Args.f)
    
    if Args.t0 == None:
        Args.t0 = u.trajectory[0].time
    if Args.tf == None:
        Args.tf = u.trajectory[-1].time
    if Args.step == None:
        Args.step = round(u.trajectory.dt, 3)
    
    leaflet = pkl.load(open(Args.lf,"rb"))
    
    dt = round(u.trajectory.dt, 3)
    
    T = list(range(int(Args.t0/dt), int(Args.tf/dt)+1, int(Args.step/dt)))
    T1 = np.array(T)*dt
    
    step = int(Args.step/dt)
    
    print(f"Mixing entropy to be calculated between {Args.t0} ps/Frame {T[0]} and {Args.tf} ps/Frame {T[-1]} with a time-step of {Args.step} ps/{T[1] - T[0]} frames.")
    print("\n")
    print("\n")
    print("\n")
    #print("How many kinds of lipids are there in your system?")
    if Args.o[:2] == "P0":
        n_lipids = 2
        Selections = ["name PO4","name PO4"] 
        Lipid_Names = ["DAPC","DPPC"] ## has to maintain Ld-Lo order
    else:
        n_lipids = 3
        Selections = ["name PO4","name PO4","name PO4"]
        Lipid_Names = ["DAPC","DPPC","PPC"] ## has to maintain Ld-Lo order
    
    if n_lipids == 2 or n_lipids == 3:
        S_Mix_Lower = np.zeros(len(T), dtype = float)
        S_Mix_Upper = np.zeros(len(T), dtype = float)
    else:
        raise Exception("Analysis supported only for ternary and quaternary lipid mixtures")
    #Selections = []
    #Lipid_Names = []
    #for i in range(1, n_lipids + 1):
    #    a = input(f"Enter MDAnalysis selection string for lipid type {i} headgroup: ")
    #    b = input(f"Enter residue name for lipid type {i}: ")
    #    Selections.append(a)
    #    Lipid_Names.append(b)
        
    print("Selections are: ")
    print(Selections)
    
    Total_Sel = ''
    
    for i in range(len(Selections)):
        if i == 0:
            Total_Sel += Selections[i]
        else:
            Total_Sel += ' or (' + Selections[i] + ')'
    
    S_Mix_Up = []
    S_Mix_Down = []
    
    if n_lipids == 2:
        Similar_Contacts_Up = np.zeros([len(T), 2])
        Dissimilar_Contacts_Up = np.zeros([len(T), 1])
        Total_Contacts_Up = np.zeros(len(T))
        Avg_Contacts_Up = np.zeros(len(T))
        Mixing_Entropy_Up = np.zeros(len(T))
        
        Similar_Contacts_Down = np.zeros([len(T), 2])
        Dissimilar_Contacts_Down = np.zeros([len(T), 1])
        Total_Contacts_Down = np.zeros(len(T))
        Avg_Contacts_Down = np.zeros(len(T))
        Mixing_Entropy_Down = np.zeros(len(T))
        
        results = []

        if Args.multi_process == False:
            for t in tqdm(T):
                u.trajectory[t]
                
                Frame_Info = Calc_Mixing_Entropy_New((u, Args, n_lipids, Selections, Lipid_Names, Total_Sel, leaflet))
                #return(Similar_Contacts, Dissimilar_Contacts, Total_Contacts, Avg_Contacts, Mixing_Entropy)
                #print(Frame_Info[0])
                Similar_Contacts_Up[int(t/step)] = Frame_Info[0][0]
                Dissimilar_Contacts_Up[int(t/step)] = Frame_Info[1][0]
                Total_Contacts_Up[int(t/step)] = Frame_Info[2][0]
                Avg_Contacts_Up[int(t/step)] = Frame_Info[3][0]
                Mixing_Entropy_Up[int(t/step)] = Frame_Info[4][0]
                    
                Similar_Contacts_Down[int(t/step)] = Frame_Info[0][1]
                Dissimilar_Contacts_Down[int(t/step)] = Frame_Info[1][1]
                Total_Contacts_Down[int(t/step)] = Frame_Info[2][1]
                Avg_Contacts_Down[int(t/step)] = Frame_Info[3][1]
                Mixing_Entropy_Down[int(t/step)] = Frame_Info[4][1]
        elif Args.multi_process == True:
            chunk_size = Args.n_nodes
            num_chunks = len(T)//chunk_size
            remainder = len(T) % chunk_size

            start = 0
            Chunks = []

            for i in range(num_chunks):
                Chunks.append(np.array(T[start: start + chunk_size]))
                start += chunk_size

            if remainder != 0:
                Chunks.append(np.array(T[start:]))
            
            print(f"Number of chunks of size {Args.n_nodes} to be processed are {num_chunks}")
            
            for i in tqdm(range(len(Chunks))):
                
                chunk = Chunks[i]
                Atom_Groups = []
                # print("\n")
                # print("\n")
                # print("Processing chunk number: ", i)
                # print("\n")
                # print("\n")
                for t in chunk:
                    u_new = u.copy()
                    u_new.trajectory[t]
                    ag = u_new.select_atoms("all")
                    Atom_Groups.append(ag)

                with concurrent.futures.ProcessPoolExecutor(max_workers=Args.n_nodes) as executor:
                    #Calc_Mixing_Entropy_New(u, Args, n_lipids, Selections, Lipid_Names, Total_Sel)
                    results += list(executor.map(Calc_Mixing_Entropy_New, [(Atom_Groups[j], Args, n_lipids, Selections, Lipid_Names, Total_Sel, leaflet) 
                                                                                 for j in range(len(Atom_Groups))]))
                    gc.collect()
                    #results += list(executor.map(errorbar_multiprocess,
                     #                [(Atom_Groups[j], chunk[j], Args, True) for j in range(len(Atom_Groups))]))
            
            
            for t in range(len(T)):
                result = results[t]
                Similar_Contacts_Up[t] = result[0][0]
                Dissimilar_Contacts_Up[t] = result[1][0]
                Total_Contacts_Up[t] = result[2][0]
                Avg_Contacts_Up[t] = result[3][0]
                Mixing_Entropy_Up[t] = result[4][0]
                    
                Similar_Contacts_Down[t] = result[0][1]
                Dissimilar_Contacts_Down[t] = result[1][1]
                Total_Contacts_Down[t] = result[2][1]
                Avg_Contacts_Down[t] = result[3][1]
                Mixing_Entropy_Down[t] = result[4][1]        
        
            
        
        print(Similar_Contacts_Up)
        print(Similar_Contacts_Down)
        
        Lpd1_Lpd1_Cont_Up = Similar_Contacts_Up[:, 0]
        Lpd2_Lpd2_Cont_Up = Similar_Contacts_Up[:, 1]
        
        Lpd1_Lpd2_Cont_Up = Dissimilar_Contacts_Up[:, 0]
        
        SL_up = Lpd1_Lpd1_Cont_Up + Lpd2_Lpd2_Cont_Up
        DL_up = Lpd1_Lpd2_Cont_Up
        
        X_SL_up = np.true_divide(SL_up, SL_up + DL_up)
        X_DL_up = np.true_divide(DL_up, SL_up + DL_up)
        
        s_mix_up = -((X_SL_up*np.log2(X_SL_up)) + (X_DL_up*np.log2(X_DL_up)))
        
        
        Lpd1_Lpd1_Cont_Down = Similar_Contacts_Down[:, 0]
        Lpd2_Lpd2_Cont_Down = Similar_Contacts_Down[:, 1]
        
        Lpd1_Lpd2_Cont_Down = Dissimilar_Contacts_Down[:, 0]
        
        SL_down = Lpd1_Lpd1_Cont_Down + Lpd2_Lpd2_Cont_Down
        DL_down = Lpd1_Lpd2_Cont_Down
        
        X_SL_down = np.true_divide(SL_down, SL_down + DL_down)
        X_DL_down = np.true_divide(DL_down, SL_down + DL_down)
        
        s_mix_down = -((X_SL_down*np.log2(X_SL_down)) + (X_DL_down*np.log2(X_DL_down)))
        
        
        Out_Df_Up = {"Time (ps)" : T1,
                     f"{Lipid_Names[0]} - {Lipid_Names[0]} Upper" : Lpd1_Lpd1_Cont_Up, 
                     f"{Lipid_Names[1]} - {Lipid_Names[1]} Upper" : Lpd2_Lpd2_Cont_Up,  
                     f"{Lipid_Names[0]} - {Lipid_Names[1]} Upper" : Lpd1_Lpd2_Cont_Up,
                     "smix_up" : Mixing_Entropy_Up,
                     "Similar Contacts (not including Cholesterol)" : SL_up, 
                     "Dissimilar Contacts (not including Cholesterol)" : DL_up}
        
        Out_Df_Down = {"Time (ps)" : T1,
                       f"{Lipid_Names[0]} - {Lipid_Names[0]} Lower" : Lpd1_Lpd1_Cont_Down, 
                       f"{Lipid_Names[1]} - {Lipid_Names[1]} Lower" : Lpd2_Lpd2_Cont_Down,  
                       f"{Lipid_Names[0]} - {Lipid_Names[1]} Lower" : Lpd1_Lpd2_Cont_Down,
                       "smix_down" : Mixing_Entropy_Down,
                       "Similar Contacts (not including Cholesterol)" : SL_down, 
                       "Dissimilar Contacts (not including Cholesterol)" : DL_down}
        
        Out_Df_Up = pnd.DataFrame(Out_Df_Up)
        Out_Df_Down = pnd.DataFrame(Out_Df_Down)
        
        out =  os.path.splitext(Args.o)[0]
        
        Out_Df_Up.to_csv(out + "_Upper.csv")
        Out_Df_Down.to_csv(out + "_Lower.csv")
        
        #matplotlib.rcParams['font.family'] = 'Arial'
        matplotlib.rcParams['text.latex.preamble']= r'\boldmath'
        
        plt.figure(num = 0, dpi = 500)
        plt.gca().spines['top'].set_linewidth(2)
        plt.gca().spines['right'].set_linewidth(2)
        plt.gca().spines['bottom'].set_linewidth(2)
        plt.gca().spines['left'].set_linewidth(2)
        plt.tick_params(width=2)
        plt.xlabel(r"Time (ps)", fontdict = {'fontweight' : 'bold', 'fontname' : 'Arial'})
        plt.ylabel(r"$S_{mix}^{Upper}$", fontdict={'fontweight' : 'bold', 'fontname' : 'Arial'})
        plt.title(r"Binary Mixing Entropy (Upper Leaflet)", fontdict={'fontweight' : 'bold', 'fontname' : 'Arial'})
        plt.plot(T, s_mix_up)
        plt.savefig(out + "_Upper.png", dpi = 500)
        
        plt.figure(num = 1, dpi = 500)
        plt.gca().spines['top'].set_linewidth(2)
        plt.gca().spines['right'].set_linewidth(2)
        plt.gca().spines['bottom'].set_linewidth(2)
        plt.gca().spines['left'].set_linewidth(2)
        plt.tick_params(width=2)
        plt.xlabel(r"Time (ps)", fontdict = {'fontweight' : 'bold', 'fontname' : 'Arial'})
        plt.ylabel(r"$S_{mix}^{Lower}$", fontdict={'fontweight' : 'bold', 'fontname' : 'Arial'})
        plt.title(r"Binary Mixing Entropy (Lower Leaflet)", fontdict={'fontweight' : 'bold', 'fontname' : 'Arial'})
        plt.plot(T, s_mix_down)
        plt.savefig(out + "_Lower.png", dpi = 500)
        
        
        '''
        print("Upper Leaflet S Mix \n")
        print("\n")
        print(s_mix_up)
        print("Upper Leaflet Chol Frac \n")
        print("\n")
        print(chol_frac_up)
        print("Lower Leaflet S Mix \n")
        print("\n")
        print(s_mix_down)
        print("Lower Leaflet Chol Frac \n")
        print("\n")
        print(chol_frac_down)
        '''      
    elif n_lipids == 3:
        Similar_Contacts_Up = np.zeros([len(T), 3])
        Dissimilar_Contacts_Up = np.zeros([len(T), 3])
        Total_Contacts_Up = np.zeros(len(T))
        Avg_Contacts_Up = np.zeros(len(T))
        Mixing_Entropy_Up = np.zeros(len(T))
        
        Similar_Contacts_Down = np.zeros([len(T), 3])
        Dissimilar_Contacts_Down = np.zeros([len(T), 3])
        Total_Contacts_Down = np.zeros(len(T))
        Avg_Contacts_Down = np.zeros(len(T))
        Mixing_Entropy_Down = np.zeros(len(T))
        
        results = []
        if Args.multi_process == False:
            for t in tqdm(T):
                u.trajectory[t]
                
                Frame_Info = Calc_Mixing_Entropy_New_4((u, Args, n_lipids, Selections, Lipid_Names, Total_Sel,leaflet))
                #return(Similar_Contacts, Dissimilar_Contacts, Total_Contacts, Avg_Contacts, Mixing_Entropy)
                #print(Frame_Info[0])
                Similar_Contacts_Up[int(t/step)] = Frame_Info[0][0]
                Dissimilar_Contacts_Up[int(t/step)] = Frame_Info[1][0]
                Total_Contacts_Up[int(t/step)] = Frame_Info[2][0]
                Avg_Contacts_Up[int(t/step)] = Frame_Info[3][0]
                Mixing_Entropy_Up[int(t/step)] = Frame_Info[4][0]
                    
                Similar_Contacts_Down[int(t/step)] = Frame_Info[0][1]
                Dissimilar_Contacts_Down[int(t/step)] = Frame_Info[1][1]
                Total_Contacts_Down[int(t/step)] = Frame_Info[2][1]
                Avg_Contacts_Down[int(t/step)] = Frame_Info[3][1]
                Mixing_Entropy_Down[int(t/step)] = Frame_Info[4][1]
        elif Args.multi_process == True:
            chunk_size = Args.n_nodes
            num_chunks = len(T)//chunk_size
            remainder = len(T) % chunk_size

            start = 0
            Chunks = []

            for i in range(num_chunks):
                Chunks.append(np.array(T[start: start + chunk_size]))
                start += chunk_size

            if remainder != 0:
                Chunks.append(np.array(T[start:]))
            
            print(f"Number of chunks of size {Args.n_nodes} to be processed are {num_chunks}")
            
            for i in tqdm(range(len(Chunks))):
                
                chunk = Chunks[i]
                Atom_Groups = []
                # print("\n")
                # print("\n")
                # print("Processing chunk number: ", i)
                # print("\n")
                # print("\n")
                for t in chunk:
                    u_new = u.copy()
                    u_new.trajectory[t]
                    ag = u_new.select_atoms("all")
                    Atom_Groups.append(ag)

                with concurrent.futures.ProcessPoolExecutor(max_workers=Args.n_nodes) as executor:
                    #Calc_Mixing_Entropy_New(u, Args, n_lipids, Selections, Lipid_Names, Total_Sel)
                    results += list(executor.map(Calc_Mixing_Entropy_New_4, [(Atom_Groups[j], Args, n_lipids, Selections, Lipid_Names, Total_Sel,leaflet) 
                                                                                 for j in range(len(Atom_Groups))]))
                    gc.collect()
                    #results += list(executor.map(errorbar_multiprocess,
                     #                [(Atom_Groups[j], chunk[j], Args, True) for j in range(len(Atom_Groups))]))
            
            
            for t in range(len(T)):
                result = results[t]
                Similar_Contacts_Up[t] = result[0][0]
                Dissimilar_Contacts_Up[t] = result[1][0]
                Total_Contacts_Up[t] = result[2][0]
                Avg_Contacts_Up[t] = result[3][0]
                Mixing_Entropy_Up[t] = result[4][0]
                    
                Similar_Contacts_Down[t] = result[0][1]
                Dissimilar_Contacts_Down[t] = result[1][1]
                Total_Contacts_Down[t] = result[2][1]
                Avg_Contacts_Down[t] = result[3][1]
                Mixing_Entropy_Down[t] = result[4][1]       

        print(Similar_Contacts_Up)
        print(Similar_Contacts_Down)
        
        #Lpd4 is always cholesterol
        
        Lpd1_Lpd1_Cont_Up = Similar_Contacts_Up[:, 0]
        Lpd2_Lpd2_Cont_Up = Similar_Contacts_Up[:, 1]
        Lpd3_Lpd3_Cont_Up = Similar_Contacts_Up[:, 2]
        
        #Not counting any lipid-cholesterol contacts
        Lpd1_Lpd2_Cont_Up = Dissimilar_Contacts_Up[:, 0]
        Lpd1_Lpd3_Cont_Up = Dissimilar_Contacts_Up[:, 1]
        Lpd2_Lpd3_Cont_Up = Dissimilar_Contacts_Up[:, 2]
        
        
        SL_up = Lpd1_Lpd1_Cont_Up + Lpd2_Lpd2_Cont_Up + Lpd3_Lpd3_Cont_Up + Lpd2_Lpd3_Cont_Up
        DL_up = Lpd1_Lpd2_Cont_Up + Lpd1_Lpd3_Cont_Up # + Lpd2_Lpd3_Cont_Up
        
        X_SL_up = np.true_divide(SL_up, SL_up + DL_up)
        X_DL_up = np.true_divide(DL_up, SL_up + DL_up)
        
        s_mix_up = -((X_SL_up*np.log2(X_SL_up)) + (X_DL_up*np.log2(X_DL_up)))
        
        Lpd1_Lpd1_Cont_Down = Similar_Contacts_Down[:, 0]
        Lpd2_Lpd2_Cont_Down = Similar_Contacts_Down[:, 1]
        Lpd3_Lpd3_Cont_Down = Similar_Contacts_Down[:, 2]
        
        #Not counting any lipid-cholesterol contacts
        Lpd1_Lpd2_Cont_Down = Dissimilar_Contacts_Down[:, 0]
        Lpd1_Lpd3_Cont_Down = Dissimilar_Contacts_Down[:, 1]
        Lpd2_Lpd3_Cont_Down = Dissimilar_Contacts_Down[:, 2]
        
        SL_down = Lpd1_Lpd1_Cont_Down + Lpd2_Lpd2_Cont_Down + Lpd3_Lpd3_Cont_Down + + Lpd2_Lpd3_Cont_Down
        DL_down = Lpd1_Lpd2_Cont_Down + Lpd1_Lpd3_Cont_Down #+ Lpd2_Lpd3_Cont_Down
        
        X_SL_down = np.true_divide(SL_down, SL_down + DL_down)
        X_DL_down = np.true_divide(DL_down, SL_down + DL_down)
        
        s_mix_down = -((X_SL_down*np.log2(X_SL_down)) + (X_DL_down*np.log2(X_DL_down)))
        
        Out_Df_Up = {"Time (ps)" : T1, 
                     f"{Lipid_Names[0]} - {Lipid_Names[0]} Upper" : Lpd1_Lpd1_Cont_Up, 
                     f"{Lipid_Names[1]} - {Lipid_Names[1]} Upper" : Lpd2_Lpd2_Cont_Up, 
                     f"{Lipid_Names[2]} - {Lipid_Names[2]} Upper" : Lpd3_Lpd3_Cont_Up,
                     f"{Lipid_Names[0]} - {Lipid_Names[1]} Upper" : Lpd1_Lpd2_Cont_Up, 
                     f"{Lipid_Names[0]} - {Lipid_Names[2]} Upper" : Lpd1_Lpd3_Cont_Up,
                     f"{Lipid_Names[1]} - {Lipid_Names[2]} Upper" : Lpd2_Lpd3_Cont_Up, 
                     "smix_up" : Mixing_Entropy_Up,
                    "Similar Contacts (not including Cholesterol) Upper" : SL_up, 
                    "Dissimilar Contacts (not including Cholesterol) Upper" : DL_up}
        
        Out_Df_Down = {"Time (ps)" : T1,
                     f"{Lipid_Names[0]} - {Lipid_Names[0]} Lower" : Lpd1_Lpd1_Cont_Down, 
                     f"{Lipid_Names[1]} - {Lipid_Names[1]} Lower" : Lpd2_Lpd2_Cont_Down, 
                     f"{Lipid_Names[2]} - {Lipid_Names[2]} Lower" : Lpd3_Lpd3_Cont_Down, 
                     f"{Lipid_Names[0]} - {Lipid_Names[1]} Lower" : Lpd1_Lpd2_Cont_Down, 
                     f"{Lipid_Names[0]} - {Lipid_Names[2]} Lower" : Lpd1_Lpd3_Cont_Down, 
                     f"{Lipid_Names[1]} - {Lipid_Names[2]} Lower" : Lpd2_Lpd3_Cont_Down, 
                     "smix_down" : Mixing_Entropy_Down,
                    "Similar Contacts (not including Cholesterol) Lower" : SL_down, 
                    "Dissimilar Contacts (not including Cholesterol) Lower" : DL_down}
        
        Out_Df_Up = pnd.DataFrame(Out_Df_Up)
        Out_Df_Down = pnd.DataFrame(Out_Df_Down)
        
        out =  os.path.splitext(Args.o)[0]
        
        Out_Df_Up.to_csv(out + "_Upper.csv")
        Out_Df_Down.to_csv(out + "_Lower.csv")
        
        #matplotlib.rcParams['font.family'] = 'Arial'
        matplotlib.rcParams['text.latex.preamble']= r'\boldmath'
        
        plt.figure(num = 0, dpi = 500)
        plt.gca().spines['top'].set_linewidth(2)
        plt.gca().spines['right'].set_linewidth(2)
        plt.gca().spines['bottom'].set_linewidth(2)
        plt.gca().spines['left'].set_linewidth(2)
        plt.tick_params(width=2)
        plt.xlabel(r"Time (ps)", fontdict = {'fontweight' : 'bold', 'fontname' : 'Arial'})
        plt.ylabel(r"$S_{mix}^{Upper}$", fontdict={'fontweight' : 'bold', 'fontname' : 'Arial'})
        plt.title(r"Binary Mixing Entropy (Upper Leaflet)", fontdict={'fontweight' : 'bold', 'fontname' : 'Arial'})
        plt.plot(T, s_mix_up)
        plt.savefig(out + "_Upper.png", dpi = 500)
        
        plt.figure(num = 1, dpi = 500)
        plt.gca().spines['top'].set_linewidth(2)
        plt.gca().spines['right'].set_linewidth(2)
        plt.gca().spines['bottom'].set_linewidth(2)
        plt.gca().spines['left'].set_linewidth(2)
        plt.tick_params(width=2)
        plt.xlabel(r"Time (ps)", fontdict = {'fontweight' : 'bold', 'fontname' : 'Arial'})
        plt.ylabel(r"$S_{mix}^{Lower}$", fontdict={'fontweight' : 'bold', 'fontname' : 'Arial'})
        plt.title(r"Binary Mixing Entropy (Lower Leaflet)", fontdict={'fontweight' : 'bold', 'fontname' : 'Arial'})
        plt.plot(T, s_mix_down)
        plt.savefig(out + "_Lower.png", dpi = 500)



def Calc_Lat_Diff(Args):
    u = mda.Universe(Args.s, Args.f)
    
    dt = round(u.trajectory.dt, 3)
    
    if Args.t0 == None:
        Args.t0 = u.trajectory[0].time
    if Args.tf == None:
        Args.tf = u.trajectory[-1].time
    if Args.step == None:
        Args.step = round(u.trajectory.dt, 3)
    
    
    st = int(Args.t0/dt) 
    en = int(Args.tf/dt)
    stp = int(Args.step/dt)
    
    T = list(range(st, en, stp))
    
    T1 = dt*np.array(T, dtype = float)
    print("\n")
    print("\n")
    print("\n")
    print(f"Lateral diffusion to be calculated between {Args.t0} ps/Frame {T[0]} and {Args.tf} ps/Frame {T[-1]} with a time-step of {Args.step} ps/{T[1] - T[0]} frames.")
    print("\n")
    n_lipids = int(input("How many lipids in your system? "))
    print("Selection string used for analysis is: ")
    print(Args.lipid_sel)
    
    if Args.com_removal_sel == None:
        msd = MSD(universe = u, lipid_sel = Args.lipid_sel)
    elif Args.com_removal_sel != None:
        msd = MSD(universe = u, lipid_sel = Args.lipid_sel, com_removal_sel = Args.com_removal_sel)
    
    msd.run(start = st, stop = en, step = stp, verbose = True)
    
    
    if n_lipids == 3:
        print("System does not contain PPC")
        #DPPC :- (0, 304), (610, 914), (4300, 4604), (4910, ) 
        DPPC_MSD = msd.msd[msd.membrane.residues.resnames == "DPPC"]
        DOPC_MSD = msd.msd[msd.membrane.residues.resnames == "DOPC"]
        CHOL_MSD = msd.msd[msd.membrane.residues.resnames == "CHOL"]
        
        DPPC_MSD_Avg = np.mean(DPPC_MSD, axis = 0)
        DOPC_MSD_Avg = np.mean(DOPC_MSD, axis = 0)
        CHOL_MSD_Avg = np.mean(CHOL_MSD, axis = 0)
        
        Out = {"Time (ps)" : T1, "DPPC MSD" : DPPC_MSD_Avg, "DOPC MSD" : DOPC_MSD_Avg, "CHOL MSD" : CHOL_MSD_Avg}
        Out_Df = pnd.DataFrame(Out)
        
        Out_Df.to_csv(Args.o)
        
    
    
    elif n_lipids == 4:
        print("System contains PPC")
        DPPC_MSD = msd.msd[msd.membrane.residues.resnames == "DPPC"]
        DOPC_MSD = msd.msd[msd.membrane.residues.resnames == "DOPC"]
        CHOL_MSD = msd.msd[msd.membrane.residues.resnames == "CHOL"]
        PPC_MSD = msd.msd[msd.membrane.residues.resnames == "PPC"]
        
        DPPC_MSD_Avg = np.mean(DPPC_MSD, axis = 0)
        DOPC_MSD_Avg = np.mean(DOPC_MSD, axis = 0)
        CHOL_MSD_Avg = np.mean(CHOL_MSD, axis = 0)
        PPC_MSD_Avg = np.mean(PPC_MSD, axis = 0)
        
        Out = {"Time (ps)" : T1, "DPPC MSD" : DPPC_MSD_Avg, "DOPC MSD" : DOPC_MSD_Avg, "CHOL MSD" : CHOL_MSD_Avg, "PPC MSD" : PPC_MSD_Avg}
        Out_Df = pnd.DataFrame(Out)
        
        Out_Df.to_csv(Args.o)
    
@njit
def Obtain_Distances(Pos_Array):
    l = len(Pos_Array)
    n_pairs = (l * (l - 1)) // 2  
    Dists = np.empty(n_pairs, dtype=np.float32)  
    indx = 0

    for i in range(l - 1):
        ref = Pos_Array[i]
        fwd = Pos_Array[i + 1:]

        disp_sq = np.square(fwd - ref)
        dist_sq = np.sum(disp_sq, axis=1)
        dists = np.sqrt(dist_sq)

        Dists[indx:indx+len(dists)] = dists  
        indx += len(dists)

    Avg_Dist = np.mean(Dists)
    return Dists, Avg_Dist

@njit
def Obtain_Distances_Cross(Pos_Array1, Pos_Array2):
    Dists = np.sqrt(np.sum((Pos_Array1[:, np.newaxis] - Pos_Array2) ** 2, axis=2)).flatten()
    return Dists, np.mean(Dists)


def HG_Dist_Distribution(Args):
    u = mda.Universe(Args.s, Args.f)
    
    if Args.t0 == None:
        Args.t0 = u.trajectory[0].time
    if Args.tf == None:
        Args.tf = u.trajectory[-1].time
    if Args.step == None:
        Args.step = round(u.trajectory.dt, 3)
    
    
    dt = round(u.trajectory.dt, 3)
    
    T = list(range(int(Args.t0/dt), int(Args.tf/dt), int(Args.step/dt)))
    T1 = np.array(T)*dt
    step = int(Args.step/dt)
    
    
    print("\n")
    print("\n")
    print("We will calculate the distribution of lipid headgroup-headgroup distances between similar and dissimilar lipids.")
    print("Here, similar and dissimilar lipids are defined as those lipids initially present/not present in the same phase.")
    print("If there are species common to both, do not include them in analysis.")
    print(f"Distance distribution to be calculated between {Args.t0} ps/Frame {T[0]} and {Args.tf} ps/Frame {T[-1]} with a time-step of {Args.step} ps/{T[1] - T[0]} frames.")
    print("\n")
    print("How many unique species in phase 1?")
    n_lpds_p1 = int(input())
    phase1_sel_str = []
    for i in range(n_lpds_p1):
        sel_str = input(f"Enter selection string for the headgroup of lipid type {i} in phase 1: ")
        phase1_sel_str.append(sel_str)
    print("\n")
    print("How many unique species in phase 2?")
    n_lpds_p2 = int(input())
    phase2_sel_str = []
    for i in range(n_lpds_p2):
        sel_str = input(f"Enter selection string for the headgroup of lipid type {i} in phase 2: ")
        phase2_sel_str.append(sel_str)
    
    phase1_sel = ' or '.join(['(' + sel_str + ')' for sel_str in phase1_sel_str])
    phase2_sel = ' or '.join(['(' + sel_str + ')' for sel_str in phase2_sel_str])
    
    print("\n")
    print("The following selections will be made for the two different phases.")
    print(f"Phase 1: {phase1_sel}")
    print(f"Phase 2: {phase2_sel}")
    
    Phase1 = u.select_atoms(phase1_sel)
    Phase2 = u.select_atoms(phase2_sel)
    
    if Args.lipid_sel == None:
        print("Provide a selection for all the headgroups in your bilayer to discern upper and lower leaflets.")
        Args.lipid_sel = input("Enter selection string for all lipid headgroups: ")
    
    HeadGroups = u.select_atoms(Args.lipid_sel)
    
    n_p1, n_p2, n_hg = Phase1.n_atoms, Phase2.n_atoms, HeadGroups.n_atoms
    
    
    print(f"The number of atoms selected in phases 1 and 2 respectively are {n_p1} and {n_p2}. Total number of headgroups are {n_hg}")
    
    
    P1_Avg_Dist_Sim_L = np.zeros(len(T), dtype = float)
    P2_Avg_Dist_Sim_L = np.zeros(len(T), dtype = float)
    Avg_Dist_Dis_L = np.zeros(len(T), dtype = float)
    
    P1_Avg_Dist_Sim_U = np.zeros(len(T), dtype = float)
    P2_Avg_Dist_Sim_U = np.zeros(len(T), dtype = float)
    Avg_Dist_Dis_U = np.zeros(len(T), dtype = float)
    
    Phase1_Phase1_Dists_L = []
    Phase2_Phase2_Dists_L = []
    Phase1_Phase2_Dists_L = []

    Phase1_Phase1_Dists_U = []
    Phase2_Phase2_Dists_U = []
    Phase1_Phase2_Dists_U = []
    
    
    for t in tqdm(range(len(T))):
        u.trajectory[T[t]]
        
        Phase1_L = []
        Phase1_U = []
        
        Phase2_L = []
        Phase2_U = []
        
        z_mean = np.mean(HeadGroups.positions[:, 2])
        
        for atom in Phase1:
            if atom.position[2] < z_mean:
                Phase1_L.append(atom)
            elif atom.position[2] > z_mean:
                Phase1_U.append(atom)
        
        for atom in Phase2:
            if atom.position[2] < z_mean:
                Phase2_L.append(atom)
            elif atom.position[2] > z_mean:
                Phase2_U.append(atom)
        
        Phase1_L = mda.core.groups.AtomGroup(Phase1_L)
        Phase1_U = mda.core.groups.AtomGroup(Phase1_U)
        
        Phase2_L = mda.core.groups.AtomGroup(Phase2_L)
        Phase2_U = mda.core.groups.AtomGroup(Phase2_U)
        
        
        p1p1L_dat = Obtain_Distances(Phase1_L.positions.copy())
        p2p2L_dat = Obtain_Distances(Phase2_L.positions.copy())
        
        p1p1U_dat = Obtain_Distances(Phase1_U.positions.copy())
        p2p2U_dat = Obtain_Distances(Phase2_U.positions.copy())
        
        p1p2L_dat = Obtain_Distances_Cross(Phase1_L.positions.copy(), Phase2_L.positions.copy())
        p1p2U_dat = Obtain_Distances_Cross(Phase1_U.positions.copy(), Phase2_U.positions.copy())
        
        
        P1_Avg_Dist_Sim_L[t] = p1p1L_dat[1]
        P2_Avg_Dist_Sim_L[t] = p2p2L_dat[1]
        
        P1_Avg_Dist_Sim_U[t] = p1p1U_dat[1]
        P2_Avg_Dist_Sim_U[t] = p2p2U_dat[1]
        
        Avg_Dist_Dis_L[t] = p1p2L_dat[1]
        Avg_Dist_Dis_U[t] = p1p2U_dat[1]
        
        #Phase1_Phase1_Dists_L.append(p1p1L_dat[0])
        #Phase2_Phase2_Dists_L.append(p2p2L_dat[0])
        
        #Phase1_Phase1_Dists_U.append(p1p1U_dat[0])
        #Phase2_Phase2_Dists_U.append(p2p2U_dat[0])
        
        #Phase1_Phase2_Dists_L.append(p1p2L_dat[0])
        #Phase1_Phase2_Dists_U.append(p1p2U_dat[0])
        
        del p1p1L_dat, p2p2L_dat, p1p2L_dat, p1p1U_dat, p2p2U_dat, p1p2U_dat
    
    #Dist_Dat = [Phase1_Phase1_Dists_L, Phase2_Phase2_Dists_L, 
    #            Phase1_Phase1_Dists_U, Phase2_Phase2_Dists_U,
    #            Phase1_Phase2_Dists_L, Phase1_Phase2_Dists_U]
    #Out_Names = ["Phase1-Phase1_L_Distance_Dist.mp4", "Phase2-Phase2_L_Distance_Dist.mp4", 
    #             "Phase1-Phase1_U_Distance_Dist.mp4", "Phase2-Phase2_U_Distance_Dist.mp4", 
    #             "Phase1-Phase2_L_Distance_Dist.mp4", "Phase2-Phase2_U_Distance_Dist.mp4"]
    
    #out = os.path.splitext(Args.o)[0]
    
    
    Out_Df = pnd.DataFrame({"Time (ps)" : T1 ,"Avg. Dists P1-P1 Lower" : P1_Avg_Dist_Sim_L, "Avg. Dists P2-P2 Lower" : P2_Avg_Dist_Sim_L, 
                            "Avg. Dists P1-P1 Upper" : P1_Avg_Dist_Sim_U, "Avg. Dists P2-P2 Upper" : P2_Avg_Dist_Sim_U,
                            "Avg. Dists P1-P2 Lower" : Avg_Dist_Dis_L, "Avg. Dists P1-P2 Upper" : Avg_Dist_Dis_U})
    
    out = os.path.splitext(Args.o)[0]
    
    Out_Df.to_csv(out + ".csv")
    
    '''
    for i in range(6):
        fig, ax = plt.subplots(num = i)
        def update(frame):
            ax.clear()
            
            bins = np.histogram_bin_edges(Dist_Dat[i][frame], bins='auto')
            
            counts, edges, _ = ax.hist(Dist_Dat[i][frame], bins=bins, alpha=0.7, color='b', edgecolor='k')
            
            ax.set_xlim(0, max(edges))  # Adjust to the max distance observed
            ax.set_ylim(0, max(counts) * 1.2 if len(counts) > 0 else 1)  # Scale Y-axis
        
            # Set labels and title with bold font
            ax.set_xlabel("Pairwise Distance", fontsize=14, fontweight='bold')
            ax.set_ylabel("Count", fontsize=14, fontweight='bold')
            ax.set_title(f"Time Step: {frame}", fontsize=16, fontweight='bold')
        
            # Make all tick labels bold
            ax.tick_params(axis='both', which='both', labelsize=12, width=2)
            for label in ax.get_xticklabels() + ax.get_yticklabels():
                label.set_fontweight('bold')
            
        
        anim = animation.FuncAnimation(fig, update, frames = len(T), interval = 50)
        anim.save(out + '_' + Out_Names[i], writer = "ffmpeg", fps = 10)
    '''

    
def HG_Dist_Distribution_Opt(Args):
    u = mda.Universe(Args.s, Args.f)
    
    if Args.t0 == None:
        Args.t0 = u.trajectory[0].time
    if Args.tf == None:
        Args.tf = u.trajectory[-1].time
    if Args.step == None:
        Args.step = round(u.trajectory.dt, 3)
    
    
    dt = round(u.trajectory.dt, 3)
    
    T = list(range(int(Args.t0/dt), int(Args.tf/dt), int(Args.step/dt)))
    
    step = int(Args.step/dt)
    
    
    print("\n")
    print("\n")
    print("We will calculate the distribution of lipid headgroup-headgroup distances between similar and dissimilar lipids.")
    print("Here, similar and dissimilar lipids are defined as those lipids initially present/not present in the same phase.")
    print("If there are species common to both, do not include them in analysis.")
    print(f"Distance distribution to be calculated between {Args.t0} ps/Frame {T[0]} and {Args.tf} ps/Frame {T[-1]} with a time-step of {Args.step} ps/{T[1] - T[0]} frames.")
    print("\n")
    print("How many unique species in phase 1?")
    n_lpds_p1 = int(input())
    phase1_sel_str = []
    for i in range(n_lpds_p1):
        sel_str = input(f"Enter selection string for the headgroup of lipid type {i} in phase 1: ")
        phase1_sel_str.append(sel_str)
    print("\n")
    print("How many unique species in phase 2?")
    n_lpds_p2 = int(input())
    phase2_sel_str = []
    for i in range(n_lpds_p2):
        sel_str = input(f"Enter selection string for the headgroup of lipid type {i} in phase 2: ")
        phase2_sel_str.append(sel_str)
    
    phase1_sel = ' or '.join(['(' + sel_str + ')' for sel_str in phase1_sel_str])
    phase2_sel = ' or '.join(['(' + sel_str + ')' for sel_str in phase2_sel_str])
    
    print("\n")
    print("The following selections will be made for the two different phases.")
    print(f"Phase 1: {phase1_sel}")
    print(f"Phase 2: {phase2_sel}")
    
    Phase1 = u.select_atoms(phase1_sel)
    Phase2 = u.select_atoms(phase2_sel)
    
    if Args.lipid_sel == None:
        print("Provide a selection for all the headgroups in your bilayer to discern upper and lower leaflets.")
        Args.lipid_sel = input("Enter selection string for all lipid headgroups: ")
    
    HeadGroups = u.select_atoms(Args.lipid_sel)
    
    n_p1, n_p2, n_hg = Phase1.n_atoms, Phase2.n_atoms, HeadGroups.n_atoms
    
    
    print(f"The number of atoms selected in phases 1 and 2 respectively are {n_p1} and {n_p2}. Total number of headgroups are {n_hg}")
    
    
    Avg_Dist_Sim_L = []
    Avg_Dist_Dis_L = []
    
    Avg_Dist_Sim_U = []
    Avg_Dist_Dis_U = []        
    
    fig, axes = plt.subplots()
    
    
def Largest_empty_circle_voronoi_mat(Inner_surface_list):

    # Create a list of point to calculate the convex hull and the voronoi diagram
    Inner_surface_list = mda.core.groups.AtomGroup(Inner_surface_list)

    atom_points = np.array(Inner_surface_list.positions)

    vor = Voronoi(atom_points)
    # voronoi_plot_2d(vor)
    # plt.show()

    hull = ConvexHull(atom_points)

    # convex_hull_plot_2d(hull)

    pts = hull.vertices
    hull_polygon_points = []
    # convex_hull_plot_2d(hull)
    # plt.show()
    for vertex in pts:
        hull_polygon_points.append(
            (atom_points[vertex][0], atom_points[vertex][1]))

    possible_circle_centres = []

    voronoi_vertices = vor.vertices

    voronoi_vertices_points = []
    for vertex in voronoi_vertices:
        voronoi_vertices_points.append(Point(vertex[0], vertex[1]))

    convex_hull_polygon = Polygon(hull_polygon_points)

    global_max_rad = -np.inf

    for possible_centre in voronoi_vertices_points:

        if (convex_hull_polygon.contains(possible_centre)):
            cen_x = possible_centre.coords[0][0]
            cen_y = possible_centre.coords[0][1]
            min_dist = np.inf
            for atom in Inner_surface_list:
                dist = math.sqrt(
                    ((atom.position[0]-cen_x)**2) + ((atom.position[1]-cen_y)**2))
                if (dist < min_dist):
                    min_dist = dist

            if (min_dist > global_max_rad):
                global_max_rad = min_dist

    return global_max_rad


def Get_Interface(ARGS):
    Atm_Grp_Upper, Atm_Grp_Lower, Args, box_dimensions = ARGS[0], ARGS[1], ARGS[2], ARGS[3]
    '''
    Takes lower and upper leaflet AtomGroups as input for a single frame, then finds the interface for the two rafts.
    Gives the X and Y positions of the four interfaces as output
    '''
    
    R1_XYZ = []
    R2_XYZ = []
    
    groups = [Atm_Grp_Upper, Atm_Grp_Lower]
    
    for Atm_Grp in groups:
        if Args.lpl == False:
            DPPC = Atm_Grp.select_atoms("resname DPPC")
        else:
            DPPC = Atm_Grp.select_atoms("resname DPPC PPC")
        
        DOPC = Atm_Grp.select_atoms("resname DOPC")
        CHOL = Atm_Grp.select_atoms("resname CHOL")
        
        Interface = []
        Interface_DPPC = []
        Interface_DOPC = []
        Interface_CHOL = []
        
        #print("Finding interfacial residues.")
        for residue in DPPC.residues:
            
            resid = residue.resid
            
            dopc_neighbors = Atm_Grp.select_atoms(f"resname DOPC and around 20.0 resid {resid}")
            if Args.lpl == False:
                dppc_neighbors = Atm_Grp.select_atoms(f"resname DPPC and around 20.0 resid {resid}")
            elif Args.lpl == True:
                dppc_neighbors = Atm_Grp.select_atoms(f"resname DPPC PPC and around 20.0 resid {resid}")
                
            n_dopc = len(dopc_neighbors.residues)
            n_dppc = len(dppc_neighbors.residues)
            
            tot = n_dopc + n_dppc
            
            if tot != 0: 
                f_dopc = n_dopc/tot
                f_dppc = n_dppc/tot
                
                if 0.25 < f_dopc < 0.5:
                    for atom in residue.atoms:
                        Interface_DPPC.append(atom)
                        Interface.append(atom)        
    
        Interface_DPPC = mda.core.groups.AtomGroup(Interface_DPPC)
        #
        #print(type(Interface_DPPC))
        #print("Number of DPPC residues identified at the interface are: ", len(Interface_DPPC.residues))
        
        DOPC_Reduced = Atm_Grp.select_atoms("resname DOPC and around 20.0 group DPPC_Interface", DPPC_Interface = Interface_DPPC)    
        #CHOL_Reduced = Atm_Grp.select_atoms("resname CHOL and around 30.0 group DPPC_Interface", DPPC_Interface = Interface_DPPC)
        
        #print("Number of DOPC after DPPC Interface based cutoff are: ", len(DOPC_Reduced.residues))
        
        for residue in DOPC_Reduced.residues:
            
            resid = residue.resid
            
            dopc_neighbors = Atm_Grp.select_atoms(f"resname DOPC and around 20.0 resid {resid}")
            if Args.lpl == False:
                dppc_neighbors = Atm_Grp.select_atoms(f"resname DPPC and around 20.0 resid {resid}")
            elif Args.lpl == True:
                dppc_neighbors = Atm_Grp.select_atoms(f"resname DPPC PPC and around 20.0 resid {resid}")
                
            n_dopc = len(dopc_neighbors.residues)
            n_dppc = len(dppc_neighbors.residues)
            tot = n_dppc + n_dopc
            
            if tot != 0:
                f_dppc = n_dppc/tot
                f_dopc = n_dopc/tot
                
                if 0.25 < f_dppc < 0.5:
                    for atom in residue.atoms:
                        Interface.append(atom)
                        Interface_DOPC.append(atom)
        
        Interface_DOPC = mda.core.groups.AtomGroup(Interface_DOPC)
       
        #print("Number of DOPC residues identified at the interface are: ", len(Interface_DOPC.residues))
       
        
        
        Interface = mda.core.groups.AtomGroup(Interface)
        
        
        #print("Number of residues identified at the interface are: ", len(Interface.residues))
        
        x_cut = box_dimensions[0]//2
        
        if Args.lpl == False:
            Interface_HG = Interface.select_atoms('resname DPPC and name PO4')
        elif Args.lpl == True:
            Interface_HG = Interface.select_atoms('resname DPPC PPC and name PO4')
        
        R1 = []
        R2 = []
        
        for atom in Interface_HG:        
            if atom.position[0] < x_cut:
                R1.append(atom)
            else:
                R2.append(atom)
        
        R1 = mda.core.groups.AtomGroup(R1)
        R2 = mda.core.groups.AtomGroup(R2)
        
        R1_XYZ.append(R1.positions.copy())
        R2_XYZ.append(R2.positions.copy())
    
    return (R1_XYZ, R2_XYZ)
    
def Get_Raft_Interface_XY(Args):

    u = mda.Universe(Args.s, Args.f) 
    
    
    
    dt = round(u.trajectory.dt, 3)
    
    if Args.t0 == None:
        st = 0
        Args.t0 = 0
    elif Args.t0 != None:
        st = int(Args.t0/dt)
    
    if Args.tf == None:
        en = len(u.trajectory)
        Args.tf = en
    elif Args.tf != None:
        en = int(Args.tf/dt)
    
    if Args.step == None:
        stp = 1
        Args.step = stp
    elif Args.step != None:
        stp = int(Args.step/dt)
    T = list(range(st, en, stp))
    
    step = int(Args.step/dt)
    
    leaflets = pickle.load(open(Args.leaflet_file,"rb"))
    lflt = leaflets.leaflets[:,0]
    #Upper_resid = []
    #Lower_resid = []
    
    #for i in range(len(lflt)):
    #    res = u.residues[i]
    #    if lflt[i] == 1:
    #        Upper_resid.append(res.resid)
    #    elif lflt[i] == -1:
    #        Lower_resid.append(res.resid)
    
    Upper_resid = u.select_atoms("name PO4").residues.resids[lflt == 1]
    Lower_resid = u.select_atoms("name PO4").residues.resids[lflt == -1]

    sel_up = "resid " + " ".join(map(str, Upper_resid))
    sel_low = "resid " + " ".join(map(str, Lower_resid))
    
    R1_U = []
    R2_U = []
    R1_L = []
    R2_L = []
    
    if Args.multi_process == False:    
        for t in tqdm(range(len(T))):
            u.trajectory[t]
            
            Upper = u.select_atoms(sel_up)
            Lower = u.select_atoms(sel_low)
    
            Dat = Get_Interface((Upper, Lower, Args, u.dimensions))
            
            R1_Dat = Dat[0]
            R2_Dat = Dat[1]
            
            R1_U.append(R1_Dat[0])
            R2_U.append(R2_Dat[0])
            R1_L.append(R1_Dat[1])
            R2_L.append(R2_Dat[1])

    elif Args.multi_process == True:
        results = []
        # Process the universe into chunks of size frame_storage
        chunk_size = Args.n_nodes
        num_chunks = len(T)//chunk_size
        remainder = len(T) % chunk_size

        start = 0
        Chunks = []

        for i in range(num_chunks):
            Chunks.append(np.array(T[start: start + chunk_size]))
            start += chunk_size

        if remainder != 0:
            Chunks.append(np.array(T[start:]))
        
        print(f"Number of chunks of size {Args.n_nodes} to be processed are: {num_chunks}")

        for i in tqdm(range(len(Chunks))):
            chunk = Chunks[i]
            Upper_groups = []
            Lower_groups = []
            Dimensions = []
            # print("\n")
            # print("\n")
            # print("Processing chunk number: ", i)
            # print("\n")
            # print("\n")
            for t in chunk:
                u_new = u.copy()
                u_new.trajectory[t]
                
                up = u_new.select_atoms(sel_up)
                low = u_new.select_atoms(sel_low)
                
                Dimensions.append(u_new.dimensions)
                Upper_groups.append(up)
                Lower_groups.append(low)
            with concurrent.futures.ProcessPoolExecutor(max_workers=Args.n_nodes) as executor:
                results += list(executor.map(Get_Interface,
                                 [(Upper_groups[j], Lower_groups[j], Args, Dimensions[j]) for j in range(len(Upper_groups))]))
                gc.collect()
                
        
        for res in results:
            R1_Dat = res[0]
            R2_Dat = res[1]
            
            R1_U.append(R1_Dat[0])
            R2_U.append(R2_Dat[0])
            R1_L.append(R1_Dat[1])
            R2_L.append(R2_Dat[1])
        
        
    
    out = os.path.splitext(Args.save)[0]
    
    pickle.dump(R1_U, open(out + "_Raft1_Upper_Leaflet.pkl","wb"), protocol = 4)
    pickle.dump(R2_U, open(out + "_Raft2_Upper_Leaflet.pkl","wb"), protocol = 4)
    pickle.dump(R1_L, open(out + "_Raft1_Lower_Leaflet.pkl","wb"), protocol = 4)
    pickle.dump(R2_L, open(out + "_Raft2_Lower_Leaflet.pkl","wb"), protocol = 4)
    
    
    



    
        

def Execute(Args):
    if Args.APL == True:
        Calc_Area_Per_Lipid(Args)

    elif Args.curvature == True:
        Calc_Memb_Curvature(Args)
    
    elif Args.SCC == True:
        Calc_SCC_OP(Args)
    
    elif Args.mixing_entropy == True:
        Calc_Mix_Entropy(Args)
    
    elif Args.lateral_diff == True:
        Calc_Lat_Diff(Args)
    
    elif Args.distance_distribution == True:
        HG_Dist_Distribution(Args)
        
    if Args.line_tension == True:
        Get_Raft_Interface_XY(Args)
        
Execute(args)
















    










