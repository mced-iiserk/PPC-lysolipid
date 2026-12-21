# This program determines the boundary of the transmembrane protein system one folder at a time.
# Based on the cutoff, there might be a few frames which do not give a proper almost-circular boundary. Make sure to ignore these frames in the LT
# calculations. Using cutoff = 35, the whole of folder 4 gives bad boundaries, hence it is ignored in my LT calculations
# Follow the same instructions as the previous SVM program

import numpy as np
import matplotlib.pyplot as plt
from sklearn import svm
from scipy.interpolate import splprep, splev
from tqdm import tqdm as tq
#folder_no = 450
start_frame = 1001
end_frame = 6001
gma = 0.1
#reg_prm = 1000

for frame_no in tq(range(start_frame, end_frame)):
    filename = "data_file/frame-"+str(frame_no)
    xy_idn = np.loadtxt(filename)
    x_idn = xy_idn[:, 0]
    y_idn = xy_idn[:, 1]
    identity = xy_idn[:,2]
    x_max = np.max(x_idn)
    y_max = np.max(y_idn)
    x_min = np.min(x_idn)
    y_min = np.min(y_idn)

    identity = xy_idn[:, 2]

    xx, yy = np.meshgrid(np.linspace(-0.5, x_max, 100), np.linspace(-0.5, y_max, 100))
    clf = svm.SVC(gamma=gma)#using linear kernel

    X_idn = np.column_stack((x_idn, y_idn))
    Y_idn = identity

    clf.fit(X_idn, Y_idn)
    
    if hasattr(clf, "decision_function"):
        Z = clf.decision_function(np.c_[xx.ravel(), yy.ravel()])
    else:
        Z = clf.predict_proba(np.c_[xx.ravel(), yy.ravel()])[:, 1]

    Z = Z.reshape(xx.shape)
    contours = plt.contour(xx, yy, Z, levels=[0], linewidths=2, linestyles='solid', colors='k')
    plt.clf()

    paths = contours.get_paths()
    bnd_len = np.empty(len(paths))
    for i in range(len(paths)):
        bnd_len[i] = len(paths[i])
    bnd_len_srtd = bnd_len.argsort()[::-1][:2]
    path_number = bnd_len_srtd[0]
    boundary_contour = contours.get_paths()[path_number]
    boundary_xy = boundary_contour.vertices
    boundary_x = boundary_xy[:, 0]
    boundary_y = boundary_xy[:, 1]

    x_cut = np.mean(boundary_x)/8

    y_mean_cut = np.mean(boundary_y[boundary_x<x_cut])

    boundary_y1 = boundary_y[boundary_y > y_mean_cut]
    boundary_y2 = boundary_y[boundary_y < y_mean_cut]

    boundary_x1 = boundary_x[boundary_y > y_mean_cut]
    boundary_x2 = boundary_x[boundary_y < y_mean_cut]
    
    #for iterator in range(len(x_idn)):
    #    if Y_idn[iterator] == 0:
    #        plt.scatter(x_idn[iterator], y_idn[iterator], color='red', s=30)
    #    if Y_idn[iterator] == 1:
    #        plt.scatter(x_idn[iterator], y_idn[iterator], color='blue', s=30)


    bnd_plt = "boundary/plots/bnd_" + str(frame_no) + ".png"
    plt.scatter(x_idn[Y_idn==0], y_idn[Y_idn==0],color="red")
    plt.scatter(x_idn[Y_idn==1], y_idn[Y_idn==1],color="blue")
    plt.scatter(boundary_x1, boundary_y1, color="k")
    plt.scatter(boundary_x2, boundary_y2, color="k")
    plt.axis("scaled")
    plt.xticks([])
    plt.yticks([])
    plt.savefig(bnd_plt)
    # plt.show()
    plt.clf()
    
    centerx1 = np.mean(boundary_x1)
    centery1 = np.mean(boundary_y1)
    boundary_x1 = boundary_x1 - centerx1
    boundary_y1 = boundary_y1 - centery1
    [tck, u] = splprep([boundary_x1, boundary_y1], s=0)
    new_points1 = splev(np.linspace(0, 1, 2000), tck)
    intrpltd_bdn1 = "boundary/bnd_1_" + str(frame_no) + ".txt"
    
    centerx2 = np.mean(boundary_x2)
    centery2 = np.mean(boundary_y2)
    boundary_x2 = boundary_x2 - centerx2
    boundary_y2 = boundary_y2 - centery2
    [tck, u] = splprep([boundary_x2, boundary_y2], s=0)
    new_points2 = splev(np.linspace(0, 1, 2000), tck)
    intrpltd_bdn2 = "boundary/bnd_2_" + str(frame_no) + ".txt"

    np.savetxt(intrpltd_bdn1, np.column_stack((new_points1[0], new_points1[1])))
    np.savetxt(intrpltd_bdn2, np.column_stack((new_points2[0], new_points2[1])))
