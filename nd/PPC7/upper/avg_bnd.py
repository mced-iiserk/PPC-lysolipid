# This program takes as input the interpolated boundaries from the svm program and gives the average boundary and its plot
# Again specify the start and end frame along with the directories

import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm as tq
plt.rcParams.update({'font.size': 15})
plt.rcParams['axes.linewidth'] = 2
plt.tick_params(width=2,length=8)
plt.tick_params(which='minor',width=3,length=4)

start_frame = 15001
end_frame = 20001
ignore_frame_fol1 = [15194] #for scd. 
avg_lip_x = [0]
avg_lip_y = [0]
num_frames = (end_frame - start_frame)
for iter1 in tq(range(start_frame, end_frame)):
    if iter1 in ignore_frame_fol1:
        num_frames -= 1
        continue
    frame_no = str(iter1)
    file_identity = "boundary/bnd_"+ frame_no + ".txt"
    xy_identity = np.loadtxt(file_identity)
    x_identity = xy_identity[:, 0]
    y_identity = xy_identity[:, 1]
    minpos = 0
    #performing the average
    for i in range(0, len(y_identity)):
        if y_identity[i] > 10:
            minpos = i
            break
    for i in range(0, len(y_identity)):
        if 0 < y_identity[i] < y_identity[minpos] and x_identity[i] >10: 
            minpos = i

    #dist = np.linalg.norm(xy_identity[-1] - xy_identity[0])
    #if dist<=1e-3:
    x_identity = np.roll(x_identity, -minpos)
    y_identity = np.roll(y_identity, -minpos)
    #else:
    #    x_identity = x_identity
    #    y_identity = y_identity
        
    avg_lip_x += x_identity
    avg_lip_y += y_identity
    plt.scatter(x_identity, y_identity)
    #plt.savefig("plots/frame_wise_avg_plt-" + str(iter1)+ ".png")
    #plt.close()


avg_lip_x /= num_frames
avg_lip_y /= num_frames

#plotting and saving the average boundary

output_directory = "boundary/avg_" + str(start_frame) + "-" + str(end_frame-1) + ".txt"
np.savetxt(output_directory, np.column_stack((avg_lip_x, avg_lip_y)))
figure = "boundary/avg_plt-" + str(start_frame) + "-" + str(end_frame-1) + ".png"
plt.axis('equal')
plt.xlabel('x-coordinates')
plt.ylabel('y-coordinates')
plt.xticks([])
plt.yticks([])
plt.scatter(avg_lip_x, avg_lip_y, color="black")
plt.savefig(figure)
plt.show()
