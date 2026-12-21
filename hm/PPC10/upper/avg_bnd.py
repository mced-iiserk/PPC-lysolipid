# This program takes as input the interpolated boundaries from the svm program and gives the average boundary and its plot
# Again specify the start and end frame along with the directories

import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm as tq
plt.rcParams.update({'font.size': 15})
plt.rcParams['axes.linewidth'] = 2
plt.tick_params(width=2,length=8)
plt.tick_params(which='minor',width=3,length=4)

start_frame = 10001
end_frame = 15001
ignore_frame_fol1 = [10202] #for scd. 
avg_lip_x = [0]
avg_lip_y = [0]
num_frames = end_frame - start_frame
for frame_no in tq(range(start_frame, end_frame)):
    if frame_no in ignore_frame_fol1:
        num_frames -= 1
        continue 
    filename = "boundary/bnd_2_"+str(frame_no)+".txt"
    xy_identity = np.loadtxt(filename)
    x_identity = xy_identity[:, 0] 
    y_identity = xy_identity[:, 1] 
    avg_lip_x += x_identity
    avg_lip_y += y_identity
    plt.plot(x_identity, y_identity, '.-')


avg_lip_x /= num_frames
avg_lip_y /= num_frames

#plotting and saving the average boundary

output_directory = "boundary/avg_2_" + str(start_frame) + "-" + str(end_frame-1) + ".txt"
np.savetxt(output_directory, np.column_stack((avg_lip_x, avg_lip_y)))
figure = "boundary/avg_2_plt-" + str(start_frame) + "-" + str(end_frame-1) + ".png"
plt.axis('equal')
plt.xlabel('x-coordinates')
plt.ylabel('y-coordinates')
plt.xticks([])
plt.yticks([])
plt.plot(avg_lip_x, avg_lip_y, 'ko-')
plt.savefig(figure)
plt.show()
