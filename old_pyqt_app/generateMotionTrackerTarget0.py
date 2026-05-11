#!/usr/bin/env python

'''
generateMotionTrackerTarget vs 1.0
    @Authors: G. Marsiglia

    @Description:
    Generate a video of M frames, where a white target of chosen geometrical shape moves around a black
    background according to a chosen motion path. The target will move sinusoidally. The video can be:
    - corrupted by white/couloured noise and/or
    - downsampled by a factor of 2N (N=0,1,2,...), to allow testing of the subpixel motion tracking
      performances of the tracker algorithm.

    @Copyright (C) 2015-2016 G. Marsiglia for Airbus Defence and Space GmbH

'''

import numpy as np
import cv2
import time

# import matplotlib.pyplot as plt
# from scipy import signal
# import time
# import optparse


##########
# IMPROC #
##########

# returns a 2D gaussian kernel to be used for convolution and filtering tasks
def gaussianKernel(size_kernel, sigma_gaussian):
    # minimum full kernel's tap length is 3
    if (size_kernel < 3):
        return -1

    if (size_kernel % 2 == 0):
        kernel_half_size = size_kernel / 2
        kernel_full_size = 2 * kernel_half_size + 1
    else:
        kernel_half_size = (size_kernel - 1) / 2
        kernel_full_size = 2 * kernel_half_size + 1

    kern = cv2.getGaussianKernel(kernel_full_size, sigma_gaussian, cv2.CV_32F)
    kern2D = (kern * np.transpose(kern))
    kern2D = kern2D / np.sqrt(np.sum(np.sum(kern2D ** kern2D)))

    return kern2D


########
# INIT #
########

# background and final frame
bkg_width = int(320*0.5)
bkg_height = int(240*0.5)

# target
tgt_half_width = int(40*0.5)
tgt_half_height = int(40*0.5)
tgt_max_intensity = 255
# tgt_gauss_sigma = 15*1
tgt_gauss_sigma = int(10*0.5)

# target big motion
simulate_hor_movement = False
max_hor_displacement = 7  # peak sinusoidal hor displacement, pixels
freq_hor = 0.0  # Hz
simulate_ver_movement = True
max_ver_displacement = 1.00  # 0.005peak sinusoidal ver displacement, pixels
freq_ver = 100.0  # Hz

# target local  vibration
simulate_local_vibration = True
vibration_peak = 8  # peak sinusoidal hor intensity modulation, gray levels
lambda_hor = tgt_half_width    # hor wave length pixel
lambda_ver = tgt_half_height + np.inf  # ver wave length pixel
vel_hor = 10             # pixel / sec
vel_ver = 10            # pixel / sec
vib_freq_hor = 15.0     # Hz
vib_freq_ver = 15.0     # Hz

# video
no_of_frames = 400  # number of video frames
fps = 2000  # simulated frame-per-seconds
sub_pixel_factor = 50
simulate_wgn = False
wgn_sigma = 0
# video_out = [[]]  # final result

########
# MAIN #
########

#
# PARSE INPUT ARGUMENTS, IF PROVIDED: TODO
#

#
# CREATE VIDEO
#

# Video output handler
fourcc = cv2.VideoWriter_fourcc(*'MJPG')
cap_out = cv2.VideoWriter('/Users/luiscamara/Documents/Vision_Artificial/TFM_Airbus/videos/Motion/Test_Target_Video_200frm_100_500_750Hz_disp1.avi', fourcc, 30, (bkg_width, bkg_height))

if not cap_out:
    print("Output video could not be generated! Leaving now ")
    exit(0)

print("PRE-PROCESSING STARTED:")

# rescale background to full pixel resolution
bkg_height *= sub_pixel_factor
bkg_width *= sub_pixel_factor
background = np.zeros((bkg_height, bkg_width), np.int)  # black
video_frame = np.zeros((bkg_height, bkg_width, 3), np.float32)  # black
loc_vibration = video_frame
video_out = np.zeros((np.int(bkg_height/sub_pixel_factor), np.int(bkg_width/sub_pixel_factor), 3), np.float32)  # black

# rescale target dimensions to full pixel resolution
tgt_half_height *= sub_pixel_factor
tgt_half_width *= sub_pixel_factor
max_hor_displacement *= sub_pixel_factor
max_ver_displacement *= sub_pixel_factor

tgt_height = 2 * tgt_half_height + 1
tgt_width = 2 * tgt_half_width + 1
mask = gaussianKernel(tgt_height, tgt_gauss_sigma*sub_pixel_factor).reshape((tgt_height, tgt_width))
mask /= np.max(np.max(mask))
target = (tgt_max_intensity * mask)  # cv2.filter2D(target, cv2.CV_32F, mask, anchor=(-1, -1))

# time bin (sec)
dt = 1.0 / fps
t0 = 0.0

# protection against out-of-bound coordinates: TODO
orig_tgt_position = [np.int(bkg_height / 2) - tgt_half_height, np.int(bkg_width / 2) - tgt_half_width]
tgt_hor_position_new = orig_tgt_position[1]
tgt_ver_position_new = orig_tgt_position[0]

print("VIDEO PROCESSING STARTED:")

for frame in range(0, no_of_frames - 1):

    # start0 = time.time()

    t_now = t0 + frame * dt


    # start1 = time.time()

    if simulate_hor_movement:
        tgt_hor_position_new = np.int(
            orig_tgt_position[1] + max_hor_displacement * np.sin(2 * np.pi * freq_hor * t_now))

    if simulate_ver_movement:
        tgt_ver_position_new = np.int(
            orig_tgt_position[0] + max_ver_displacement * np.sin(2 * np.pi * freq_ver * t_now)\
                                 + max_ver_displacement/2. * np.sin(2 * np.pi * 5 * freq_ver * t_now)
                                 + max_ver_displacement/2 * np.sin(2 * np.pi * 7.5 * freq_ver * t_now)
                                )

    # video_frame[:, :, 0] = background.copy()  # reset pixels
    # video_frame[:, :, 1] = background.copy()  # reset pixels
    # video_frame[:, :, 2] = background.copy()  # reset pixels

    # video_frame = np.zeros((bkg_height, bkg_width, 3), np.float32)



    video_frame[tgt_ver_position_new:tgt_ver_position_new + tgt_height,
    tgt_hor_position_new:tgt_hor_position_new + tgt_width, 0] = target[:, :]

    # if simulate_local_vibration:
    #     for row in range(tgt_ver_position_new, tgt_ver_position_new + tgt_height):
    #         for col in range(tgt_hor_position_new, tgt_hor_position_new + tgt_width):
    #             if video_frame[row, col, 0] > 1:
    #                 cur_disp_hor = 0.0
    #                 if lambda_hor != np.inf:
    #                     delta_hor = (vel_hor * t_now * np.sin(2 * np.pi * vib_freq_hor * t_now)) % lambda_hor
    #                     cur_disp_hor = (col - delta_hor) % bkg_width
    #                 cur_disp_ver = 0.0
    #                 if lambda_ver != np.inf:
    #                     delta_ver = (vel_ver * t_now * np.sin(2 * np.pi * vib_freq_ver * t_now)) % lambda_ver
    #                     cur_disp_ver = (row - delta_ver) % bkg_height
    #                 modulation = vibration_peak * np.sin(2 * np.pi * (cur_disp_hor + cur_disp_ver))
    #                 video_frame[row, col, 0] += modulation
    #                 if video_frame[row, col, 0] < 0.0:
    #                     video_frame[row, col, 0] = np.int(0.0)

    video_frame[:, :, 1] = video_frame[:, :, 0]
    video_frame[:, :, 2] = video_frame[:, :, 0]

    if sub_pixel_factor > 1:
        video_out[:, :, 0] = cv2.resize(video_frame[:, :, 0], (np.int(bkg_width/sub_pixel_factor), np.int(bkg_height/sub_pixel_factor)), cv2.INTER_CUBIC)
        video_out[:, :, 1] = video_out[:, :, 0].copy()
        video_out[:, :, 2] = video_out[:, :, 0].copy()
    else:
        video_out = video_frame

    # end1 = time.time()

    # show to video
    #y_max, x_max = video_out.argmax()
    cv2.imshow("Test Video - Target Motion", video_out.astype(np.uint8))
    print("frame = " + str(frame) + ", ver_pos = " + str(tgt_ver_position_new/sub_pixel_factor) + ", target energy = " + str(
        np.sqrt(np.sum(np.sum(video_out++2)))))

    # quit on demand
    key = cv2.waitKey(50)
    if key == ord('q'):
        print("VIDEO PROCESSING ABORTED!")
        break

    # save to video file
    cap_out.write(video_out.astype(np.uint8))

    # end0 = time.time()

    # mtime0 = end0 - start0
    # mtime1 = end1 - start1
    # print   "total time: ", mtime0
    # print   "time: ", mtime1/mtime0*100, '%'

print("PROCESSING COMPLETED.")

#
# FREE RESOURCES
#
cap_out.release()
cv2.destroyAllWindows()
