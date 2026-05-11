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
import matplotlib.pyplot as plt

# import matplotlib.pyplot as plt
# from scipy import signal
# import time
# import optparse


##########
# IMPROC #
##########


def noisy(noise_typ,image):
    '''
    Parameters
    ----------
    image : ndarray
        Input image data. Will be converted to float.
    mode : str
        One of the following strings, selecting the type of noise to add:

        'gauss'     Gaussian-distributed additive noise.
        'poisson'   Poisson-distributed noise generated from the data.
        's&p'       Replaces random pixels with 0 or 1.
        'speckle'   Multiplicative noise using out = image + n*image,where
                    n,is uniform noise with specified mean & variance.
    '''
    if noise_typ == "gauss":
        row,col,ch= image.shape
        mean = 0
        var = 1
        sigma = var**0.5
        gauss = np.random.normal(mean,sigma,(row,col,ch))
        gauss = gauss.reshape(row,col,ch)
        noisy = image + gauss
        return noisy
    elif noise_typ == "s&p":
        row,col,ch = image.shape
        s_vs_p = 0.5
        amount = 0.004
        out = image
        # Salt mode
        num_salt = np.ceil(amount * image.size * s_vs_p)
        coords = [np.random.randint(0, i - 1, int(num_salt))
                  for i in image.shape]
        out[coords] = 1

        # Pepper mode
        num_pepper = np.ceil(amount* image.size * (1. - s_vs_p))
        coords = [np.random.randint(0, i - 1, int(num_pepper))
                  for i in image.shape]
        out[coords] = 0
        return out
    elif noise_typ == "poisson":
        vals = len(np.unique(image))
        vals = 2 ** np.ceil(np.log2(vals))
        noisy = np.random.poisson(image * vals) / float(vals)
        return noisy
    elif noise_typ =="speckle":
        row,col,ch = image.shape
        gauss = np.random.randn(row,col,ch)
        gauss = gauss.reshape(row,col,ch)
        noisy = image + image * gauss
        return noisy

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
max_hor_displacement = 0.0  # peak sinusoidal hor displacement, pixels
freq_hor = 90.0  # Hz
simulate_ver_movement = True
max_ver_displacement =  0.01 #peak sinusoidal ver displacement, pixels
freq_ver1 = 90.0  # Hz
freq_ver2 = 430.0  # Hz
freq_ver3= 780.0  # Hz

# # target local  vibration
# simulate_local_vibration = True
# vibration_peak = 8  # peak sinusoidal hor intensity modulation, gray levels
# lambda_hor = tgt_half_width    # hor wave length pixel
# lambda_ver = tgt_half_height + np.inf  # ver wave length pixel
# vel_hor = 10             # pixel / sec
# vel_ver = 10            # pixel / sec
# vib_freq_hor = 15.0     # Hz
# vib_freq_ver = 15.0     # Hz

# video
no_of_frames = 2000  # number of video frames
fps = 2000  # simulated frame-per-seconds
sub_pixel_factor = 300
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
cap_out = cv2.VideoWriter('/Users/luiscamara/Documents/Vision_Artificial/TFM_Airbus/videos/Motion/Test_Target_Video_2000frm_0_001_n1_nm', fourcc, 30, (bkg_width, bkg_height))


if not cap_out:
    print("Output video could not be generated! Leaving now ")
    exit(0)

print("PRE-PROCESSING STARTED:")

# rescale background to full pixel resolution
# bkg_height *= sub_pixel_factor
# bkg_width *= sub_pixel_factor
background = np.zeros((bkg_height, bkg_width), np.int)  # black
video_frame = np.zeros((bkg_height, bkg_width, 3), np.float32)  # black
loc_vibration = video_frame
video_out = np.zeros((np.int(bkg_height), np.int(bkg_width), 3), np.float32)  # black

# rescale target dimensions to full pixel resolution
tgt_half_height *= sub_pixel_factor
tgt_half_width *= sub_pixel_factor
max_hor_displacement *= sub_pixel_factor
max_ver_displacement *= sub_pixel_factor

tgt_height = 2 * tgt_half_height + 1
tgt_width = 2 * tgt_half_width + 1
mask = gaussianKernel(tgt_height, tgt_gauss_sigma*sub_pixel_factor).reshape((tgt_height, tgt_width))
mask /= np.max(np.max(mask))
target = (tgt_max_intensity * mask  )  # cv2.filter2D(target, cv2.CV_32F, mask, anchor=(-1, -1))

# produce square shape inside
# mask = np.ones((tgt_height/4,tgt_width/4))*255.

# for i in range(0, tgt_height/2, tgt_height/8):
#     cv2.line(mask, (i, 0), (i,tgt_width/2 ), (0, 0, 0), 200)
#     for j in range(0, tgt_width/2, tgt_height/8):
#         cv2.line(mask, (0, j), (tgt_height/2, j), (0, 0, 0), 200)

# target = np.zeros((tgt_height,tgt_width))*255.
# target[3*tgt_height/8:5*tgt_height/8, 2*tgt_width/8:6*tgt_width/8] = mask[:, :]

# cross
# target[2*tgt_height/8:6*tgt_height/8, 3*tgt_width/8:5*tgt_width/8] = 255
# target[3*tgt_height/8:5*tgt_height/8, 2*tgt_width/8:6*tgt_width/8] = 255




# time bin (sec)
dt = 1.0 / fps
t0 = 0.0

# protection against out-of-bound coordinates: TODO
orig_tgt_position = [np.int(bkg_height / 2) - tgt_half_height/sub_pixel_factor, np.int(bkg_width / 2) - tgt_half_width/sub_pixel_factor]
tgt_hor_position_new = orig_tgt_position[1]
tgt_ver_position_new = orig_tgt_position[0]

print("VIDEO PROCESSING STARTED:")
kernel = np.ones((3, 3), np.float32) / 9

for frame in range(0, no_of_frames - 1):

    # start0 = time.time()

    t_now = t0 + frame * dt


    # start1 = time.time()

    if simulate_hor_movement:
        tgt_hor_disp = np.int(max_hor_displacement * np.sin(2 * np.pi * freq_hor * t_now)
                              # + 0.04 * max_hor_displacement * np.sin(2 * np.pi * 5 * freq_hor * t_now)
                              # + 0.01 * max_hor_displacement * np.sin(2 * np.pi * 10 * freq_hor * t_now)
                              + 0.5 * max_hor_displacement * np.sin(2 * np.pi * 5 * freq_hor * t_now)
                              + 0.25 * max_hor_displacement * np.sin(2 * np.pi * 7.5 * freq_hor * t_now)
                              )
    else:
        tgt_hor_disp = 0

    if simulate_ver_movement:
        tgt_ver_disp = np.int(             max_ver_displacement * np.sin(2 * np.pi * freq_ver1 * t_now)\
                                 # + 0.04 *  max_ver_displacement * np.sin(2 * np.pi * 5 * freq_ver * t_now)
                                 # + 0.018 * max_ver_displacement * np.sin(2 * np.pi * 7.5 * freq_ver * t_now)
                                + 0.5 * max_ver_displacement * np.sin(2 * np.pi * freq_ver2 * t_now)
                                + 0.25 * max_ver_displacement * np.sin(2 * np.pi * freq_ver3 * t_now)
                                )
    else:
        tgt_ver_disp = 0

    # create mask of increased size to accomodate dispacement
    target_new = np.zeros((tgt_height + abs(tgt_ver_disp), tgt_width + abs(tgt_hor_disp)), np.float32)

    if tgt_ver_disp <= 0:
        if tgt_hor_disp <=0:
            target_new[0:tgt_height, 0:tgt_width] = target[:,:]
            target_new = target_new[abs(tgt_ver_disp):abs(tgt_ver_disp) + tgt_height,
                                    abs(tgt_hor_disp):abs(tgt_hor_disp) + tgt_width]
        else:
            target_new[0:tgt_height, tgt_hor_disp:tgt_hor_disp + tgt_width] = target[:,:]
            target_new = target_new[abs(tgt_ver_disp):abs(tgt_ver_disp) + tgt_height,
                                    0:tgt_width]
    else:
        if tgt_hor_disp <=0:
            target_new[tgt_ver_disp:tgt_ver_disp  + tgt_height, 0:tgt_width] = target[:,:]
            target_new = target_new[0:tgt_height, abs(tgt_hor_disp):abs(tgt_hor_disp) + tgt_width]
        else:
            target_new[tgt_ver_disp:tgt_ver_disp + tgt_height, tgt_hor_disp:tgt_hor_disp + tgt_width] = target[:, :]
            target_new = target_new[0:tgt_height, 0:tgt_width]



    target_new = cv2.resize(target_new, (np.int(tgt_width / sub_pixel_factor), np.int(tgt_height / sub_pixel_factor)),
               cv2.INTER_CUBIC)


    video_frame[orig_tgt_position[0]:orig_tgt_position[0] + tgt_height / sub_pixel_factor,
    orig_tgt_position[1]:orig_tgt_position[1] + tgt_width / sub_pixel_factor, 0] = target_new[:, :]


    video_frame[:, :, 1] = video_frame[:, :, 0]
    video_frame[:, :, 2] = video_frame[:, :, 0]
    frame_noisy = noisy("gauss", video_frame)
    cv2.normalize(frame_noisy, frame_noisy, 0, 255, norm_type=cv2.NORM_MINMAX)


    frame_noisy[:, :, 1] = frame_noisy[:, :, 0]
    frame_noisy[:, :, 2] = frame_noisy[:, :, 0]

    # if sub_pixel_factor > 1:
    #     video_out[:, :, 0] = cv2.resize(video_frame[:, :, 0], (np.int(bkg_width/sub_pixel_factor), np.int(bkg_height/sub_pixel_factor)), cv2.INTER_CUBIC)
    #     video_out[:, :, 1] = video_out[:, :, 0].copy()
    #     video_out[:, :, 2] = video_out[:, :, 0].copy()
    # else:
    #     video_out = video_frame

    # video_out = cv2.filter2D(video_frame, -1, kernel)
    # video_out = video_frame
    video_out = frame_noisy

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
