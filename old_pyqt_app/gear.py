__author__ = "luiscamara"


import numpy as np
import cv2
import time
import os
import sys
import matplotlib.pyplot as plt
import matplotlib.axes as ax
import scipy
from scipy import signal
#import time
import CMT.CMT
from time import sleep, clock
import math
import timeit
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.collections import PolyCollection
from matplotlib.colors import colorConverter
from numpy.core.multiarray import arange
import threading
#import gobject
import  peakutils
from peakutils.plot import plot as pplot


def pixel_proc(i, j, cx, cy):

        global alg, box_size,  peak_vec, store_frames, xsize, ysize
        #print i,j

        # create cropped videos
        #os.system(cmd)

        #cap = cv2.VideoCapture(path)

        tracker = cv2.Tracker_create(alg)

        initBox = None

        dspl = []  # stores time and vertical displacement
        #dsplh = []
        #elapsed = [] # stores the processing time of each frame
        time = 0
        termination = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 1, 1)

        peaks = []      # store peaks height
        peakstr = []    # store peaks strength measure

        edges = []
        # Loop over the small frames
        for f in arange(len(store_frames)):
            frame = store_frames[f][cy:cy+ysize, cx:cx+xsize]
        #while (True):

            #ret, frame = cap.read()

            ## If frame is not grabbed exit
            #if not ret:
            #    break

            # If ROI is available (either hard coded or by user input)
            if initBox is not None:

                #start_time = timeit.default_timer()
                ret, roiBox = tracker.update(frame)

                # if tracker  cannot locate target in current frame
                # keep the original position
                if ret == False:
                    dspl.append([time, tly])
                    time += delta_time
                    continue
                    #elapsed.append(timeit.default_timer() - start_time) # store processing time for each frame

                x, y, w, h = roiBox    # coordinates of ROI used for studying vertical displacement

                #cv2.rectangle(frame, (tl[0], tl[1]), (br[0], br[1]), (255, 0, 0), 2)
                #cv2.rectangle(frame, (tlx,tly ), (tlx + box_size[0], tly + box_size[1] ), (0, 255, 0), 2)
                #cv2.rectangle(frame, (int(x), int(y)), (int(x+w), int(y+h)), (0, 255, 0), 2)

                y += h/2.              # use centroid
                #x += w/2.              # use centroid
                dspl.append([time, y])    # store time and vertical displacement
                #dsplh.append([time, x])    # store time and vertical displacement

                time += delta_time

            # Show the frame and record if the user presses a key
            #cv2.imshow('frame', frame)
#            cv2.imshow('edges', edges)

            #cv2.moveWindow('frame', 0, 0)
#            key = cv2.waitKey(1) & 0xFF

            # Initialize the ROI
            if initBox == None:
                tlx = box_size[0]
                tly = box_size[1]
                initBox = (tlx, tly,  box_size[0],  box_size[1])

                # Initialise trackers
                ret = tracker.init(frame, initBox)

        dspl = np.asarray(dspl)
        x = dspl[:,0]
        y = dspl[:,1]

        N = len(x)  # length of the signal (number of samples)
        #N = 2048
        k = arange(N)
        T = N / Fs  # total time
        frq = k / T  # two sides frequency range
        frq = frq[range(N / 2)]  # one side frequency range
        Y = scipy.fft(signal.detrend(y)) / N
        Y = Y[range(N / 2)]
        abs_Y = abs(Y)
        no_std = 5

#         # my own peak detection
#         for k in arange(int(30), int(0.5 * N)-30):
#             if abs_Y[k] == np.max(abs_Y[k-5:k+5]):
# #            if abs_Y[k] > abs_Y[k-1] and abs_Y[k] > abs_Y[k+1]:
#                 lsep = 1
#                 # if curve is decreasing (mean of a few values) increase separation
#                 # as it is probably part of the peak
#                 for l in arange(0,21):
#                     if np.mean(abs_Y[k-l-5:k-l]) >= np.mean(abs_Y[k-l-6:k-l-1]):
#                         lsep += 1
#                     else:
#                         break
#                 rsep = 1
#                 # same for the right side of the maximum
#                 for r in arange(0,21):
#                     if np.mean(abs_Y[k-r-5:k-r]) >= np.mean(abs_Y[k-r-6:k-r-1]):
#                         rsep += 1
#                     else:
#                         break
#
#                 # hard coded values
#                 lsep = 10
#                 rsep = 10
#
#                 lstd = np.std(abs_Y[k-lsep-10:k-lsep])
#                 lmean = np.mean(abs_Y[k-lsep-10:k-lsep])
#                 rstd = np.std(abs_Y[k+rsep:k+rsep+10])
#                 rmean = np.mean(abs_Y[k+rsep:k+rsep+10])
#
#                 # detect peak if its height  surpasses a number of
#                 # standard deviations the data around it
#                 if abs(abs_Y[k] - lmean) > no_std*lstd \
#                         and abs(abs_Y[k] - rmean) > no_std*rstd \
#                         and abs_Y[k] > abs_Y[k - 1] \
#                         and abs_Y[k] > abs_Y[k + 1]:
#
#                     ph = abs_Y[k]
#                     # store the height of the peaks
#                     peaks.append([frq[k],ph])
#
#                     # store the peak strengh (average number of std deviation above surronding data)
#                     peakstr.append([frq[k], ((ph-lmean)/lstd + (ph-rmean)/rstd)/2])

        # peak detection using PeakUtils
        abs_Y[frq < 10] = 0 # region out of interest
#        abs_Y[frq > 80] = 0 # region out of interest

        # get the idex of peaks in
        pk_indexes =  peakutils.indexes(abs_Y, thres=0.2, min_dist=10)
        try:
            peaks_x =  peakutils.interpolate(frq, abs_Y, ind = pk_indexes )
        except:
            peaks_x = frq[pk_indexes]
 #       plt.figure()
 #       pplot(frq[0:int(0.1*N)], abs_Y[0:int(0.1*N)], pk_indexes )

        # # if no peaks have been detected add one at zero (to avoid breaking the code)
        # if np.size(peaks_x) == 0:
        #     peaks.append([0,0])
        # else:
        #     #peaks.append([peaks_x, abs_Y[pk_indexes]])
        #
        #     #peakstr = peaks
        #
        #     #peaksa = np.asarray(peaks)


        switch = False
        freq_ox_max = 0
        strength_of_max = 0
        for m in range(len(pk_indexes)):
            if 600 <= peaks_x[m] <= 650:
                if  abs_Y[pk_indexes[m]] > strength_of_max:
                    strength_of_max = abs_Y[pk_indexes[m]]
                    freq_ox_max = peaks_x[m]
                switch = True


        #break # store only one maximum

        if switch == True:
            lock = threading.Lock()
            lock.acquire()
            peak_vec.append([freq_ox_max, strength_of_max, i, j])
            lock.release()
        else:
            lock = threading.Lock()
            lock.acquire()
            peak_vec.append([0, 0, i, j])
            lock.release()


#        plt.figure(1)
        # #        plt.plot(frq[0:int(0.1*N)], abs(Y[0:int(0.1*N)]), 'r')
        # plt.clf()
        # #        plt.plot(frq[10:int(0.1 * N)], abs_Y[10:int(0.1 * N)], 'r')
#        plt.plot(frq[0:int(0.1*N)], abs_Y[0:int(0.1*N)], 'r')
        # plt.plot(frq[10:N], np.convolve(abs_Y[10:N], np.ones((10,)) / 10)[(10 - 1):], 'b')
        # plt.plot(peaksa[:, 0], peaksa[:, 1], 'o')
        #
        # # plt.plot(peaksa[:,0], peaksa[:,1], 'o')
        # plt.title('Vertical direction')
        # plt.xlabel('Frequency (Hz)', size=10)
        # plt.ylabel('FFT', size=10)
#        plt.ion()
        # plt.savefig('pv.png')
#        plt.show()


        # plt.figure(2)
        # f, t, Sxx = signal.spectrogram(y, Fs, nperseg=64, noverlap=32, nfft=1024)
        # plt.pcolormesh(t, f, Sxx)
        # #plt.xlim([0.0, 9.5])
        # #plt.ylim([0.0, 200])
        # plt.title('Spectrogram Vertical Direction')
        # plt.ylabel('Frequency [Hz]')
        # plt.xlabel('Time [sec]')
        # plt.ion()
        # plt.colorbar()

def getGradientMagnitude(im):
    "Get magnitude of gradient for given image"
    ddepth = cv2.CV_64F
    dx = cv2.Sobel(im, ddepth, 1, 0)
    dy = cv2.Sobel(im, ddepth, 0, 1)
    dxabs = cv2.convertScaleAbs(dx)
    dyabs = cv2.convertScaleAbs(dy)
    mag = cv2.addWeighted(dxabs, 0.5, dyabs, 0.5, 0)
    return mag

def selectROI(event, x, y, flags, param):
    # grab the reference to the current frame, list of ROI points and whether or not it is ROI selection mode
    global frame0, roiPts, inputMode, tl, br

    # if we are in ROI selection mode, the mouse was clicked, and we do not already have four points, then update the list of ROI points with the (x, y) location of the click and draw the circle
    if inputMode and event == cv2.EVENT_LBUTTONDOWN and len(roiPts) < 4:
        roiPts.append((x, y))
        cv2.circle(frame0, (x, y), 2, (0, 255, 0), 2)
        cv2.imshow("frame0", frame0)
        print roiPts

global frame0, roiPts, inputMode,  peak_vec

start_time = timeit.default_timer()

#gobject.threads_init()

roiPts = []
peak_vec = []
temp_files = '/Users/luiscamara/Documents/Vision_Artificial/TFM_Airbus/temp/'
path = '/Users/luiscamara/Documents/Vision_Artificial/TFM_Airbus/videos/'
paths = [path + 'Shakers/03_30Hz_10G__cut_1000_frames.avi',               # 0
             path + 'Shakers/05_55Hz_0,1G__cut_1000_frames.avi',          # 1
             path + 'Shakers/10_120Hz_10G__cut_1000_frames.avi' ,          # 2
             path + 'Gear/Messung_1_2000fps_cut30s.avi'                   # 3
                                                                , ]

alg = "MEDIANFLOW"
path_no = 3
Fs = 2000.  # sampling frequency

# number of boxes per direction to split the ROI
#nb = 45 # 2 means 4 boxes, 3 means 9 boxes, etc
nb = 128 # number of boxes = nb**2

delta_time = 1/Fs
ncores = 8
# number of cores to use

# cap0 = cv2.VideoCapture(paths[path_no])
# frame0 = ret0, frame0 = cap0.read()
# fps = cap0.get(cv2.CAP_PROP_FPS)
# print fps

# Handle if the 'i' key is pressed, then go into ROI selection mode
if len(roiPts) < 4:

    # # Setup the mouse callback
    # cv2.namedWindow("frame0")
    # cv2.setMouseCallback("frame0", selectROI)
    #
    # # Indicate that we are in input mode
    # inputMode = True
    #
    #  # Wait until 4 reference ROI points have selected by user
    # while len(roiPts) < 4:
    #     cv2.imshow("frame0", frame0)
    #     cv2.waitKey(100)
    #
    # # Determine the top-left and bottom-right points
    # roiPts = np.asarray(roiPts)
    # s = roiPts.sum(axis=1)
    # tl = roiPts[np.argmin(s)]
    # br = roiPts[np.argmax(s)]

    # hard coded gear
    tl = (300, 150)
    br = (460, 310)

    # hard coded Shaker
    tl = (20, 170)
    br = (404, 554)

    # gear full image
    tl = (5, 5)
    br = (840, 680)

    w = br[0] - tl[0]
    h = br[1] - tl[1]

    # crop video to selected region plus a 5 pixel frame
    os.system('/usr/local/bin/ffmpeg -loglevel panic  -y -i ' \
                 + paths[path_no] \
                 + ' -filter:v "crop=' + str(w+10) + ':' + str(h+10) + ':' + str(tl[0]-5) + ':' + str(tl[1]-5) \
                 + '" -c:v rawvideo ' \
                 + temp_files + '/ROI.avi')

    print '/usr/local/bin/ffmpeg -loglevel panic  -y -i ' \
                 + paths[path_no] \
                 + ' -filter:v "crop=' + str(w+10) + ':' + str(h+10) + ':' + str(tl[0]-5) + ':' + str(tl[1]-5) \
                 + '" -c:v rawvideo ' \
                 + temp_files + 'ROI.avi'
    # select the Roi leaving a frame of 5 pixels on the outside
    tl = (5, 5)
    br = (tl[0]+w, tl[1]+h)

    # width and height of selected bounding box
    #w = br[0] - tl[0]
    #h = br[1] - tl[1]

    #cv2.rectangle(frame0, (tl[0], tl[1]), (br[0], br[1]), (255, 0, 0), 2)
    #cv2.imshow('frame', frame0)
    #cv2.imwrite('frame.png', frame0)
    ##initBoxv = (tl[0], tl[1], w, h)


cap0 = cv2.VideoCapture(temp_files + 'ROI.avi')
ret0, frame0 = cap0.read()
cv2.imwrite(temp_files + 'frame.png', frame0)

cap = cv2.VideoCapture(temp_files + 'ROI.avi')

# Loop over the frames
store_frames = []
while (True):

    ret, frame = cap.read() # read frame

    # If frame is not greabbed, exit
    if not ret:
        break

    store_frames.append(frame) # store frame

cv2.imwrite(temp_files + 'frame.png', frame0)

fps = cap0.get(cv2.CAP_PROP_FPS)
print fps

# box size
box_size = (int(w/float(nb)),int(h/float(nb)))

#peak_vec = []
cnt = 0
threads = []

#cap0 = cv2.VideoCapture(paths[path_no])

# size of the bounding boxes
xsize = 3 * box_size[0]
ysize = 3 * box_size[1]
for j in arange(0,nb):
    for i in arange(0,nb):
        print i, j
        cnt+=1

        tlx = (i)*box_size[0] + 5
        tly = (j)*box_size[1] + 5
        cv2.rectangle(frame0, (tl[0], tl[1]), (br[0], br[1]), (255, 0, 0), 1)
        cv2.rectangle(frame0, (tlx , tly ), (tlx + box_size[0], tly + box_size[1] ), (0, 255, 0), 1)


        cx = tl[0]+(i-1)*box_size[0]
        cy = tl[1]+(j-1)*box_size[1]

        #output = '/Users/luiscamara/Documents/Vision_Artificial/TFM_Airbus/videos/Shakers/crop_temp_' + str(cnt) +  '.avi'

        # ffmpeg_cmd = 'ffmpeg -loglevel panic  -y -i ' \
        #       + paths[path_no] \
        #       + ' -filter:v "crop=' + str(xsize) + ':' + str(ysize) +':'+ str(cx) + ':' + str(cy) + '" -c:v rawvideo ' \
        #       + output

        # ffmpeg_cmd = '/usr/local/bin/ffmpeg -loglevel panic  -y -i ' \
        #       + '/Users/luiscamara/Documents/Vision_Artificial/TFM_Airbus/videos/Shakers/ROI.avi'\
        #       + ' -filter:v "crop=' + str(xsize) + ':' + str(ysize) +':'+ str(cx) + ':' + str(cy) + '" -c:v rawvideo ' \
        #       + output

        # pixel_proc(i, j, cx, cy)
        # cv2.imshow('frame0', frame0)
        # cv2.waitKey(25)
        # continue

        # define thread
        t = threading.Thread(target=pixel_proc, args=(i, j, cx, cy))
        #t = threading.Thread(target=pixel_proc, args=(i, j, ffmpeg_cmd, output))
        threads.append(t)
        # if all cores are assigned threads or we are running the last threads
        if cnt == ncores or (j == nb-1 and i == nb-1 ):

            cv2.imshow('frame0', frame0)
            cv2.waitKey(25)

            # Start all threads
            for x in threads:
                x.start()

            # Wait for all of them to finish
            for x in threads:
               x.join()

            threads = []

#            #t.join()
#            print len(threading.enumerate())
#            while  len(threading.enumerate()) > 1:
#                time.sleep(0.5)
#                #print len(threading.enumerate())

            cnt = 0

#        if len(threading.enumerate()) > 1:
#            time.sleep(0.1)
            #print len(threading.enumerate())
#        print len(threading.enumerate())




peak_vec = np.asarray(peak_vec)
print peak_vec
#np.savetxt('/Users/luiscamara/Documents/Vision_Artificial/TFM_Airbus/videos/Shakers/map.txt', peak_vec )

imatrix = np.zeros((nb, nb))
imatrix2 = np.zeros((nb, nb))
for idx in arange(len(peak_vec)):
    j = int(peak_vec[idx,2])
    i = int(peak_vec[idx,3])
    imatrix[i,j] = peak_vec[idx,0] # for frequency of the peak (within the range specified)
    imatrix2[i,j] = peak_vec[idx,1] # for peak strength
#imatrix[imatrix==0] = np.min(imatrix)
#imatrix[imatrix2==0] = np.min(imatrix2)



plt.figure(3)
plt.imshow(imatrix, cmap=plt.get_cmap("hot"), interpolation='nearest')
plt.colorbar()
plt.savefig(temp_files + 'peak_freq.png')
#plt.show()

plt.figure(4)
plt.imshow(imatrix2, cmap=plt.get_cmap("hot"), interpolation='nearest')
plt.colorbar()
plt.savefig(temp_files + 'peak_strength.png')
#plt.show()

#plt.pause(10000000)

print 'Execution time: ' + str(timeit.default_timer() - start_time)


key = cv2.waitKey(1) & 0xFF








