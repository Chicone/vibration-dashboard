__author__ = "luiscamara"

from timeit import Timer
import CMT
import numpy as np
import cv2
import argparse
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
import csv
import timeit
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.collections import PolyCollection
from matplotlib.colors import colorConverter
from numpy.core.multiarray import arange


frame = None
roiPts = []
inputMode = False
cannyPts = []
cannyMode = False

def write_results(alg_name, vtime,  vdisp, htime, hdisp, frame_time ):
    '''This function write tracking reults to csv files'''
    f = open(alg_name + '.txt', 'wt')
    try:
        writer = csv.writer(f)
        writer.writerow(('vtime', 'vdisp', 'htime', 'hdisp', 'proc_time'))
        for i in range(len(vtime)):
            writer.writerow((vtime[i], vdisp[i], htime[i], hdisp[i], frame_time[i]))
    finally:
        f.close()

# select 4 points on the image for bounding box
def selectROI(event, x, y, flags, param):
    # grab the reference to the current frame, list of ROI points and whether or not it is ROI selection mode
    global frame, roiPts, inputMode

    # if we are in ROI selection mode, the mouse was clicked, and we do not already have four points, then update the list of ROI points with the (x, y) location of the click and draw the circle
    if inputMode and event == cv2.EVENT_LBUTTONDOWN and len(roiPts) < 4:
        roiPts.append((x, y))
        cv2.circle(frame, (x, y), 2, (0, 255, 0), 2)
        cv2.imshow("frame", frame)
        print roiPts

# select two edges on the image (and snap) to measure pixels
def selectCanny(event, x, y, flags, param):
    # grab the reference to the current frame, list of ROI points and whether or not it is ROI selection mode
    global frame, cannyPts, cannyMode

    # if we are in Canny selection mode, the mouse was clicked, and we do not already have 2 points
    # then update the list of points with the (x, y) location of the click and draw the circle
    if cannyMode and event == cv2.EVENT_LBUTTONDOWN and len(cannyPts) < 2:
        cannyPts.append((x, y))
        cv2.circle(frame, (x, y), 3, (0, 255,0), 2)
        cv2.imshow("frame", frame)
        #print cannyPts

def track_combo(vpath, alg):

    #algNames = ["CMT", "TM", "MIL", "BOOSTING", "MEDIANFLOW"]

    global frame, roiPts, inputMode, cannyPts, cannyMode, convFactor, alg_names, paths

    cap = cv2.VideoCapture(vpath)
    result = cap.isOpened()
    #print result, cap.get(cv2.CAP_PROP_FPS)

    # Create  trackers
    # Each will track a different ROI to study vertical and horizontal directions

    trackerv = cv2.Tracker_create(alg)
    trackerh = cv2.Tracker_create(alg)

    # same for CMT algorithm
    cmtv = CMT.CMT.CMT()
    cmth = CMT.CMT.CMT()


    # Initialise variables
    initBoxv = None
    dsplv = []  # stores time and vertical displacement
    dsplh = []  # stores time and horizontal displacement
    elapsed = [] # stores the processing time of each frame
    delta_time = 0.0005 # 1/2000.
    time = 0
    termination = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 1, 1)


    # Loop over the frames
    while (True):
        sleep(0 / 30.)
        ret, frame = cap.read() # read frame

        # If frame is not grabbed exit
        if not ret:
            break

        # If ROI is available (either hard coded or by user input)
        if initBoxv is not None:

            if alg == 'TM':
                # Convert to gray
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

                # Compare with the selected patch using correlation coefficients
                start_time = timeit.default_timer()
                resultv = cv2.matchTemplate(gray, patchv, cv2.TM_CCOEFF_NORMED)

                # Variables used to compare bbox location of consecutive frames
                prev_locv = max_locv

                # Get the location of the most similar region (top left corner)
                min_valv, max_valv, min_locv, max_locv = cv2.minMaxLoc(resultv)
                elapsed.append(timeit.default_timer() - start_time)  # store processing time for each frame

                # This is to avoid detecting bbox too far (unlikely) from the previous one. Keeps the previous location
                if np.abs(max_locv[0] - prev_locv[0]) > wv or np.abs(max_locv[1] - prev_locv[1]) > hv:
                    max_locv = prev_locv

                # Define the bounding box and draw it
                top_leftv = max_locv
                bottom_rightv = (top_leftv[0] + wv, top_leftv[1] + hv)
                cv2.rectangle(frame, top_leftv, bottom_rightv, [0,255,0], 2)

                dsplv.append([time,top_leftv[1]+hv/2.])
                time += delta_time

            elif alg == 'CMT':
                im_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

                start_time = timeit.default_timer()
                cmtv.process_frame(im_gray)
                elapsed.append(timeit.default_timer() - start_time)  # store processing time for each frame


                # Draw updated estimate
                if cmtv.has_result:
                    xv, yv  = cmtv.tl[0], cmtv.tl[1]
                    wv, hv = cmtv.br[0] - xv, cmtv.br[1] - yv
                    cv2.rectangle(frame, (int(xv), int(yv)), (int(xv + wv), int(yv + hv)), (0, 255, 0), 2)
                yv += hv/2.
                dsplv.append([time,yv])
                time += delta_time
            elif alg == 'MEANSHIFT':
                hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

                start_time = timeit.default_timer()
                dstv = cv2.calcBackProject([hsv], [2], roiHistv, [0, 255], 1)

                # Comment for Camshift
                # apply meanshift to get the new location
                retv, roiBoxv = cv2.meanShift(dstv, roiBoxv, termination)
                elapsed.append(timeit.default_timer() - start_time)  # store processing time for each frame

                xv, yv, wv, hv = roiBoxv
                cv2.rectangle(frame, (xv, yv), (xv + wv, yv + hv), (0, 255, 0), 2)
                yv += hv/2.
                dsplv.append([time, yv])    # store time and vertical displacement
                time += delta_time
                # cv2.imshow('RIO', roiHistv)


            elif alg == 'CAMSHIFT':
                hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

                start_time = timeit.default_timer()
                dstv = cv2.calcBackProject([hsv], [2], roiHistv, [0, 255], 1)

                retv, roiBoxv = cv2.CamShift(dstv, roiBoxv, termination)
                ptsv = np.int0(cv2.boxPoints(retv))

                cv2.polylines(frame, [ptsv], True, (0,255,0), 2)
                elapsed.append(timeit.default_timer() - start_time)  # store processing time for each frame

                xv, yv, wv, hv = roiBoxv
                cv2.rectangle(frame, (xv, yv), (xv + wv, yv + hv), (0, 255, 0), 2)
                yv += hv/2.
                dsplv.append([time, yv])    # store time and vertical displacement
                time += delta_time

            else:
                start_time = timeit.default_timer()
                retv, roiBoxv = trackerv.update(frame)
                elapsed.append(timeit.default_timer() - start_time) # store processing time for each frame

                if retv == True:
                    xv, yv, wv, hv = roiBoxv
                    roiBoxv_aux = roiBoxv
                else:
                    xv, yv, wv, hv = roiBoxv_aux
                       # coordinates of ROI used for studying vertical displacement

                cv2.rectangle(frame, (int(xv), int(yv)), (int(xv + wv), int(yv + hv)), (0, 255, 0), 2)
                yv += hv/2.              # use centroid
                #xv += wv/2.              # use centroid
                dsplv.append([time, yv])    # store time and vertical displacement
                #dsplv.append([time, xv])    # store time and vertical displacement

                time += delta_time

        # Show the frame and record if the user presses a key
        cv2.imshow('frame', frame)

        cv2.moveWindow('frame', 0, 0)
        key = cv2.waitKey(1) & 0xFF

        # Initialize the ROI
        if initBoxv == None:

            # Set coordinates and then calculate  widths and heights of bounding boxes
            tlv = (193,254)
            brv = (253,271)
            tlv = (220,310)
            brv = (280,340)

            # bounding box at the center of the frame
            tlv = (int(frame.shape[1]/2.-10), int(frame.shape[0]/2.-10))
            brv = (int(frame.shape[1]/2.+10), int(frame.shape[0]/2.+10))
            # tlh = (int(frame.shape[0]/2.-10), int(frame.shape[1]/2.-10))
            # brh = (int(frame.shape[0]/2.+10), int(frame.shape[1]/2.+10))

            wv = brv[0] - tlv[0]
            hv = brv[1] - tlv[1]
            initBoxv = (tlv[0], tlv[1], wv, hv)
            initBoxv_aux = initBoxv


            if  alg == 'TM':
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                patchv = gray[tlv[1]:brv[1], tlv[0]:brv[0]]

                # store the first location
                max_locv = tlv
            elif alg == 'CMT':
                # Read first frame
                status, frame = cap.read()
                im_gray0 = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                im_draw = np.copy(frame)
                cmtv.initialise(im_gray0, tlv, brv)

            elif alg == 'MEANSHIFT' or alg == 'CAMSHIFT':
                # grab the ROI for the bounding box and convert it to the HSV color space
                orig = frame.copy()
                roiv = orig[tlv[1]:brv[1], tlv[0]:brv[0]]

                roiv_hsv = cv2.cvtColor(roiv, cv2.COLOR_BGR2HSV)
                maskv = cv2.inRange(roiv_hsv, np.array((150., 0., 0.)), np.array((155., 255., 255.)))

                # compute a HSV histogram for the ROI and store the bounding box
                roiHistv = cv2.calcHist([roiv_hsv], [2], None, [255], [0, 255])

                roiHistv = cv2.normalize(roiHistv, 0, 255, cv2.NORM_MINMAX)
                roiBoxv = (tlv[0], tlv[1], wv, hv)
                cv2.rectangle(frame, (tlv[0], tlv[1]), (brv[0], brv[1]), 255, 2)
            else:
                # Initialise trackers
                retv = trackerv.init(frame, initBoxv)


        # Handle if the 'c' key is pressed, then go into Canny selection mode
        # Also, if conversion factor has been previously modified from 1, we dont need this
        if key == ord("c") and len(cannyPts) < 2 and convFactor == 1:

            # Setup the mouse callback
            cv2.namedWindow("frame")
            cv2.setMouseCallback("frame", selectCanny)

            cannyMode = True # update mode

            # Calculate edges using Canny
            edges = cv2.Canny(cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY), 100, 200)
            frame[edges!=0] = (0, 0, 255) # turn edges to red color

            # Wait for user to input 2 points
            while len(cannyPts) < 2:
                cv2.imshow("frame", frame)
                cv2.waitKey(100)

            # Run over the two points
            for i in range(len(cannyPts)):
                x = cannyPts[i][0]
                y = cannyPts[i][1]

                # Scan the surroundings of selected point looking for Canny lines and snap to them
                switch = False
                for cc1 in (0, 1, -1, 2, -2, 3, -3):
                    for cc2 in (0, 1, -1, 2, -2, 3, -3):
                        if edges[y+cc1,x+cc2] !=0: # line found
                            (x,y) = (x + cc2, y + cc1) # update point
                            print (x,y)
                            switch = True
                            break
                    if switch == True: # exit loop completely if point has been found
                        break


            lineDist = math.sqrt((cannyPts[1][0] - cannyPts[0][0])**2 +
                                 (cannyPts[1][1]- cannyPts[0][1])**2)

            # Make conversion from pixels to mm by selecting edges of a known reference (e.g break disc)
            convFactor = 0.11/lineDist # Here brake disk's diameter is  0.11 m

        # Handle if the 'i' key is pressed, then go into ROI selection mode
        if key == ord("i") and len(roiPts) < 4:

            # Setup the mouse callback
            cv2.namedWindow("frame")
            cv2.setMouseCallback("frame", selectROI)

            # Indicate that we are in input mode
            inputMode = True

            # Wait until 4 reference ROI points have selected by user
            while len(roiPts) < 4:
                cv2.imshow("frame", frame)
                cv2.waitKey(100)

            # Determine the top-left and bottom-right points
            roiPts = np.array(roiPts)
            s = roiPts.sum(axis=1)
            tlv = roiPts[np.argmin(s)]
            brv = roiPts[np.argmax(s)]

            # width and height of selected bounding box
            wv =  brv[0] - tlv[0]
            hv =  brv[1] - tlv[1]

            initBoxv = (tlv[0], tlv[1], wv, hv)


            if  alg == 'TM':
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                patchv = gray[tlv[1]:brv[1], tlv[0]:brv[0]]

                # store the first location
                max_locv = tlv
            elif alg == 'CMT':
                # Read first frame
                status, frame = cap.read()
                im_gray0 = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                im_draw = np.copy(frame)
                cmtv.initialise(im_gray0, tlv, brv)

            elif alg == 'MEANSHIFT' or alg == 'CAMSHIFT':
                # grab the ROI for the bounding box and convert it to the HSV color space
                orig = frame.copy()
                roiv = orig[tlv[1]:brv[1], tlv[0]:brv[0]]

                roiv_hsv = cv2.cvtColor(roiv, cv2.COLOR_BGR2HSV)
                maskv = cv2.inRange(roiv_hsv, np.array((150., 0., 0.)), np.array((180., 255., 255.)))

                # compute a HSV histogram for the ROI and store the bounding box
                roiHistv = cv2.calcHist([roiv_hsv], [0], None, [255], [0, 255])
                roiHistv = cv2.normalize(roiHistv, 0, 255, cv2.NORM_MINMAX)
                roiBoxv = (tlv[0], tlv[1], wv, hv)
                cv2.rectangle(frame, (tlv[0], tlv[1]), (brv[0], brv[1]), 255, 2)
            else:
                # Initialise trackers
                retv = trackerv.init(frame, initBoxv)


        # if the 'q' key is pressed, stop the loop
        elif key == ord("q"):
            break

    # This call tries to match the vertical displacements of
    # the ground truth ans the tracker for the landing gear

    return dsplv, elapsed

def cc(arg):
    return colorConverter.to_rgba(arg, alpha=0.6)

###### MAIN ######
def main():
    # grab the reference to the current frame, list of ROI
    # points and whether or not it is ROI selection mode
    global convFactor, alg_names, paths
    convFactor = 1  # Initialise conversion factor

    path = '/Users/luiscamara/Documents/Vision_Artificial/TFM_Airbus/videos/'
    paths = [path + 'Shakers/03_30Hz_10G__cut_1000_frames.avi',               # 0
             path + 'Shakers/05_55Hz_0,1G__cut_1000_frames.avi',              # 1
             path + 'Shakers/10_120Hz_10G__cut_1000_frames.avi',              # 2
             path + 'Motion/Test_Target_Video_2000frm_1_0_n5.avi']# 3
    # path + 'Motion/Test_Target_Video_2000frm_1_0.avi']  # 3

#    plt.figure()
#    plt.suptitle('Shaker vertical position in pixels (h) vs time in seconds')
    fig, ax = plt.subplots(nrows=5, ncols=2, sharex=True, sharey=True)
    #fig.suptitle('Test 03 f = 30Hz acc = 10G')
    #fig.suptitle('Test 05 f = 55Hz acc = 0.1G')
    # fig.suptitle('Test 10 f = 120Hz acc = 10G')
    fig.suptitle(r'$A_{f_{1}} = 5.0 \ px; \ f_{1}=100 Hz;\   f_{2}=500 Hz; \  f_{3}=750 Hz$', fontsize=14)
    #fig.text(0.5, 0.01, 'Time (s)', ha='center', color='b')
    fig.text(0.01, 0.5, 'Vertical displacement / pixels', va='center', rotation='vertical', color='b', size=14)
    fig.text(0.97, 0.5, 'FFT', va='center', rotation=270, color='r', size=16)
#    plt.ylabel('Vertical displacement/m')

#    fig = plt.figure(1)
#    ax = fig.gca(projection='3d')
#    sps = []
#    zs = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0 ]
    alg_names = [ "CMT", "TM", "BOOSTING", "MEDIANFLOW", "MIL", "MEANSHIFT", "TLD", "CAMSHIFT"]
    for i in range (0,1):

        print alg_names[i]
        [dsplv, elapsed] = track_combo(paths[3], alg_names[i])
        print  "Avg time per frame:       %f seconds\n" % np.mean(elapsed)
        dsplv = np.asarray(dsplv)
        xv = dsplv[:,0]
        yv = dsplv[:,1]

        ax01 = plt.subplot(8,2,(2*(i+1)-1))
        # ax01.plot(xv[0:100], yv[0:100], 'b')
        ax01.plot(xv[1000:1100], yv[1000:1100], 'b')


        ax01.tick_params(axis='y', which='both', labelsize=8)
        ax01.tick_params(axis='x', which='both', labelsize=8)
        ax01.locator_params(axis='y',nbins=5)
        ax01.locator_params(axis='x',nbins=5)
        #for label in ax01.yaxis.get_ticklabels()[::2]:
        #    label.set_visible(False)

        plt.title(alg_names[i], size=10)
        if i == 7:
            plt.xlabel('Time / s', size=12)

        #ax02 = ax01.twinx().twiny().twinx()
        #
        Fs = 2e3                # sampling frequency
        N = len(xv)              # length of the signal (number of samples)
        k = arange(N)
        T = N/Fs                # total time
        frq = k/T               # two sides frequency range
        frq = frq[range(N/2)]   # one side frequency range
        Y = scipy.fft(signal.detrend(yv))/N
        Y = Y[range(N/2)]


        ax02 = plt.subplot(8,2,(2*(i+1)) )
        ax02.plot(frq[0:1000], abs(Y[0:1000]), 'r')


        ax02.tick_params(axis='y', which='both', labelsize=8)
        ax02.tick_params(axis='x', which='both', labelsize=8)
        ax02.locator_params(axis='y',nbins=3)
        ax02.locator_params(axis='x',nbins=10)


        #for label in ax02.yaxis.get_ticklabels()[::2]:
        #    label.set_visible(False)

        plt.title(alg_names[i], size=10)
        if i == 7:
            plt.xlabel('Frequency / Hz', size=12)




            #
        # ax02.plot(frq[0:100], abs(Y[0:100]), 'r')

#        ax02.tick_params(axis='y', which='both', labelsize=7, labelcolor='r')
#        ax02.tick_params(axis='x', which='both', labelsize=8, labelcolor='r')
#        plt.plot(xv[200:400], yv[200:400], label=alg_names[i])

        #plt.tick_params(axis='x', which='both', labelsize=7,labelcolor='r')

        #plt.tick_params(axis='y', which='both', labelsize=7, labelcolor='r')
    # fig.tight_layout()


#        sps.append(list(zip(xv, yv)))
#    poly = PolyCollection(sps,
#            closed=False,
#            facecolors= [cc('r'), cc('g'), cc('b'), cc('y'), cc('r'), cc('g'), cc('b'), cc('y'), cc('r'), cc('g')])
#    ax.add_collection3d(poly, zs=zs, zdir='y')

#    poly.set_alpha(0.7)
#    ax.set_xlabel('Time')
#    ax.set_xlim3d(0, 2)
#    ax.set_ylabel('Algorithm')
#    ax.set_ylim3d(-1, 10)
#    ax.set_zlabel('Vertical displacement')
#    ax.set_zlim3d(280, 300)

        # plt.subplot(312)
        # Fs = 2e3                # sampling frequency
        # N = len(xv)              # length of the signal (number of samples)
        # k = arange(N)
        # T = N/Fs                # total time
        # frq = k/T               # two sides frequency range
        # frq = frq[range(N/2)]   # one side frequency range
        # #Y = scipy.fft(yv- np.mean(yv))/N            # fft computing and normalization
        # Y = scipy.fft(signal.detrend(yv))/N
        # Yb = scipy.fft(signal.detrend(yb)) / N
        # Y = Y[range(N/2)]
        # Yb = Yb[range(N/2)]
        # plt.plot(frq, abs(Y),'r') # plotting the spectrum
        # #plt.plot(frq, abs(Yb), 'g')  # plotting the spectrum
        # plt.xlabel('Freq (Hz)')
        # plt.ylabel('|Y(freq)|')
        #
        #
        # plt.subplot(313)
        #
        # time = np.arange(N) / Fs
        #
#        f, t, Sxx = signal.spectrogram(yv, Fs, nperseg=512, noverlap=32, nfft=2048)
#        plt.pcolormesh(t, f, Sxx)
        # plt.xlim([0.0, 0.5])
        # plt.ylim([0.0, 200])
        # plt.title('Spectrogram')
        # plt.ylabel('Frequency [Hz]')
        # plt.xlabel('Time [sec]')
        # #plt.colorbar()
    plt.show()



    #print open('results.txt', 'rt').read()


if __name__ == "__main__":
    main()