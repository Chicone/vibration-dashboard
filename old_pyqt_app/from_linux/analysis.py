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
from fbtrack import *
import time as tm

def bbox_proc(i, j, cx, cy, minF, maxF, d):

    global alg, delta_time, \
        Fs, thick,  box_size,  \
        peak_vec, store_frames, \
        xsize, ysize, nb

#    tracker = cv2.Tracker_create(alg)

    initBox = None

    dspl = []  # stores time and vertical displacement
    #dsplh = []
    #elapsed = [] # stores the processing time of each frame
    time = 0

    peaks = []      # store peaks height
    peakstr = []    # store peaks strength measure

    edges = []

    start1 = tm.time()
    mtime2 = 0
    gpu_time_acc = 0
    cpu_time_acc = 0
    cnt = 0
    # Loop over the small frames
    for f in arange(len(store_frames)):
        # tm.sleep(1)

        # select region of the current bounding box (including surrounding space)
        frame = store_frames[f][cy:cy+ysize, cx:cx+xsize]
        newg = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)



        # If ROI is available (either hard coded or by user input)
        if initBox is not None:

            #start_time = timeit.default_timer()
#            ret, roiBox = tracker.update(frame)

            start2 = tm.time()

            newbb, shift, gpu_time, cpu_time = fbtrack(ctx, bld, queue, mf,  oldg, newg, bb, 10, 10, 5, 5)
            gpu_time_acc += gpu_time
            cpu_time_acc += cpu_time
            cnt += 1
            # print newbb
            oldg = newg
#             bb = newbb

            end2temp = tm.time()
            mtime2 = mtime2 + (end2temp - start2)
            # if tracker  cannot locate target in current frame
            # keep the original position
#            if ret == False:
            if newbb == False:
                dspl.append([time, tly])
                time += delta_time
                continue
                #elapsed.append(timeit.default_timer() - start_time) # store processing time for each frame

#            x, y, w, h = roiBox    # coordinates of ROI used for studying vertical displacement
            x = bb[0]
            y = bb[1]
            w = bb[2]-bb[0]
            h = bb[3]-bb[1]


            #cv2.rectangle(frame, (tl[0], tl[1]), (br[0], br[1]), (255, 0, 0), 2)
            #cv2.rectangle(frame, (tlx,tly ), (tlx + box_size[0], tly + box_size[1] ), (0, 255, 0), 2)
            cv2.rectangle(frame, (int(x), int(y)), (int(x+w), int(y+h)), (0, 255, 0), 2)
            cv2.imshow('frame', frame)
            key = cv2.waitKey(1) & 0xFF

            if d == True:
                y += h/2.              # use centroid
            else:
                y = x + w/2.              # use centroid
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
            tlx = thick
            tly = thick
#            initBox = (tlx, tly,  box_size[0],  box_size[1])

            # Initialise trackers
#            ret = tracker.init(frame, initBox)

            oldg = newg
            initBox = (tlx, tly, tlx + box_size[0], tly + box_size[1])
            bb = initBox

    print "Avg GPU time ", gpu_time_acc/cnt, "Avg CPU time ", cpu_time_acc/cnt

    end1 = tm.time()
    mtime1 = end1 - start1
    print "Image side ", w
    print "total time: ", mtime1
    print "time", mtime2

    dspl = np.asarray(dspl)
    #x = dspl[:,0]
    y = dspl[:,1]

    N = len(y)  # length of the signal (number of samples)
    #N = 2048
    k = arange(N)
    T = N / Fs  # total time
    frq = k / T  # two sides frequency range
    frq = frq[range(N / 2)]  # one side frequency range
    Y = scipy.fft(signal.detrend(y)) / N
    Y = Y[range(N / 2)]
    abs_Y = abs(Y)
    no_std = 5

    # peak detection using PeakUtils
#    abs_Y[frq < 10] = 0 # region out of interest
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
        if int(minF) <= peaks_x[m] <= int(maxF):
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

    return frq, y, abs_Y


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

    # plt.figure(3)
    # f, t, Sxx = signal.spectrogram(y, Fs, nperseg=64, noverlap=32, nfft=1024)
    # plt.pcolormesh(t, f, Sxx)
    # #plt.xlim([0.0, 9.5])
    # #plt.ylim([0.0, 200])
    # plt.title('Spectrogram Vertical Direction')
    # plt.ylabel('Frequency [Hz]')
    # plt.xlabel('Time [sec]')
    # #plt.ion()
    # #plt.colorbar()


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
#        cv2.imshow("frame0", frame0)
        print roiPts

def run_analysis(path, tl, br, d, Fsg, nb, minF, maxF):
    global alg, delta_time, Fs, \
        thick, box_size, peak_vec, \
        store_frames, xsize, ysize, ctx, bld, queue, mf


    #global alg, frame0, roiPts, inputMode,  peak_vec
    Fs = float(Fsg)
    print path, tl, br, nb

    start_time = timeit.default_timer()

    #gobject.threads_init()

    roiPts = []
    peak_vec = []
    temp_files = '/home/luis/Videos/Temp/'


    alg = "MEDIANFLOW"
    path_no = 0
    #Fs = 2000.  # sampling frequency
    thick = 5  # thickness of the surrounding space in pixels

    # number of boxes per direction to split the ROI
    #nb = 45 # 2 means 4 boxes, 3 means 9 boxes, etc
    #nb = 16 # number of boxes = nb**2

    delta_time = 1/Fs
    ncores = 8
    ncores = 1
    # number of cores to use

    # cap0 = cv2.VideoCapture(paths[path_no])
    # frame0 = ret0, frame0 = cap0.read()
    # fps = cap0.get(cv2.CAP_PROP_FPS)
    # print fps
    # tl = (195, 270)
    # br = (213, 288)
    #
    # tl = (45, 202)
    # br = (355, 507)

    tl = (10, 10)
    br = (1000, 1000)

    # (223, 247)(454, 478) on gearbox

    w = br[0] - tl[0]
    h = br[1] - tl[1]

    # crop ROI from video
    os.system('/usr/local/bin/ffmpeg -loglevel panic  -y -i ' \
                 + path \
                 + ' -filter:v "crop=' + str(w+2*thick) + ':' + str(h+2*thick) + ':' + str(tl[0]-thick) + ':' + str(tl[1]-thick) \
                 + '" -c:v rawvideo ' \
                 + temp_files + 'ROI.avi')


    # select the ROI leaving a band of pixels on the outside
    tl = (thick, thick)
    br = (tl[0] + w, tl[1] + h)

    # read the ROI video's first frame
    cap0 = cv2.VideoCapture(temp_files + 'ROI.avi')
    # cap0 = cv2.VideoCapture(path)
    ret0, frame0 = cap0.read()


    nPtsI = 10*10
    win_size_lk = 5

    # Kernel program for products
    kernel_prod = """
        __kernel void kernel_prod(__global const float *a,
        __global const float *b, __global float *c)
        {
                    int gid = get_global_id(0);
                    //printf("%i\\n",gid);
                    if (gid < """ + str(7*nPtsI*win_size_lk**2) + """)
                    {
                        float a_temp;
                        float b_temp;
                        float c_temp;
                        a_temp = a[gid]; // a element (by global ref)
                        b_temp = b[gid]; // b element (by global ref)

                        c_temp = a_temp * b_temp; // product of elements
                        //printf("%i, %d, %d, %d\\n",gid, a_temp, b_temp, c_temp);
                        c[gid] = c_temp; // store result in global memory
                    }
            }
    """
    # Image Convolution Using OpenCL. A Step by Step Tutorial Step 2
    kernel_convolve = """
        __kernel void convolve(
        const __global float * pInput,
        __constant float * pFilter,
        __global float * pOutput,
        const int nInWidth,
        const int nFilterWidth)
        {
            int x_start = get_group_id(0)*get_local_size(0)-1;
            int y_start = get_group_id(1)*get_local_size(1)-1;
            int x_end = (get_group_id(0)+1)*get_local_size(0)+1;
            int y_end = (get_group_id(1)+1)*get_local_size(1)+1;
            int kk = get_local_id(0);
            int kk2 = get_local_id(1);
            //printf("%i,%i,%i,%i,%i,%i\\n",x_start,y_start,x_end,y_end ,kk,kk2);

            __local float wgInput[34][34];

            for(int j=y_start+get_local_id(1); j<y_end; j+=get_local_size(1) )
            {
                for(int i=x_start+get_local_id(0); i<x_end; i+=get_local_size(0) )
                {
                    //if (kk == 0) printf("%i,%i,%i,%i\\n",j,i, kk, kk2);
                    wgInput[j-y_start][i-x_start] = pInput[j*nInWidth + i];
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            const int xInCenter =  get_global_id(0);
            const int yInCenter =  get_global_id(1);


            if ( xInCenter < nInWidth || yInCenter < nInWidth  )
            {
                const int nFilterSize = nFilterWidth*nFilterWidth;
                const int nFilterHalf = nFilterWidth/2;
                float sumSobelx = 0;
                float sumSobely = 0;

                // handle edges by leaving them untouched
                if (xInCenter == 0 || yInCenter == 0 || xInCenter == nInWidth-1 || yInCenter == nInWidth-1 )
                    return;

                for (int r = 0; r < nFilterWidth; r++)
                {
                    const int idxFtmp = r * nFilterWidth;
                    const int yLocal = (yInCenter - nFilterHalf) + r - y_start;

                    for (int c = 0; c < nFilterWidth; c++)
                    {
                        const int idxF = idxFtmp + c;
                        const int xLocal = (xInCenter - nFilterHalf) + c - x_start;
                        //if (yInCenter == 1 == xInCenter)
                        //    printf("%i,%i,%f,%f\\n", yLocal, xLocal,pFilter[(nFilterSize-1) - idxF], wgInput[yLocal][xLocal]);

                        sumSobelx += pFilter[(nFilterSize-1) - idxF] * wgInput[yLocal][xLocal]; // for convolution

                        sumSobely += pFilter[(2*nFilterSize-1) - idxF] * wgInput[yLocal][xLocal]; // for convolution
                    }
                }
                const int idxOut = yInCenter * nInWidth + xInCenter;
                const int idxOuty = idxOut + nInWidth*nInWidth;
                //printf ("%i,%i\\n", idxOut,idxOuty);
                pOutput[idxOut] = sumSobelx;
                pOutput[idxOuty] = sumSobely;
            }
        }
     """



    platform = cl.get_platforms()[0]
    device = platform.get_devices()[0]
    ctx = cl.Context([device])
    # build the Kernel
    bld = cl.Program(ctx, kernel_convolve).build()
    # bld = cl.Program(ctx, kernel_prod).build()
    queue = cl.CommandQueue(ctx, properties=cl.command_queue_properties.PROFILING_ENABLE)
    # queue = cl.CommandQueue(ctx, properties=cl.command_queue_properties.OUT_OF_ORDER_EXEC_MODE_ENABLE)

    mf = cl.mem_flags



    print("Platform name:", platform.name)
    print("Platform profile:", platform.profile)
    print("Platform vendor:", platform.vendor)
    print("Platform version:", platform.version)
    print("---------------------------------------------------------------")
    print("Device name:", device.name)
    print("Device type:", cl.device_type.to_string(device.type))
    print("Device memory: ", device.global_mem_size // 1024 // 1024, 'MB')
    print("Device max clock speed:", device.max_clock_frequency, 'MHz')
    print("Device compute units:", device.max_compute_units)
    print("Device max work group size:", device.max_work_group_size)
    print("Device max work item sizes:", device.max_work_item_sizes)


    cv2.imwrite(temp_files + 'frame.png', frame0) # write frame to disk

    # # apply automatic Canny edge detection using the computed median
    # sigma = 0.33
    # v = np.median(frame0)
    # lower = 45 #int(max(0, (1.0 - sigma) * v))
    # upper = 65 #int(min(255, (1.0 + sigma) * v))
    # edged = cv2.Canny(frame0, lower, upper)
    #
    # print upper, lower
    # cv2.imshow('edge', edged)

    # read ROI video
    cap = cv2.VideoCapture(temp_files + 'ROI.avi')

    # Loop over the frames
    store_frames = []
    while (True):

        ret, frame = cap.read() # read frame

        # If frame is not grabbed, exit
        if not ret:
            break

        store_frames.append(frame) # store frame

    fps = cap0.get(cv2.CAP_PROP_FPS)
    print str(fps) + ' fps'

    # box size
    box_size = (int(w/float(nb)),int(h/float(nb)))
    # box_size = (int(round(w/float(nb))),int(round(h/float(nb))))

    trsize = w/float(nb)
    xtrat= (trsize - int(trsize)) * nb / int(trsize)
    center = int(xtrat/2.)
    center = 0

    #peak_vec = []
    cnt = 0
    threads = []

    # size of the bounding boxes
    xsize = box_size[0] + 2*thick
    ysize = box_size[1] + 2*thick

    # loop over bounding boxes
    for j in arange(0 + center, nb + center):
        for i in arange(0 + center, nb + center):
            print i-center, j-center
            cnt+=1

            tlx = (i)*box_size[0] + thick
            tly = (j)*box_size[1] + thick
            cv2.rectangle(frame0, (tl[0], tl[1]), (br[0], br[1]), (255, 0, 0), 1)
            cv2.rectangle(frame0, (tlx , tly ), (tlx + box_size[0], tly + box_size[1] ), (0, 255, 0), 1)

            cx = tl[0] + i*box_size[0] - thick
            cy = tl[1] + j*box_size[1] - thick

            if nb == 1:
                frq, y , abs_Y = bbox_proc(i, j, cx, cy, minF, maxF, d)
#                cv2.imshow('frame0', frame0)
#                cv2.waitKey(25)
                return frq, y, abs_Y

            # define thread
            t = threading.Thread(target=bbox_proc, args=(i, j, cx, cy, minF, maxF, d))
            #t = threading.Thread(target=bbox_proc, args=(i, j, ffmpeg_cmd, output))
            threads.append(t)
            # if all cores are assigned threads or we are running the last threads
            if cnt == ncores or (j == nb-1 and i == nb-1 ):

                cv2.imshow('frame0', frame0)
                cv2.waitKey(1)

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

    return imatrix, imatrix2





