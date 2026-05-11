import cv2
import math
import time
import numpy as np
import scipy.spatial.distance as spsd
import matplotlib.pyplot as plt
import pyopencl as cl



def send_gpu_job(queue, ctx, bld, mf,  a, b, data_points, workers):

    # t0 = time.time()
    a_buf = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=a)
    b_buf = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=b)
    dest_buf = cl.Buffer(ctx, mf.WRITE_ONLY, a.nbytes)

    # # build the Kernel
    # bld = cl.Program(ctx, kernel_prod).build()

    global_size = (data_points,)
    local_size = (workers,)

    # preferred_multiple = cl.Kernel(bld, 'kernel_prod').get_work_group_info( \
    #     cl.kernel_work_group_info.PREFERRED_WORK_GROUP_SIZE_MULTIPLE, \
    #     device)
    #
    # print("Data points:", data_points)
    # print("Workers:", workers)
    # print("Preferred work group size multiple:", preferred_multiple)
    #
    # if (workers % preferred_multiple):
    #     print("Number of workers not a preferred multiple (%d*N)." \
    #           % (preferred_multiple))
    #     print("Performance may be reduced.")

    exec_evt = bld.kernel_prod(queue, global_size, local_size, a_buf, b_buf, dest_buf)
    exec_evt.wait()
    # elapsed = 1e-9 * (exec_evt.profile.end - exec_evt.profile.start)
    # print("Execution time of test: %g s" % elapsed)
    c = np.empty_like(a)
    cl.enqueue_read_buffer(queue, dest_buf, c).wait()
    # t1 = time.time()
    # print t1-t0
    return c


def get_opfl(img1, img2, win_size_lk):
    # spatial derivatives for t0 and t1
    sobelx0 = cv2.Sobel(img1, cv2.CV_64F, 1, 0, ksize=3)
    sobely0 = cv2.Sobel(img1, cv2.CV_64F, 0, 1, ksize=3)
    sobelx1 = cv2.Sobel(img2, cv2.CV_64F, 1, 0, ksize=3)
    sobely1 = cv2.Sobel(img2, cv2.CV_64F, 0, 1, ksize=3)


    # average of t0 and t1
    Ix = (sobelx0 + sobelx1) / 2.
    Iy = (sobely0 + sobely1) / 2.

    # low pass filter images at t0 and t1
    prevGauss = cv2.GaussianBlur(img1, (3, 3), 0)
    currentGauss = cv2.GaussianBlur(img2, (3, 3), 0)

    # calculate difference of intensities between t0 and t1
    It = currentGauss - prevGauss
    It_bt = prevGauss - currentGauss

    # size of the image
    [x, y] = img2.shape

    xgrid, ygrid = np.meshgrid(np.arange(y), np.arange(x))

    U = np.zeros((x, y))
    V = np.zeros((x, y))

    # use filtering to sum gradient terms around each pixel
    sumKernel = np.ones((win_size_lk, win_size_lk))
    Ix2Sum = cv2.filter2D(np.double(Ix * Ix), -1, sumKernel)
    Iy2Sum = cv2.filter2D(np.double(Iy * Iy), -1, sumKernel)
    IxySum = cv2.filter2D(np.double(Ix * Iy), -1, sumKernel)
    IxtSum = cv2.filter2D(np.double(Ix * It), -1, sumKernel)
    IytSum = cv2.filter2D(np.double(Iy * It), -1, sumKernel)
    Ixt_btSum = cv2.filter2D(np.double(Ix * It_bt), -1, sumKernel)
    Iyt_btSum = cv2.filter2D(np.double(Iy * It_bt), -1, sumKernel)

    # calculate velocities using formulae
    denom = (Ix2Sum * Iy2Sum - IxySum * IxySum)
    denom[denom==0.] = 1e-6
    U = (-Iy2Sum * IxtSum + IxySum * IytSum) / denom
    V = (IxySum * IxtSum - Ix2Sum * IytSum) / denom

    U_bt = (-Iy2Sum * Ixt_btSum + IxySum * Iyt_btSum) / denom
    V_bt = (IxySum * Ixt_btSum - Ix2Sum * Iyt_btSum) / denom

    # ax = plt.gca()  # axis handle
    # ax.invert_yaxis()  # invert vertica axis for proper plot over image
    #
    # # show arrows. Reduce/increase the scale to make arrow longer/shorter
    # # plt.quiver(xgrid[::5, ::5], ygrid[::5, ::5], U[::5, ::5], V[::5, ::5], scale=1, scale_units='inches')
    # plt.quiver(U.shape[0]/2, U.shape[0]/2, np.sum(U), np.sum(V), scale=1000, scale_units='inches')
    # # show image
    # plt.imshow(img2, cmap=plt.get_cmap('gray'))
    # plt.pause(0.0001)
    # plt.clf()

    return U, V, U_bt, V_bt

def my_lktrack(ctx, bld, queue, mf, img1, img2, ptsI, nPtsI, winsize_ncc=10, win_size_lk=5, method=cv2.TM_CCOEFF_NORMED):
    """
    **SUMMARY**

    Lucas-Kanede Tracker with pyramids

    **PARAMETERS**

    img1 - Previous image or image containing the known bounding box (Numpy array)
    img2 - Current image
    ptsI - Points to track from the first image
           Format ptsI[0] - x1, ptsI[1] - y1, ptsI[2] - x2, ..
    nPtsI - Number of points to track from the first image
    winsize_ncc - size of the search window at each pyramid level in LK tracker (in int)
    method - Paramete specifying the comparison method for normalized cross correlation
             (see http://opencv.itseez.com/modules/imgproc/doc/object_detection.html?highlight=matchtemplate#cv2.matchTemplate)

    **RETURNS**

    fb - forward-backward confidence value. (corresponds to euclidean distance between).
    ncc - normCrossCorrelation values
    status - Indicates positive tracks. 1 = PosTrack 0 = NegTrack
    ptsJ - Calculated Points of second image

    """
    start1 = time.time()




    template_pt = []
    target_pt = []
    target_kk = []
    fb_pt = []
    ptsJ = [-1] * len(ptsI)

    #
    # #Optical Flow in all points of image using filtering
    # U, V , U_bt, V_bt = get_opfl(img1, img2, win_size_lk)
    # my_status = np.ones((nPtsI, 1), np.int32)
    # for i in range(nPtsI):
    #     xb = int((ptsI[2 * i]))
    #     yb = int((ptsI[2 * i + 1]))
    #     # if i == 0:
    #     #     print  U[xb, yb],  V[xb, yb]
    #     # print ptsI[2 * i], ptsI[2 * i + 1], xb, yb
    #
    #     # if np.abs(U[xb, yb]) > win_size_lk/1. or np.abs(V[xb, yb]) > win_size_lk/1.:
    #     #     my_status[i] = 0
    #     template_pt.append((ptsI[2 * i], ptsI[2 * i + 1]))  # add displacement
    #     target_pt.append((ptsI[2 * i] + U[yb, xb], ptsI[2 * i + 1] - V[yb, xb])) # vertical component sign change and index swap!!
    #     fb_pt.append((ptsI[2 * i] , ptsI[2 * i + 1] ))
    #
    # #U, V = get_opfl(img2, img1, win_size_lk)
    # my_status_bt = np.ones((nPtsI, 1), np.int32)
    # # for i in range(nPtsI):
    # #     xb = int((target_pt[i][0]))
    # #     yb = int((target_pt[i][1]))
    # #     # print ptsI[2 * i], ptsI[2 * i + 1], xb, yb
    # #     if np.abs(U_bt[xb, yb]) > win_size_lk /1. or np.abs(V_bt[xb, yb]) > win_size_lk /1.:
    # #         my_status_bt[i] = 0

    #
    end2 = 0
    end2 = 0
    #

    # Optical Flow only on grid points using surroundings
    # spatial derivatives for t0 and t1
    sobelx0 = cv2.Sobel(img1, cv2.CV_64F, 1, 0, ksize=3)
    sobely0 = cv2.Sobel(img1, cv2.CV_64F, 0, 1, ksize=3)
    sobelx1 = cv2.Sobel(img2, cv2.CV_64F, 1, 0, ksize=3)
    sobely1 = cv2.Sobel(img2, cv2.CV_64F, 0, 1, ksize=3)

    # sobelx0, sobely0 = np.gradient(img1)
    # sobelx1, sobely1 = np.gradient(img2)

    # average of t0 and t1
    Ix = (sobelx0 + sobelx1) / 2.
    Iy = (sobely0 + sobely1) / 2.



    # low pass filter images at t0 and t1
    prevGauss = cv2.GaussianBlur(img1, (3, 3), 0)
    currentGauss = cv2.GaussianBlur(img2, (3, 3), 0)

    # calculate difference of intensities between t0 and t1
    It = currentGauss - prevGauss
    It_bt = prevGauss - currentGauss
    # size of the image
    [x, y] = img2.shape
    win_nElem = win_size_lk ** 2
    margin = int(win_size_lk/2.)

    my_status = np.ones((nPtsI, 1), np.int32)
    my_status_bt = np.ones((nPtsI, 1), np.int32)



    #
    # for i in range(nPtsI):
    #     xb = int((ptsI[2 * i]))
    #     yb = int((ptsI[2 * i + 1]))
    #     # print ptsI[2 * i], ptsI[2 * i + 1], xb, yb
    #
    #     # pre-calculate window quantities
    #     Ixwin = Ix[xb - margin:xb + margin + 1, yb - margin:yb + margin + 1]
    #     Iywin = Iy[xb - margin:xb + margin + 1, yb - margin:yb + margin + 1]
    #     Itwin = It[xb - margin:xb + margin + 1, yb - margin:yb + margin + 1]
    #
    #
    #
    #     # get the terms of the spatial gradients matrix
    #     Ix2Sum = np.sum(np.square(Ixwin))
    #     Iy2Sum = np.sum(np.square(Iywin))
    #     IxySum = np.sum(np.multiply(Ixwin, Iywin))
    #
    #
    #
    #
    #     # get the terms of the temporal contribution matrix
    #     IxtSum = np.sum(np.multiply(Ixwin, Itwin))
    #     IytSum = np.sum(np.multiply(Iywin, Itwin))
    #
    #
    #     U = (-Iy2Sum * IxtSum + IxySum * IytSum) / (Ix2Sum * Iy2Sum - IxySum * IxySum)
    #     V = (IxySum * IxtSum - Ix2Sum * IytSum) / (Ix2Sum * Iy2Sum - IxySum * IxySum)
    #     template_pt.append((ptsI[2 * i], ptsI[2 * i + 1]))  # add displacement
    #     target_pt.append((ptsI[2 * i] + U, ptsI[2 * i + 1] -  V))
    #
    #     if np.abs(U) > win_size_lk/1. or np.abs(V) > win_size_lk/1.:
    #        my_status[i] = 0
    #
    #     # changes needed for backwards
    #     Itwin = It_bt[xb - margin:xb + margin + 1, yb - margin:yb + margin + 1]
    #     IxtSum = np.sum(np.multiply(Ixwin, Itwin))
    #     IytSum = np.sum(np.multiply(Iywin, Itwin))
    #     U = (-Iy2Sum * IxtSum + IxySum * IytSum) / (Ix2Sum * Iy2Sum - IxySum * IxySum)
    #     V = (IxySum * IxtSum - Ix2Sum * IytSum) / (Ix2Sum * Iy2Sum - IxySum * IxySum)
    #     if np.abs(U) > win_size_lk / 1. or np.abs(V) > win_size_lk / 1.:
    #         my_status_bt[i] = 0
    #     end2temp = time.time()
    #     end2 = end2 + (end2temp - start2)


    # Prepare GPU environment
    # platform = cl.get_platforms()[0]
    # device = platform.get_devices()[1]
    # ctx = cl.Context([device])
    # queue = cl.CommandQueue(ctx, properties=cl.command_queue_properties.PROFILING_ENABLE)
    # mf = cl.mem_flags



    # data_points =  int(pow(2, np.ceil(np.log(nPtsI * win_size_lk ** 2)/np.log(2))))    # closer power of 2
    data_points =  int(pow(2, np.ceil(np.log(7 * nPtsI * win_size_lk ** 2)/np.log(2))))    # closer power of 2

    workers = 2 ** 7



    # print("Platform name:", platform.name)
    # print("Platform profile:", platform.profile)
    # print("Platform vendor:", platform.vendor)
    # print("Platform version:", platform.version)
    # print("---------------------------------------------------------------")
    # print("Device name:", device.name)
    # print("Device type:", cl.device_type.to_string(device.type))
    # print("Device memory: ", device.global_mem_size // 1024 // 1024, 'MB')
    # print("Device max clock speed:", device.max_clock_frequency, 'MHz')
    # print("Device compute units:", device.max_compute_units)
    # print("Device max work group size:", device.max_work_group_size)
    # print("Device max work item sizes:", device.max_work_item_sizes)

    # Kernel program for products
    # kernel_prod = """
    #     __kernel void kernel_prod(__global const float *a,
    #     __global const float *b, __global float *c)
    #     {
    #                 int gid = get_global_id(0);
    #                 //printf("%i\\n",gid);
    #                 if (gid < """ + str(7*nPtsI*win_size_lk**2) + """)
    #                 {
    #                     float a_temp;
    #                     float b_temp;
    #                     float c_temp;
    #                     a_temp = a[gid]; // a element (by global ref)
    #                     b_temp = b[gid]; // b element (by global ref)
    #
    #                     c_temp = a_temp * b_temp; // product of elements
    #                     //printf("%i, %d, %d, %d\\n",gid, a_temp, b_temp, c_temp);
    #                     c[gid] = c_temp; // store result in global memory
    #                 }
    #         }
    # """






    # define arrays for all grid points
    IxwinAll = []
    IywinAll = []
    ItwinAll = []
    It_btwinAll = []
    for i in range(nPtsI):
        yb = int(np.round(ptsI[2 * i]))
        xb = int(np.round(ptsI[2 * i + 1]))


        IxwinAll.append((Ix[xb - margin:xb + margin + 1, yb - margin:yb + margin + 1]))
        IywinAll.append((Iy[xb - margin:xb + margin + 1, yb - margin:yb + margin + 1]))
        ItwinAll.append((It[xb - margin:xb + margin + 1, yb - margin:yb + margin + 1]))
        It_btwinAll.append((It_bt[xb - margin:xb + margin + 1, yb - margin:yb + margin + 1]))

    IxwinAll = np.asarray(IxwinAll).flatten().astype(np.float32)
    IywinAll = np.asarray(IywinAll).flatten().astype(np.float32)
    ItwinAll = np.asarray(ItwinAll).flatten().astype(np.float32)
    It_btwinAll = np.asarray(It_btwinAll).flatten().astype(np.float32)

    # Put all flattened data in two arrays organised in such a way  that all operations are made with a single send to gpu
    arr_a = np.asarray([IxwinAll, IywinAll, IxwinAll, IxwinAll, IywinAll, IxwinAll, IywinAll])
    arr_b = np.asarray([IxwinAll, IywinAll, IywinAll, ItwinAll, ItwinAll, It_btwinAll, It_btwinAll])


    start2 = time.time()


    # send gpu calculation of all terms for all grid points
    arr_c = send_gpu_job(queue, ctx, bld, mf, arr_a, arr_b, data_points, workers)
    # arr_c = arr_a*arr_b

    # Ix2All = send_gpu_job(queue, ctx, mf, kernel_prod, IxwinAll, IxwinAll, data_points, workers)
    # Iy2All = send_gpu_job(queue, ctx, mf, kernel_prod, IywinAll, IywinAll, data_points, workers)
    # IxyAll = send_gpu_job(queue, ctx, mf, kernel_prod, IxwinAll, IywinAll, data_points, workers)
    # IxtAll = send_gpu_job(queue, ctx, mf, kernel_prod, IxwinAll, ItwinAll, data_points, workers)
    # IytAll = send_gpu_job(queue, ctx, mf, kernel_prod, IywinAll, ItwinAll, data_points, workers)
    # Ixt_btAll = send_gpu_job(queue, ctx, mf, kernel_prod, IxwinAll, It_btwinAll, data_points, workers)
    # Iyt_btAll = send_gpu_job(queue, ctx, mf, kernel_prod, IywinAll, It_btwinAll, data_points, workers)

    end2temp = time.time()
    end2 = end2 + (end2temp - start2)

    # get array containing the sum of every win_nElem elements
    arr_c_sums = np.sum(arr_c.reshape(-1, win_nElem), axis=1)

    accV = 0
    for i in range(nPtsI):
        Ix2Sum = arr_c_sums[i]
        Iy2Sum = arr_c_sums[nPtsI + i]
        IxySum = arr_c_sums[2 * nPtsI + i]
        IxtSum = arr_c_sums[3 * nPtsI + i]
        IytSum = arr_c_sums[4 * nPtsI + i]
        Ixt_btSum = arr_c_sums[5 * nPtsI + i]
        Iyt_btSum = arr_c_sums[6 * nPtsI + i]

        denom = (Ix2Sum * Iy2Sum - IxySum * IxySum)
        if np.abs(denom) < 10.:
            denom = 1e-6
            my_status[i] = 0
            # continue


        U = (-Iy2Sum * IxtSum + IxySum * IytSum) / denom
        V = (IxySum * IxtSum - Ix2Sum * IytSum) / denom
        template_pt.append((ptsI[2 * i], ptsI[2 * i + 1]))  # add displacement
        target_pt.append((ptsI[2 * i ] + np.transpose(U), ptsI[2 * i + 1 ] -  np.transpose(V))) # vertical component sign change!!!
        target_kk.append((ptsI[2 * i ], ptsI[2 * i + 1]))
        # if i == 0:
        #     print V
        # w, v = np.linalg.eig(np.array([[Ix2Sum, IxySum], [IxySum, Iy2Sum]]))

        # if np.min(w) == 0:
        #     my_status[i] = 0

        # if np.abs(U) > win_size_lk/2. or np.abs(V) > win_size_lk/2.:
        #    my_status[i] = 0

        # changes needed for backwards

        U_bt = (-Iy2Sum * Ixt_btSum + IxySum * Iyt_btSum) / denom
        V_bt = (IxySum * Ixt_btSum - Ix2Sum * Iyt_btSum) / denom


        # if np.abs(U_bt) > win_size_lk /2. or np.abs(V_bt) > win_size_lk /2.:
        #     my_status_bt[i] = 0

        my_status_bt[i]  = my_status[i]


    # convert to Numpy arrays
    template_pt = np.asarray(template_pt, dtype="float32")
    target_pt = np.asarray(target_pt, dtype="float32")
    target_kk = np.asarray(target_kk, dtype="float32")
    fb_pt = template_pt
    # fb_pt = np.asarray(fb_pt, dtype="float32")

    # print np.mean(target_pt[0]), np.mean(target_pt[1])

    # #
    # target_kk, status, track_error = cv2.calcOpticalFlowPyrLK(img1, img2, template_pt, target_kk,
    #                                                           winSize=(win_size_lk, win_size_lk),
    #                                                           flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
    #                                                           criteria=(
    #                                                           cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.3))
    #
    # fb_pt, status_bt, track_error_bt = cv2.calcOpticalFlowPyrLK(img2, img1, target_kk, fb_pt,
    #                                                             winSize=(win_size_lk, win_size_lk),
    #                                                             flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
    #                                                             criteria=(
    #                                                             cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.3))

    # status = status & status_bt
    status = my_status & my_status_bt
    # status =  np.ones((nPtsI,1), np.int32)
    # print  target_pt[0], target_kk[0]

    # target_pt = target_kk
    # end2 = time.time()
    # print np.sum(status)
    # print np.sum(my_status)


    ncc = normCrossCorrelation(img1, img2, template_pt, target_pt, status, winsize_ncc, method)

    fb = euclideanDistance(template_pt, target_pt)



    newfb = -1 * np.ones(len(fb))
    newncc = -1 * np.ones(len(ncc))
    for i in np.argwhere(status):
        i = i[0]
        ptsJ[2 * i] = target_pt[i][0]
        ptsJ[2 * i + 1] = target_pt[i][1]
        newfb[i] = fb[i]
        newncc[i] = ncc[i]

    end1 = time.time()
    mtime1 = end1 - start1
    mtime2 = end2

    #
    # print "total time", end1-start1
    # print "time", mtime2/mtime1*100, '%'
    print "time", mtime2

    return newfb, newncc, status, ptsJ


def euclideanDistance(point1, point2):
    """
    **SUMMARY**

    Calculates eculidean distance between two points

    **PARAMETERS**

    point1 - vector of points
    point2 - vector of points with same length

    **RETURNS**

    match = returns a vector of eculidean distance
    """
    match = ((point1[:, 0] - point2[:, 0]) ** 2 + (point1[:, 1] - point2[:, 1]) ** 2) ** 0.5
    return match


def normCrossCorrelation(img1, img2, pt0, pt1, status, winsize, method=cv2.TM_CCOEFF_NORMED):
    """
    **SUMMARY**

    Calculates normalized cross correlation for every point.

    **PARAMETERS**

    img1 - Image 1.
    img2 - Image 2.
    pt0 - vector of points of img1
    pt1 - vector of points of img2
    status - Switch which point pairs should be calculated.
             if status[i] == 1 => match[i] is calculated.
             else match[i] = 0.0
    winsize- Size of quadratic area around the point
             which is compared.
    method - Specifies the way how image regions are compared. see cv2.matchTemplate

    **RETURNS**

    match - Output: Array will contain ncc values.
            0.0 if not calculated.

    """

    # start1 = time.time()
    # end2 = 0
    nPts = len(pt0)
    match = np.zeros(nPts)
    for i in np.argwhere(status):
        # start2 = time.time()
        i = i[0]
        patch1 = cv2.getRectSubPix(img1, (winsize, winsize), tuple(pt0[i]))
        patch2 = cv2.getRectSubPix(img2, (winsize, winsize), tuple(pt1[i]))
        match[i] = cv2.matchTemplate(patch1, patch2, method)
        # end2tmp = time.time()
        # end2 = end2 + (end2tmp- start2)
    # end1 = time.time()
    # mtime1 = end1 - start1
    # mtime2 = end2
    # print   "total time: ", mtime1*1000
    # print   "time: ", mtime2*1000
    return match
