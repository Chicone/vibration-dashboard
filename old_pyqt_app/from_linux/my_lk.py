
import cv2
import math
import time
import numpy as np
import scipy.spatial.distance as spsd
import matplotlib.pyplot as plt
import pyopencl as cl


def sobel_gpu(queue, ctx, bld, mf, img, kernel):

    a_buf = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=img.astype(np.float32()))
    b_buf = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=kernel)
    # dest_buf = cl.Buffer(ctx, mf.WRITE_ONLY, np.dtype(np.float32).itemsize)
    dest_buf = cl.Buffer(ctx, mf.WRITE_ONLY, 2*img.astype(np.float32()).nbytes)


    # build the Kernel
    # bld = cl.Program(ctx, kernel_prod).build()




    # img_points = int(pow(2, np.ceil(np.log(img.size) / np.log(2))))
    img_points = int(pow(2, np.ceil(np.log(img.shape[0]) / np.log(2))))

    # global_size = (img_points,)
    # local_size = (16*16,)
    # local_buffer = cl.LocalMemory(8100 * np.dtype('float32').itemsize);
    # start = time.time()

    exec_evt = bld.convolve(queue,
                            (img_points,img_points),
                            (32,32),
                            a_buf,
                            b_buf,
                            dest_buf,
                            np.int32(img.shape[0]),
                            np.int32(3))
    exec_evt.wait()
    # end = time.time()


    # elapsed = 1e-9 * (exec_evt.profile.end - exec_evt.profile.start)
    # print("Execution time of test: %g s" % elapsed)
    # c = np.zeros(1).astype(np.float32)
    # c = 2 * np.zeros_like(img.astype(np.float32()))
    c = np.zeros((2*img.shape[0], img.shape[0])).astype(np.float32())

    cl.enqueue_read_buffer(queue, dest_buf, c).wait()

    # print end - start

    return c


def send_gpu_job(queue, ctx, bld, mf,  a, b, data_points, workers):
    t2 = time.time()

    a_buf = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=a)
    b_buf = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=b)
    dest_buf = cl.Buffer(ctx, mf.WRITE_ONLY, a.nbytes)

    # build the Kernel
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
    elapsed = 1e-9 * (exec_evt.profile.end - exec_evt.profile.start)
    print("Execution time of test: %g s" % elapsed)
    c = np.zeros_like(a)

    cl.enqueue_read_buffer(queue, dest_buf, c).wait()

    t2e = time.time()
    print "kernel time", t2e-t2
    return c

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


    win_nElem = win_size_lk ** 2
    margin = int(win_size_lk/2.)

    fb_pt = []
    ptsJ = [-1] * len(ptsI)



    # define Sobel kernels
    # sobx_kernel = np.array([[1, 0, -1],[2, 0,-2],[1, 0, -1]]).astype(np.float32())
    # soby_kernel = np.array([[1, 2, 1],[0, 0, 0],[-1, -2, -1]]).astype(np.float32())
    sobxy_kernel =  np.array([[1, 0, -1],[2, 0,-2],[1, 0, -1],[1, 2, 1],[0, 0, 0],[-1, -2, -1]]).astype(np.float32())
    # sobx_kernel = np.array([[-3, 0, 3],[-10, 0, 10],[-3, 0, 3]]).astype(np.float32())
    # soby_kernel = np.array([[-3, -10, -3],[0, 0, 0],[3, 10, 3]]).astype(np.float32())
    # smooth_kernel = np.array([[1, 1, 1],[1, 1, 1],[1, 1, 1]]).astype(np.float32())
    #

    start2 = time.time()
    sobelxy1 = sobel_gpu(queue, ctx, bld, mf, img1, sobxy_kernel)
    sobelxy2 = sobel_gpu(queue, ctx, bld, mf, img2, sobxy_kernel)
    end2temp = time.time()
    end2 = (end2temp - start2)

    Ix = (sobelxy1[:img1.shape[0]] + sobelxy2[:img1.shape[0]]) / 2.
    Iy = (sobelxy1[img1.shape[0]:] + sobelxy2[img1.shape[0]:]) / 2.



    start3 = time.time()
    sobelx1 = cv2.Sobel(img1, cv2.CV_64F, 1, 0, ksize=3)
    sobely1 = cv2.Sobel(img1, cv2.CV_64F, 0, 1, ksize=3)
    sobelx2 = cv2.Sobel(img2, cv2.CV_64F, 1, 0, ksize=3)
    sobely2 = cv2.Sobel(img2, cv2.CV_64F, 0, 1, ksize=3)
    end3temp = time.time()
    end3 = (end3temp - start3)

    Ix = (sobelx1 + sobelx2) / 2.
    Iy = (sobely1 + sobely2) / 2.



    # low pass filter images at t0 and t1
    prevGauss = cv2.GaussianBlur(img1, (3, 3), 0)
    currentGauss = cv2.GaussianBlur(img2, (3, 3), 0)

    # calculate difference of intensities between t0 and t1
    It = currentGauss - prevGauss
    It_bt = prevGauss - currentGauss

    # size of the image
    [x, y] = img2.shape

    my_status = np.ones((nPtsI, 1), np.int32)
    my_status_bt = np.ones((nPtsI, 1), np.int32)

    # data_points =  int(pow(2, np.ceil(np.log(nPtsI * win_size_lk ** 2)/np.log(2))))    # closer power of 2
    data_points =  int(pow(2, np.ceil(np.log(7 * nPtsI * win_size_lk ** 2)/np.log(2))))    # closer power of 2

    workers = 2 ** 9



    # define arrays for all grid points
    IxwinAll = []
    IywinAll = []
    ItwinAll = []
    It_btwinAll = []
    for i in range(nPtsI): # loop over the grid points
        # swap indexes (x is y and vice verse) to make it compatible with point grid diretions
        yb = int((ptsI[2 * i]))
        xb = int((ptsI[2 * i + 1]))
        xbegin =  xb - margin
        xend = xb + margin + 1
        ybegin =  yb - margin
        yend = yb + margin + 1

        # apppend each point's neighbourhood
        IxwinAll.append((Ix[xbegin:xend, ybegin:yend]))
        IywinAll.append((Iy[xbegin:xend, ybegin:yend]))
        ItwinAll.append((It[xbegin:xend, ybegin:yend]))
        It_btwinAll.append((It_bt[xbegin:xend, ybegin:yend]))

    # convert to array
    IxwinAll = np.asarray(IxwinAll).flatten().astype(np.float32)
    IywinAll = np.asarray(IywinAll).flatten().astype(np.float32)
    ItwinAll = np.asarray(ItwinAll).flatten().astype(np.float32)
    It_btwinAll = np.asarray(It_btwinAll).flatten().astype(np.float32)

    # Put all flattened data in two arrays organised in such a way
    # that all operations are made with a single send to GPU
    arr_a = np.asarray([IxwinAll, IywinAll, IxwinAll, IxwinAll, IywinAll, IxwinAll, IywinAll]).flatten()
    arr_b = np.asarray([IxwinAll, IywinAll, IywinAll, ItwinAll, ItwinAll, It_btwinAll, It_btwinAll]).flatten()



    # send gpu calculation of all terms for all grid points
    # arr_c = send_gpu_job(queue, ctx, bld, mf, arr_a, arr_b, data_points, workers)
    arr_c = arr_a * arr_b
    # arr_c = np.zeros(7*len(IxwinAll))
    # for c in range(7*len(IxwinAll)):
    #     arr_c[c] = arr_a[c] * arr_b[c]




    # convert result to  array containing the sum of every point's neighbourhood
    arr_c_sums = np.sum(arr_c.reshape(-1, win_nElem), axis=1)

    # identify summation terms in the golval array
    Ix2Sum = arr_c_sums[0:nPtsI]
    Iy2Sum = arr_c_sums[nPtsI:2*nPtsI]
    IxySum = arr_c_sums[2*nPtsI:3*nPtsI]
    IxtSum = arr_c_sums[3*nPtsI:4*nPtsI]
    IytSum = arr_c_sums[4*nPtsI:5*nPtsI]
    Ixt_btSum = arr_c_sums[5*nPtsI:6*nPtsI]
    Iyt_btSum = arr_c_sums[6*nPtsI:7*nPtsI]

    # avoid zeros in the denominator
    denom = (Ix2Sum * Iy2Sum - IxySum * IxySum)
    mask = (denom == 0)
    denom[mask] = 1e-6
    my_status[mask] = 0 # disable points that cannot be calculated

    # calculate the displacements (forward and backward)
    U = (-Iy2Sum * IxtSum + IxySum * IytSum) / denom
    V = (IxySum * IxtSum - Ix2Sum * IytSum) / denom
    # U_bt = (-Iy2Sum * Ixt_btSum + IxySum * Iyt_btSum) / denom
    # V_bt = (IxySum * Ixt_btSum - Ix2Sum * Iyt_btSum) / denom

    # group points in pairs
    template_pt = np.asarray(zip(*[ptsI[i::2] for i in range(2)]), dtype="float32")

    # separate components and add displacements calculated with OF
    odd = ptsI[0::2]
    odd +=  U
    even = ptsI[1::2]
    even -= V # vertical component is sign changed

    # join components back
    merge = [None] * (len(odd) + len(even))
    merge[::2] = odd
    merge[1::2] = even
    target_pt =   np.asarray(zip(*[(merge)[i::2] for i in range(2)]), dtype="float32")


    # convert to Numpy arrays
    template_pt = np.asarray(template_pt, dtype="float32")
    target_pt = np.asarray(target_pt, dtype="float32")
    target_kk = target_pt
    fb_pt = np.asarray(fb_pt, dtype="float32")

    # print np.mean(target_pt[0]), np.mean(target_pt[1])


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
    #                                                             cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20,
    #                                                             0.3))

    # status = status & status_bt
    # status = my_status & my_status_bt
    # status =  np.ones((nPtsI,1), np.int32)
    status = my_status
    # end2 = time.time()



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
    mtime3 = end3
    # print   "total time: ", mtime1
    print   "time GPU: ", mtime2/mtime1*100, '%', "time CPU: ", mtime3/mtime1*100, '%'
    # print   "time frame: ", mtime2

    return newfb, newncc, status, ptsJ, mtime2/mtime1*100,mtime3/mtime1*100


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
        start2 = time.time()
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
