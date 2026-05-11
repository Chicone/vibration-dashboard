__author__ = 'luiscamara'

import numpy as np
import cv2
import sys
import matplotlib.pyplot as plt
import time
import matplotlib

def lucas_kanade0(video_path):

    # load video
    video = cv2.VideoCapture(video_path)


    # frames per second
    fps = round(video.get(cv2.CAP_PROP_FPS))
    print fps

    # size of the integration window
    wsize = 9
    margin = int(wsize/2)
    sparse = 1 # every n pixels
    #startFrame = 40
    startFrame = 1

    start = time.time()

     # loop over frames
    cnt = 0
    while video.isOpened():
        if np.mod(cnt,50) == 0:
            elapsed = (time.time() - start)
            print elapsed/49., cnt
            start = time.time()
        ret,frame = video.read() # read frame
        if cnt < startFrame: # change this to start video at different frame
            cnt += 1
            continue

        # convert to gray
        current = np.array(cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY),dtype=np.int16)
        current = cv2.resize(current,(0,0),fx=0.25,fy=0.25)
        # store first frame at t0
        if cnt == startFrame:
            prev = current
            cnt +=1
            continue

        # spatial derivatives for t0 and t1
        sobelx0 = cv2.Sobel(prev,cv2.CV_64F,1,0,ksize=3)
        sobely0 = cv2.Sobel(prev,cv2.CV_64F,0,1,ksize=3)
        sobelx1 = cv2.Sobel(current,cv2.CV_64F,1,0,ksize=3)
        sobely1 = cv2.Sobel(current,cv2.CV_64F,0,1,ksize=3)

        # average of t0 and t1
        Ix = (sobelx0 + sobelx1)/2.
        Iy = (sobely0 + sobely1)/2.

        # low pass filter images at t0 and t1
        prevGauss = cv2.GaussianBlur(prev,(5,5),0)
        currentGauss = cv2.GaussianBlur(current,(5,5),0)

        # calculate difference of intensities between t0 and t1
        It = currentGauss - prevGauss

        # size of the image
        [x,y] = current.shape

        #fig = plt.figure()
        subplotCnt = 1
        #for wsize in (3,5,9,15,21,31):
        for kk in (1,):

            margin = int(wsize/2)

            xdir = np.arange(margin,x,sparse)
            ydir = np.arange(margin,y,sparse)

            xgrid,ygrid = np.meshgrid(ydir,xdir)

            U = np.zeros((len(xdir),len(ydir)))
            V = np.zeros((len(xdir),len(ydir)))

            # loop over sparse pixels0 (taking into account integration window)
            for i in xdir:
                iv = int((i-margin)/sparse)
                for j in ydir:

                    # pre-calculate window quantities
                    Ixwin = Ix[i-margin:i+margin+1,j-margin:j+margin+1]
                    Iywin = Iy[i-margin:i+margin+1,j-margin:j+margin+1]
                    Itwin = It[i-margin:i+margin+1,j-margin:j+margin+1]

                    # get the terms of the spatial gradients matrix
                    Ix2Sum = np.sum(np.square(Ixwin))
                    Iy2Sum = np.sum(np.square(Iywin))
                    IxySum = np.sum(np.multiply(Ixwin,Iywin))

                    # get the terms of the temporal contribution matrix
                    IxtSum = np.sum(np.multiply(Ixwin,Itwin))
                    IytSum = np.sum(np.multiply(Iywin,Itwin))

                    # create matrix B
#                    B = np.array([[-IxtSum],[-IytSum]])

                    # calculate pseudo inverse
#                    psi = np.linalg.pinv(np.array([[Ix2Sum,IxySum],[IxySum,Iy2Sum]]))

                    # calculate velocity vector
#                    vvector = np.dot(psi,B)

                    # store velocity components of pixels considered
                    jv = int((j-margin)/sparse)
#                    U[iv,jv] = vvector[0]
#                    V[iv,jv] = vvector[1]

                    # without using pinv
                    U[iv,jv] =(-Iy2Sum*IxtSum + IxySum*IytSum)/(Ix2Sum*Iy2Sum - IxySum*IxySum)
                    V[iv,jv] =(IxySum*IxtSum - Ix2Sum*IytSum)/(Ix2Sum*Iy2Sum - IxySum*IxySum)


    #        U[np.abs(U)< zeroThresh] = 1e-10
    #        V[np.abs(V)< zeroThresh] = 1e-10

#            ax = fig.add_subplot(int(str(32) + str(subplotCnt)))
#            subplotCnt += 1
#             ax = plt.gca() # axis handle
#             ax.invert_yaxis() # invert vertica axis for proper plot over image
#
#             # show arrows. Reduce/increase the scale to make arrow longer/shorter
#             plt.quiver(xgrid[::10,::10],ygrid[::10,::10],U[::10,::10],-V[::10,::10],scale=3, scale_units='inches')
#
#             # show image
#             plt.imshow(current, cmap = plt.get_cmap('gray'))
#             ax.set_xticks([])
#             ax.set_yticks([])
#             plt.xlabel('wsize = '+str(wsize))
#
#             plt.pause(0.0001)
#             plt.clf()
            prev = current # update frame
            #print cnt/fps # print time in seconds
            cnt+=1
            # if cv2.waitKey(20) & 0xFF == ord('q'):
            #     break
    video.release()

def lucas_kanade(video_path):

    start1 = time.time()
    # load video
    video = cv2.VideoCapture(video_path)

    # frames per second
    fps = round(video.get(cv2.CAP_PROP_FPS))
    print fps

    # size of the integration window
    wsize = 9
    startFrame = 1

    start = time.time()

     # loop over frames
    cnt = 0
    time2 = 0
    while video.isOpened():
        if np.mod(cnt,100) == 0:
            elapsed = (time.time() - start)
            print 'elapsed =' , elapsed/49., cnt
            start = time.time()

        ret,frame = video.read() # read frame

        if not ret:
            break

        if cnt < startFrame: # change this to start video at different frame
            cnt += 1
            continue

        # convert to gray
        current = np.array(cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY),dtype=np.int16)
        current = cv2.resize(current,(0,0),fx=0.25,fy=0.25)

        # store first frame at t0
        if cnt == startFrame:
            prev = current
            cnt +=1
            continue


        # spatial derivatives for t0 and t1
        sobelx0 = cv2.Sobel(prev,cv2.CV_64F,1,0,ksize=3)
        sobely0 = cv2.Sobel(prev,cv2.CV_64F,0,1,ksize=3)
        sobelx1 = cv2.Sobel(current,cv2.CV_64F,1,0,ksize=3)
        sobely1 = cv2.Sobel(current,cv2.CV_64F,0,1,ksize=3)

        # average of t0 and t1
        Ix = (sobelx0 + sobelx1)/2.
        Iy = (sobely0 + sobely1)/2.


        # low pass filter images at t0 and t1
        prevGauss = cv2.GaussianBlur(prev,(5,5),0)
        currentGauss = cv2.GaussianBlur(current,(5,5),0)



        # calculate difference of intensities between t0 and t1
        It = currentGauss - prevGauss

        # size of the image
        [x,y] = current.shape

#        xgrid,ygrid = np.meshgrid(np.arange(y),np.arange(x))

        U = np.zeros((x,y))
        V = np.zeros((x,y))


        # use filtering to sum gradient terms around each pixel
        Ix2 = np.double(Ix * Ix)
        Iy2 = np.double(Iy * Iy)
        Ixy = np.double(Ix * Iy)
        Ixt = np.double(Ix * It)
        Iyt = np.double(Iy * It)


        start2 = time.time()

        sumKernel = np.ones((wsize,wsize))
        Ix2Sum = cv2.filter2D(Ix2,-1,sumKernel)
        Iy2Sum = cv2.filter2D(Iy2,-1,sumKernel)
        IxySum = cv2.filter2D(Ixy,-1,sumKernel)
        IxtSum = cv2.filter2D(Ixt,-1,sumKernel)
        IytSum = cv2.filter2D(Iyt,-1,sumKernel)
        end2temp = time.time()

        time2 = time2 + (end2temp - start2)

        # calculate velocities using formulae
        U =(-Iy2Sum*IxtSum + IxySum*IytSum)/(Ix2Sum*Iy2Sum - IxySum*IxySum)
        V =(IxySum*IxtSum - Ix2Sum*IytSum)/(Ix2Sum*Iy2Sum - IxySum*IxySum)

        # ax = plt.gca() # axis handle
        # ax.invert_yaxis() # invert vertica axis for proper plot over image
        #
        # # show arrows. Reduce/increase the scale to make arrow longer/shorter
        # plt.quiver(xgrid[::10,::10],ygrid[::10,::10],U[::10,::10],-V[::10,::10],scale=3, scale_units='inches')
        #
        # # show image
        # plt.imshow(current,cmap = plt.get_cmap('gray'))
        # plt.pause(0.0001)
        # plt.clf()
        prev = current # update frame
        #print cnt/fps # print time in seconds
        cnt+=1
        # if cv2.waitKey(20) & 0xFF == ord('q'):
        #     break
    end1 = time.time()
    time1 = (end1 - start1)

    print "toal time = ", time1
    print "Filter 2D time = ", time2
    video.release()


def horn_schunck(video_path):

    # load video
    video = cv2.VideoCapture(video_path)

    # frames per second
    fps = round(video.get(cv2.CAP_PROP_FPS))
    print fps

    # initialize parameters
    wsize = 15        # in this algorithm, this parameter is the size of the sum-filter kernel
    #startFrame = 40
    startFrame = 0
    regLambda = 10
    maxIter = 5
    print wsize,maxIter

    ret,frame = video.read() # read first frame
    current = np.array(cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY),dtype=np.int16)
    current = cv2.resize(current,(0,0),fx=0.25,fy=0.25)  # reduce frame size

    # size of the image
    [x,y] = current.shape

    # initialize velocity components
    U = np.zeros((x,y))
    V = np.zeros((x,y))

    # loop over frames
    cnt = 0
    start = time.time()
    while video.isOpened():
        if np.mod(cnt,200) == 0:
            elapsed = (time.time() - start)
            print 'elapsed =' , elapsed/200.
            start = time.time()

        ret,frame = video.read() # read frame
        if cnt < startFrame: # change this to start video at different frame
            cnt += 1
            continue
        # convert to gray
        current = np.array(cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY),dtype=np.int16)
        current = cv2.resize(current,(0,0),fx=0.25,fy=0.25)

        # store first frame at t0
        if cnt == startFrame:
            prev = current
            cnt +=1
            continue

        # spatial derivatives for t0 and t1
        sobelx0 = cv2.Sobel(prev,cv2.CV_64F,1,0,ksize=3)
        sobely0 = cv2.Sobel(prev,cv2.CV_64F,0,1,ksize=3)
        sobelx1 = cv2.Sobel(current,cv2.CV_64F,1,0,ksize=3)
        sobely1 = cv2.Sobel(current,cv2.CV_64F,0,1,ksize=3)

        # average of t0 and t1
        Ix = (sobelx0 + sobelx1)/2.
        Iy = (sobely0 + sobely1)/2.

        # low pass filter images at t0 and t1
        prevGauss = cv2.GaussianBlur(prev,(5,5),0)
        currentGauss = cv2.GaussianBlur(current,(5,5),0)

        # calculate difference of intensities between t0 and t1
        It = currentGauss - prevGauss

        # create grid for plotting velocities (note axes are inverted)
        xgrid,ygrid = np.meshgrid(np.arange(y),np.arange(x))

        subplotCnt = 1
        #fig = plt.figure()
        #for maxIter in (1,5,15,30,50,100):
        for kk in (1,):

            # start iterations
            for it in xrange(maxIter):

                # average of velocities around neighbourhood 3x3
                Uavg =cv2.blur(U,(wsize,wsize))
                Vavg =cv2.blur(V,(wsize,wsize))

                # compute new velocities (vectorized form)
                U = Uavg - Ix*(Ix*Uavg + Iy*Vavg + It)/(regLambda**2 + Ix*Ix + Iy*Iy)
                V = Vavg - Iy*(Ix*Uavg + Iy*Vavg + It)/(regLambda**2 + Ix*Ix + Iy*Iy)

#            ax = fig.add_subplot(int(str(32) + str(subplotCnt)))
#            subplotCnt += 1
            ax = plt.gca() # axis handle
            ax.invert_yaxis() # invert vertica axis for proper plot over image

            # show arrows. Reduce/increase the scale to make arrow longer/shorter
            plt.quiver(xgrid[::10,::10],ygrid[::10,::10],U[::10,::10],-V[::10,::10],scale=4, scale_units='inches')

            # show image
            plt.imshow(current,cmap = plt.get_cmap('gray'))
            ax.set_xticks([])
            ax.set_yticks([])
            plt.xlabel('maxIter = '+str(maxIter))

            plt.pause(0.0001)
            plt.clf()
            prev = current # update frame
    #        print cnt/fps # print time in seconds
            cnt+=1
            if cv2.waitKey(20) & 0xFF == ord('q'):
                break
    video.release()



###### MAIN #######
def main():
    '''This executes the different methods used for this exercise'''

lucas_kanade('/Users/luiscamara/Documents/Vision_Artificial/TFM_Airbus/videos/Shakers/03_30Hz_10G__cut_1000_frames.avi')
#horn_schunck('/Users/luiscamara/Documents/Vision_Artificial/Vision_Dinamica/Practicas/Practica_flujo/rulo.mov')

if __name__ == "__main__":
    main()
