from  PyQt4 import QtGui   # Import the PyQt4 module we'll need
import sys  # We need sys so that we can pass argv to QApplication
import interface  # This file holds our MainWindow and all design related things
from PyQt4.QtCore import  QPoint, QRect, QSize, Qt
# it also keeps events etc that we defined in Qt Designer
import os  # For listing directory methods
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.backends.backend_qt4agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qt4agg import NavigationToolbar2QT as NavigationToolbar
import random
import cv2
from scipy import signal

import analysis

# overide mouse events methods for the graphicsView widget
class MyGraphicsView(QtGui.QGraphicsView):

    def __init__(self, parent):
        QtGui.QGraphicsView.__init__(self, parent)
        self.setMouseTracking(True)
        self.rubberBand = QtGui.QRubberBand(QtGui.QRubberBand.Rectangle, self)
        self.origin =  QPoint()

    def mousePressEvent(self, event):
        self.setMouseTracking(True)
        print ('mousePressEvent: pos {}'.format(event.pos()))

        if event.button() == Qt.LeftButton:
            self.origin = QPoint(event.pos())
            self.rubberBand.setGeometry(QRect(self.origin, QSize()))
            self.rubberBand.show()
            self.tl = (self.origin.x(), self.origin.y())
        #print('mousePressEvent: pos {}'.format(event.pos()))

    def mouseMoveEvent(self, event):
        self.rubberBand.setGeometry(QRect(self.origin, event.pos()).normalized())
        #print('mouseMoveEvent: pos {}'.format(event.pos()))

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.rubberBand.hide()
            #print "releasing"
            self.br = (QPoint(event.pos()).x(), QPoint(event.pos()).y())

            # force it to be a square of side = width selected
            self.br = (QPoint(event.pos()).x(), self.tl[1] + (self.br[0]-self.tl[0]))
            #self.br = (QPoint(event.pos()).x(), QPoint(event.pos()).y())

            frame0 = cv2.imread('./frame0.png')
            print self.rubberBand
            cv2.rectangle(frame0, (self.rubberBand.geometry().x(),
                                   self.rubberBand.geometry().y()),
                          (self.rubberBand.geometry().x() + self.rubberBand.geometry().size().width(),
                          #self.rubberBand.geometry().y() + self.rubberBand.geometry().size().height()), # select a square of side = width
                          self.rubberBand.geometry().y() + self.rubberBand.geometry().size().width()),  # select a square of side = width
                          (255, 0, 0), 2)
            cv2.imwrite('./framebb.png', frame0)
            self.scene = QtGui.QGraphicsScene(self)  # create scene
            pic = QtGui.QPixmap('./framebb.png')  # load picture
            self.scene.addPixmap(pic)  # add picure to scene
            self.setScene(self.scene)  # set scene in graphicsView
            self.gv_width = int(str(self.geometry().width()))
            self.gv_height = int(str(self.geometry().height()))




class Interface(QtGui.QMainWindow, interface.Ui_MainWindow):
    def __init__(self):
        # Explaining super is out of the scope of this article
        # So please google it if you're not familar with it
        # Simple reason why we use it here is that it allows us to
        # access variables, methods etc in the design.py file
        super(self.__class__, self).__init__()
        self.setupUi(self)  # This is defined in design.py file automatically
        self.move(50,50)
        QtGui.QToolTip.setFont(QtGui.QFont('SansSerif', 10))

        # override graphicsView
        self.graphicsView = MyGraphicsView(self)

        self.graphicsView.setObjectName("graphicsView")
        self.picvl.addWidget(self.graphicsView)

        # connect buttons
        self.btnBrowse.clicked.connect(self.browse_file)  # When the button is pressed execute browse_folder function
        self.btnBrowse.setToolTip('Select a video file')

        self.btnSpectrogram.clicked.connect(self.get_spectrogram)
        self.btnSpectrogram.setToolTip('Calculate Freq. content, etc. on selected ROI')

        self.btnColorMap.clicked.connect(self.get_color_map)
        self.btnColorMap.setToolTip('Calculate color map on selected ROI')

        self.lineEditMinFreq.setText("1370")
        self.lineEditMaxFreq.setText("1380")
        self.lineEditRes.setText("16")
        self.lineEditFs.setText("3000")

        self.switch = False
        self.switch2 = False


    # load video file and show first frame
    def browse_file(self):
        self.fileName =QtGui.QFileDialog.getOpenFileName\
                (self
                 ,"Open video file"
                 ,'/Users/luiscamara/Documents/Vision_Artificial/TFM_Airbus/videos/'
                 , "Video-files (*.avi)")
        self.get_frame0()
        self.scene = QtGui.QGraphicsScene(self) # create scene
        pic = QtGui.QPixmap('./frame0.png')           # load picture
        self.scene.addPixmap(pic)               # add picure to scene
        self.graphicsView.setScene(self.scene)  # set scene in graphicsView
        self.gv_width = int(str(self.graphicsView.geometry().width()))
        self.gv_height = int(str(self.graphicsView.geometry().height()))



    # get first frame of selected video for display and ROI selection
    def get_frame0(self):
        print self.fileName
        cap0 = cv2.VideoCapture(str(self.fileName))
        ret0, self.frame0 = cap0.read()
        self.pic_width = self.frame0.shape[1]
        self.pic_height = self.frame0.shape[0]
        cv2.imwrite('./frame0.png', self.frame0)
        self.graphicsView.resize(self.pic_width, self.pic_height)


    def get_spectrogram(self):

        if self.rBtnVertical.isChecked() == True:
            d = True
        else:
            d = False
        self.graphicsView.resize(self.pic_width, self.pic_height)
        #print self.gv_width,self.gv_height, self.pic_width, self.pic_height
        print self.graphicsView.geometry()

        # correct top eft and bottom right
        self.corr_wh()

        self.statusBar().showMessage('Analyzing  ' + str(self.corr_tl) + ','+ str(self.corr_br))
        #self.statusBar().showMessage('Analyzing  ' + str((self.graphicsView.tl[0], self.graphicsView.tl[1]))
        #                             + ','+ str((self.graphicsView.br[0], self.graphicsView.br[1])))

        # when called with last parameter = 1 we are computing the spectrogram
        #
        frq, d, abs_Y = analysis.run_analysis(str(self.fileName),
                                              self.corr_tl,
                                              self.corr_br,
                                              d,
                                              int(self.lineEditFs.text()),
                                              1,
                                              0,
                                              0)

        #frq, y, abs_Y = analysis.run_analysis(str(self.fileName), (self.graphicsView.tl[0], self.graphicsView.tl[1])
        #                                     , (self.graphicsView.br[0], self.graphicsView.br[1])
        #                                      , 1)


        f, t, Sxx = signal.spectrogram(d, 2000, nperseg=64, noverlap=32, nfft=1024)

        fig = Figure(facecolor='white')
        ax1f1 = fig.add_subplot(111)
        ax1f1.plot(d)
        ax1f1.set_title('Displacement/pixels vs. Frame No.')

        if self.switch == True:
            self.rmmpl()
        self.addmpl(fig)

        fig2 = Figure(facecolor='white')
        ax1f2 = fig2.add_subplot(111)
        ax1f2.set_title('|FFT| vs. Frequency/Hz')

        if self.switch == True:
            self.rmmpl2()
        ax1f2.plot(frq, abs_Y)
#        ax1f2.plot(frq, np.log10(abs_Y))

        self.addmpl2(fig2)

        fig3 = Figure(facecolor='white')
        ax1f3 = fig3.add_subplot(111)
        ax1f3.set_title('Frequency/Hz vs. Time/s vs. |FFT|')
        if self.switch == True:
            self.rmmpl3()
        ax1f3.pcolormesh(t, f, Sxx)
        self.addmpl3(fig3)

        self.statusBar().showMessage('Ready')

        # switch on if plots have been created at least once
        self.switch = True

    def get_color_map(self):

        if self.rBtnVertical.isChecked() == True:
            d = True
        else:
            d = False



        self.graphicsView.resize(self.pic_width, self.pic_height)
        # print self.gv_width,self.gv_height, self.pic_width, self.pic_height
        print self.graphicsView.geometry()

        # correct top eft and bottom right
        self.corr_wh()

        self.statusBar().showMessage('Analyzing  ' + str(self.corr_tl) + ',' + str(self.corr_br))
        # self.statusBar().showMessage('Analyzing  ' + str((self.graphicsView.tl[0], self.graphicsView.tl[1]))
        #                             + ','+ str((self.graphicsView.br[0], self.graphicsView.br[1])))

        # when called with last parameter = 1 we are computing the spectrogram
        #
        imatrix, imatrix2 = analysis.run_analysis(str(self.fileName),
                                              self.corr_tl,
                                              self.corr_br,
                                              d,
                                              int(self.lineEditFs.text()),
                                              int(self.lineEditRes.text()),
                                              int(self.lineEditMinFreq.text()),
                                              int(self.lineEditMaxFreq.text()) )

        fig = plt.figure()
        fig.clf()
        ax = fig.add_subplot(1, 1, 1)
        cax = ax.imshow(imatrix2, cmap=plt.get_cmap("hot"), interpolation='nearest')
        fig.colorbar(cax)
        #plt.colorbar()
        if self.switch2 == True:
            self.rmmap()
        self.addmap(fig)

        fig = plt.figure()
        fig.clf()
        ax = fig.add_subplot(1, 1, 1)
        cax = ax.imshow(imatrix, cmap=plt.get_cmap("hot"), interpolation='nearest')
        fig.colorbar(cax)
        if self.switch2 == True:
            self.rmfreq()
        self.addfreq(fig)

        self.switch2 = True

        self.statusBar().showMessage('Ready')

    # add plots
    def addmpl(self, fig):
        self.canvas = FigureCanvas(fig)
        self.mplvl.addWidget(self.canvas)
        self.canvas.draw()
        self.toolbar = NavigationToolbar(self.canvas, self.mplwindow, coordinates=True)
        self.toolbar.setFixedSize(400, 20)
        self.mplvl.addWidget(self.toolbar)
    def addmpl2(self, fig):
        self.canvas2 = FigureCanvas(fig)
        self.mplvl2.addWidget(self.canvas2)
        self.canvas2.draw()
        self.toolbar2 = NavigationToolbar(self.canvas2, self.mplwindow2, coordinates=True)
        self.toolbar2.setFixedSize(400, 20)
        self.mplvl2.addWidget(self.toolbar2)
    def addmpl3(self, fig):
        self.canvas3 = FigureCanvas(fig)
        self.mplvl3.addWidget(self.canvas3)
        self.canvas3.draw()
        self.toolbar3 = NavigationToolbar(self.canvas3, self.mplwindow3, coordinates=True)
        self.toolbar3.setFixedSize(400, 20)
        self.mplvl3.addWidget(self.toolbar3)

    def addmap(self, fig):
        self.canvasmap = FigureCanvas(fig)
        self.mapvl.addWidget(self.canvasmap)
        self.canvasmap.draw()
        self.toolbarmap = NavigationToolbar(self.canvasmap, self.mapwindow, coordinates=True)
        self.toolbarmap.setFixedSize(400, 20)
        self.mapvl.addWidget(self.toolbarmap)

    def addfreq(self, fig):
        self.canvasfreq = FigureCanvas(fig)
        self.freqvl.addWidget(self.canvasfreq)
        self.canvasfreq.draw()
        self.toolbarfreq = NavigationToolbar(self.canvasfreq, self.freqwindow, coordinates=True)
        self.toolbarfreq.setFixedSize(400, 20)
        self.freqvl.addWidget(self.toolbarfreq)

    # remove plots
    def rmmpl(self,):
        if self.switch == False: # nothing to remove, so exit
            return
        self.mplvl.removeWidget(self.canvas)
        self.canvas.close()
        self.mplvl.removeWidget(self.toolbar)
        self.toolbar.close()
    def rmmpl2(self,):
        if self.switch == False: # nothing to remove, so exit
            return
        self.mplvl2.removeWidget(self.canvas2)
        self.canvas2.close()
        self.mplvl2.removeWidget(self.toolbar2)
        self.toolbar2.close()
    def rmmpl3(self,):
        if self.switch == False: # nothing to remove, so exit
            return
        self.mplvl3.removeWidget(self.canvas3)
        self.canvas3.close()
        self.mplvl3.removeWidget(self.toolbar3)
        self.toolbar3.close()

    def rmmap(self,):
        if self.switch2 == False: # nothing to remove, so exit
            return
        self.mapvl.removeWidget(self.canvasmap)
        self.canvasmap.close()
        self.mapvl.removeWidget(self.toolbarmap)
        self.toolbarmap.close()

    def rmfreq(self,):
        if self.switch2 == False: # nothing to remove, so exit
            return
        self.freqvl.removeWidget(self.canvasfreq)
        self.canvasfreq.close()
        self.freqvl.removeWidget(self.toolbarfreq)
        self.toolbarfreq.close()

    def corr_wh(self):
        # correct if necessary differences between graphicView and diplayed frame
        # so that the correct tl and br are sent to the analysis function
        if self.pic_width >= self.gv_width:
            w_corr = 0
        else:
            w_corr = int(abs(self.gv_width - self.pic_width) / 2.)

        if self.pic_height >= self.gv_height:
            h_corr = 0
        else:
            h_corr = int(abs(self.gv_height - self.pic_height) / 2.)

        self.corr_tl = (self.graphicsView.tl[0] - w_corr, self.graphicsView.tl[1] - h_corr)
        self.corr_br = (self.graphicsView.br[0] - w_corr, self.graphicsView.br[1] - h_corr)
        print self.gv_width,self.gv_height, self.pic_width, self.pic_height

    def create_pixmap(self):

        def color():
            r = random.randrange(0, 255)
            g = random.randrange(0, 255)
            b = random.randrange(0, 255)
            return QtGui.QColor(r, g, b)


        def point():
            return QPoint(random.randrange(0, 400), random.randrange(0, 300))

        pixmap = QtGui.QPixmap(400, 300)
        pixmap.fill(color())
        painter = QtGui.QPainter()
        painter.begin(pixmap)
        i = 0

        # while i < 1000:
        #     painter.setBrush(color())
        #     painter.drawPolygon(QtGui.QPolygon([point(), point(), point()]))
        #     i += 1


        painter.end()
        return pixmap

    # def browse_folder(self):
    #     #self.listWidget.clear() # In case there are any existing elements in the list
    #     directory = QtGui.QFileDialog.getExistingDirectory(self,
    #                                                        "Pick a folder")
    #     # execute getExistingDirectory dialog and set the directory variable to be equal
    #     # to the user selected directory
    #
    #     if directory: # if user didn't pick a directory don't continue
    #         for file_name in os.listdir(directory): # for all files, if any, in the directory
    #             self.listWidget.addItem(file_name)  # add file to the listWidget

def main():
    app = QtGui.QApplication(sys.argv)  # starts a Qt GUI event loop,  necessary prerequisite to running any Qt GUI
    form = Interface()  # We set the form to be our ExampleApp (design)
    form.show()  # Show the form
    sys.exit(app.exec_())  # and execute the app


if __name__ == '__main__':  # if we're running file directly and not importing it
    main()  # run the main function
