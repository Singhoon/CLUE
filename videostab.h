#ifndef VIDEOSTAB_H
#define VIDEOSTAB_H

#include <opencv2/opencv.hpp>
#include <iostream>

using namespace cv;
using namespace std;

class VideoStab
{
public:
    VideoStab();
    int fd;
    double get_gyro_z(); // 자이로 Z축 읽기
    double get_gyro_y(); // 자이로 y축 읽기

    int k;
    Mat frame1, frame2;
    Mat smoothedMat, affine, smoothedFrame;

    double dx, dy, da, ds_x, ds_y;
    double scaleX, scaleY, thetha, transX, transY;
    double diff_scaleX, diff_scaleY, diff_transX, diff_transY, diff_thetha;
    double errscaleX, errscaleY, errthetha, errtransX, errtransY;
    double Q_scaleX, Q_scaleY, Q_thetha, Q_transX, Q_transY;
    double R_scaleX, R_scaleY, R_thetha, R_transX, R_transY;
    double sum_scaleX, sum_scaleY, sum_thetha, sum_transX, sum_transY;

    Mat stabilize(Mat frame_1, Mat frame_2);
    void Kalman_Filter(double *scaleX, double *scaleY, double *thetha, double *transX, double *transY);
};

#endif