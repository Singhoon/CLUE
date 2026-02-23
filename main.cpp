#include <opencv2/opencv.hpp>
#include "videostab.h"

int main()
{
    VideoStab stab;
    // 해상도를 다시 640x480으로 조정하여 속도 확보
    string pipe = "libcamerasrc ! video/x-raw, width=640, height=480, framerate=30/1 ! videoconvert ! video/x-raw, format=BGR ! appsink drop=True";
    VideoCapture cap(pipe, CAP_GSTREAMER);

    if (!cap.isOpened())
        return -1;

    Mat f1, f2;
    cap >> f1;
    VideoWriter out("stabilized_640.avi", VideoWriter::fourcc('X', 'V', 'I', 'D'), 30, f1.size());

    while (true)
    {
        cap >> f2;
        if (f2.empty())
            break;
        Mat smoothed = stab.stabilize(f1, f2);
        out.write(smoothed);
        if (waitKey(1) == 'q')
            break;
        f1 = f2.clone();
    }
    return 0;
}