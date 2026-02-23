#include "videostab.h"
#include <cmath>
#include <fcntl.h>
#include <unistd.h>
#include <sys/ioctl.h>
#include <linux/i2c-dev.h>

// 파라미터 정의
#define Q1 0.004
#define R_STABLE 0.1 // 정지 시 강력한 보정
#define R_FAST 0.001 // 회전 시 즉각적인 추종

#define MPU_ADDR 0x68
#define PWR_MGMT_1 0x6B
#define GYRO_YOUT_H 0x45   // 위아래 회전(Pitch) 감지 레지스터
#define GYRO_ZOUT_H 0x47   // 좌우 회전(Yaw) 감지 레지스터
#define MOTION_LIMIT 50.0  // 640 해상도 기반 이동 한계치
#define ROTATION_LIMIT 0.5 // 약 28도 이상의 회전 시 리셋
#define test 1

VideoStab::VideoStab()
{
    smoothedMat.create(2, 3, CV_64F);
    k = 1;

    // I2C 1번 버스를 통해 MPU6050 연결
    fd = open("/dev/i2c-1", O_RDWR);
    if (fd >= 0)
    {
        ioctl(fd, I2C_SLAVE, MPU_ADDR);
        uint8_t buf[2] = {PWR_MGMT_1, 0};
        write(fd, buf, 2); // 센서 깨우기
    }

    // 칼만 필터 변수 초기화
    errscaleX = errscaleY = errthetha = errtransX = errtransY = 1;
    Q_scaleX = Q_scaleY = Q_thetha = Q_transX = Q_transY = Q1;
    R_scaleX = R_scaleY = R_thetha = R_transX = R_transY = R_STABLE;

    sum_scaleX = sum_scaleY = sum_thetha = sum_transX = sum_transY = 0;
    scaleX = scaleY = thetha = transX = transY = 0;
}

// Z축(좌우) 각속도 읽기
double VideoStab::get_gyro_z()
{
    if (fd < 0)
        return 0;
    uint8_t reg = GYRO_ZOUT_H;
    uint8_t buf[2];
    write(fd, &reg, 1);
    read(fd, buf, 2);
    return (double)((int16_t)(buf[0] << 8 | buf[1])) / 131.0;
}

// Y축(위아래) 각속도 읽기
double VideoStab::get_gyro_y()
{
    if (fd < 0)
        return 0;
    uint8_t reg = GYRO_YOUT_H;
    uint8_t buf[2];
    write(fd, &reg, 1);
    read(fd, buf, 2);
    return (double)((int16_t)(buf[0] << 8 | buf[1])) / 131.0;
}

Mat VideoStab::stabilize(Mat frame_1, Mat frame_2)
{
    Mat g1, g2;
    cvtColor(frame_1, g1, COLOR_BGR2GRAY);
    cvtColor(frame_2, g2, COLOR_BGR2GRAY);

    const int DYNAMIC_CROP = 68;
    int v_border = DYNAMIC_CROP * frame_1.rows / frame_1.cols;

    // 두 축의 자이로 데이터 동시 확보
    double gyro_z = get_gyro_z();
    double gyro_y = get_gyro_y();

    vector<Point2f> f1, f2, gf1, gf2;
    vector<uchar> status;
    vector<float> err;

    // 특징점 추출 및 추적 [cite: 13, 72]
    goodFeaturesToTrack(g1, f1, 200, 0.01, 30);
    if (f1.empty())
        return frame_1;
    calcOpticalFlowPyrLK(g1, g2, f1, f2, status, err);

    for (size_t i = 0; i < status.size(); i++)
    {
        if (status[i])
        {
            gf1.push_back(f1[i]);
            gf2.push_back(f2[i]);
        }
    }

    // 아핀 변환을 통한 모션 추정 [cite: 14, 67]
    Mat aff = (gf1.size() < 10) ? Mat::eye(2, 3, CV_64F) : estimateAffinePartial2D(gf1, gf2);
    if (aff.empty())
        aff = Mat::eye(2, 3, CV_64F);

    dx = aff.at<double>(0, 2);
    dy = aff.at<double>(1, 2);
    da = atan2(aff.at<double>(1, 0), aff.at<double>(0, 0));

    // 좌우 또는 위아래 중 하나라도 급격히 움직이면 보정 강도를 낮춰 추종성 확보
    R_thetha = R_transX = R_transY = (abs(gyro_z) > 10.0 || abs(gyro_y) > 10.0) ? R_FAST : R_STABLE;

    // 세이프 가드: 보정 한계를 넘어서면 필터 리셋 [cite: 53]
    if (abs(dx) > MOTION_LIMIT || abs(dy) > MOTION_LIMIT || abs(da) > ROTATION_LIMIT)
    {
        sum_transX = sum_transY = sum_thetha = scaleX = scaleY = thetha = transX = transY = 0;
        k = 1;
        aff = Mat::eye(2, 3, CV_64F);
    }

    sum_transX += dx;
    sum_transY += dy;
    sum_thetha += da;
    sum_scaleX += 1.0;
    sum_scaleY += 1.0;

    // 칼만 필터 적용 [cite: 15, 119]
    if (k == 1)
        k++;
    else
        Kalman_Filter(&scaleX, &scaleY, &thetha, &transX, &transY);

    diff_transX = transX - sum_transX;
    diff_transY = transY - sum_transY;
    diff_thetha = thetha - sum_thetha;

    // 보정 행렬 구성
    smoothedMat.at<double>(0, 0) = cos(da + diff_thetha);
    smoothedMat.at<double>(0, 1) = -sin(da + diff_thetha);
    smoothedMat.at<double>(1, 0) = sin(da + diff_thetha);
    smoothedMat.at<double>(1, 1) = cos(da + diff_thetha);
    smoothedMat.at<double>(0, 2) = dx + diff_transX;
    smoothedMat.at<double>(1, 2) = dy + diff_transY;

    // 이미지 워핑 및 크롭 [cite: 15, 75]
    warpAffine(frame_1, smoothedFrame, smoothedMat, frame_2.size());
    smoothedFrame = smoothedFrame(Range(v_border, smoothedFrame.rows - v_border),
                                  Range(DYNAMIC_CROP, smoothedFrame.cols - DYNAMIC_CROP));
    resize(smoothedFrame, smoothedFrame, frame_2.size());

    if (test)
    {
        Mat canvas = Mat::zeros(frame_2.rows, frame_2.cols * 2 + 10, frame_2.type());
        frame_1.copyTo(canvas(Range::all(), Range(0, frame_2.cols)));
        smoothedFrame.copyTo(canvas(Range::all(), Range(frame_2.cols + 10, frame_2.cols * 2 + 10)));
        imshow("640x480 Real-time Stabilization Result", canvas);
    }
    return smoothedFrame;
}

void VideoStab::Kalman_Filter(double *sx, double *sy, double *th, double *tx, double *ty)
{
    // 갱신된 R값을 사용하여 이득 계산 [cite: 142]
    double eth = errthetha + Q_thetha;
    double gth = eth / (eth + R_thetha);
    *th = thetha + gth * (sum_thetha - thetha);
    errthetha = (1 - gth) * eth;

    double etx = errtransX + Q_transX;
    double gtx = etx / (etx + R_transX);
    *tx = transX + gtx * (sum_transX - transX);
    errtransX = (1 - gtx) * etx;

    double ety = errtransY + Q_transY;
    double gty = ety / (ety + R_transY);
    *ty = transY + gty * (sum_transY - transY);
    errtransY = (1 - gty) * ety;
}