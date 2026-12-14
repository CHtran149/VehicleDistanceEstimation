#pragma once

#include "frame_queue.hpp"

#include <opencv2/opencv.hpp>

#include <thread>
#include <atomic>
#include <string>

class VideoCamera
{
public:

    VideoCamera(
        FrameQueue& frame_queue,
        const std::string& video_path
    );

    ~VideoCamera();

    bool initialize();

    bool start();

    void stop();

private:

    void workerThread();

private:

    FrameQueue& frame_queue_;

    std::string video_path_;

    cv::VideoCapture cap_;

    std::thread worker_;

    std::atomic<bool> running_;
};