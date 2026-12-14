#include "video_camera.hpp"

#include <iostream>

VideoCamera::VideoCamera(
    FrameQueue& frame_queue,
    const std::string& video_path
)
:
frame_queue_(frame_queue),
video_path_(video_path),
running_(false)
{
}

VideoCamera::~VideoCamera()
{
    stop();
}

bool VideoCamera::initialize()
{
    cap_.open(video_path_);

    if(!cap_.isOpened())
    {
        std::cerr
            << "Cannot open video: "
            << video_path_
            << std::endl;

        return false;
    }

    return true;
}

bool VideoCamera::start()
{
    running_ = true;

    worker_ =
        std::thread(
            &VideoCamera::workerThread,
            this
        );

    return true;
}

void VideoCamera::stop()
{
    running_ = false;

    if(worker_.joinable())
    {
        worker_.join();
    }

    cap_.release();
}

void VideoCamera::workerThread()
{
    cv::Mat frame;

    while(running_)
    {
        if(!cap_.read(frame))
        {
            break;
        }

        frame_queue_.push(
            frame.clone()
        );

        cv::waitKey(1);
    }

    running_ = false;
}