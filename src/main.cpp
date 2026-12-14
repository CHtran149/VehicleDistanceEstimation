#include "camera.hpp"
#include "frame_queue.hpp"
#include "detection.hpp"
#include "detection_queue.hpp"
#include "yolo_worker.hpp"

#include <opencv2/opencv.hpp>

#include <iostream>
#include <iomanip>
#include <atomic>
#include <csignal>
#include <chrono>
#include <sstream>

std::atomic<bool> g_running(true);

void signalHandler(int)
{
    g_running = false;
}

std::string getClassName(int class_id)
{
    switch(class_id)
    {
    case 2: return "car";
    case 3: return "motorcycle";
    case 5: return "bus";
    case 7: return "truck";
    default: return "unknown";
    }
}

std::string getWarningLevel(float distance)
{
    if(distance < 5.0f)
        return "DANGER";

    if(distance < 10.0f)
        return "WARNING";

    return "SAFE";
}

cv::Scalar getStatusColor(float distance)
{
    if(distance < 5.0f)
        return cv::Scalar(0,0,255);

    if(distance < 10.0f)
        return cv::Scalar(0,255,255);

    return cv::Scalar(0,255,0);
}

void drawOverlay(
    cv::Mat& frame,
    const DetectionResult& result,
    float fps)
{
    // System title
    cv::putText(
        frame,
        "YOLOv8 + MiDaS Vehicle Distance Estimation",
        cv::Point(20, 40),
        cv::FONT_HERSHEY_SIMPLEX,
        0.8,
        cv::Scalar(255,255,255),
        2
    );

    // FPS
    std::stringstream fps_ss;

    fps_ss
        << "FPS: "
        << std::fixed
        << std::setprecision(1)
        << fps;

    cv::putText(
        frame,
        fps_ss.str(),
        cv::Point(20, 80),
        cv::FONT_HERSHEY_SIMPLEX,
        0.8,
        cv::Scalar(0,255,0),
        2
    );

    // Detections
    for(const auto& det : result.detections)
    {
        cv::Scalar color =
            getStatusColor(det.distance_m);

        cv::rectangle(
            frame,
            det.bbox,
            color,
            2
        );

        std::stringstream top_text;

        top_text
            << getClassName(det.class_id)
            << " "
            << std::fixed
            << std::setprecision(1)
            << det.distance_m
            << "m";

        cv::putText(
            frame,
            top_text.str(),
            cv::Point(
                det.bbox.x,
                std::max(30,
                         det.bbox.y - 10)
            ),
            cv::FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2
        );

        std::stringstream bottom_text;

        bottom_text
            << getWarningLevel(
                   det.distance_m
               )
            << "  Conf:"
            << std::fixed
            << std::setprecision(2)
            << det.confidence;

        cv::putText(
            frame,
            bottom_text.str(),
            cv::Point(
                det.bbox.x,
                det.bbox.y +
                det.bbox.height +
                25
            ),
            cv::FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2
        );

        std::stringstream depth_text;

        depth_text
            << "Depth:"
            << std::fixed
            << std::setprecision(1)
            << det.depth;

        cv::putText(
            frame,
            depth_text.str(),
            cv::Point(
                det.bbox.x,
                det.bbox.y +
                det.bbox.height +
                50
            ),
            cv::FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2
        );
    }
}


int main()
{
    signal(SIGINT, signalHandler);

    FrameQueue frame_queue(5);
    DetectionQueue detection_queue(5);

    Camera camera(frame_queue);

    YOLOWorker yolo_worker(
        frame_queue,
        detection_queue
    );

    if(!camera.initialize())
    {
        std::cerr
            << "Camera initialize failed"
            << std::endl;

        return -1;
    }

    if(!camera.start())
    {
        std::cerr
            << "Camera start failed"
            << std::endl;

        return -1;
    }

    yolo_worker.start();

    bool writer_initialized = false;

    cv::VideoWriter writer;

    auto prev =
        std::chrono::steady_clock::now();

    while(g_running)
    {
        DetectionResult result =
            detection_queue.pop();

        if(
            !g_running &&
            result.frame.empty())
        {
            break;
        }

        if(result.frame.empty())
        {
            continue;
        }

        auto now =
            std::chrono::steady_clock::now();

        float fps =
            1000.0f /
            std::chrono::duration<float,
            std::milli>(
                now - prev
            ).count();

        prev = now;

        cv::Mat display =
            result.frame.clone();

        drawOverlay(
            display,
            result,
            fps
        );

        if(!writer_initialized)
        {
            writer.open(
                "distance_demo.mp4",
                cv::VideoWriter::fourcc(
                    'm','p','4','v'
                ),
                20.0,
                display.size()
            );

            if(!writer.isOpened())
            {
                std::cerr
                    << "Cannot create output video"
                    << std::endl;

                return -1;
            }

            writer_initialized = true;
        }

        writer.write(display);

        cv::imshow(
            "Vehicle Distance Estimation",
            display
        );

        if(cv::waitKey(1) == 27)
        {
            break;
        }
    }

    camera.stop();

    frame_queue.stop();

    detection_queue.stop();

    yolo_worker.stop();

    writer.release();

    cv::destroyAllWindows();

    std::cout
        << "\nSaved video: distance_demo.mp4"
        << std::endl;

    return 0;
}