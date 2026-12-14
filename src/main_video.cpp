#include "frame_queue.hpp"
#include "detection_queue.hpp"
#include "yolo_worker.hpp"

#include <opencv2/opencv.hpp>

#include <iostream>
#include <iomanip>
#include <sstream>
#include <chrono>
#include <algorithm>
#include <cmath>
#include <string>

// =====================================================
// CONFIG
// =====================================================

const std::string INPUT_VIDEO =
    "/home/chien149/Videos/clips/clip_11.mp4";

const std::string OUTPUT_VIDEO =
    "/home/chien149/Videos/output_clip11_1p.mp4";

// Warning thresholds
constexpr float DANGER_DISTANCE = 5.0f;
constexpr float WARNING_DISTANCE = 10.0f;

// =====================================================
// VEHICLE CLASS
// =====================================================

bool isVehicle(int class_id)
{
    return class_id == 2 ||
           class_id == 3 ||
           class_id == 5 ||
           class_id == 7;
}

std::string getClassName(int class_id)
{
    switch(class_id)
    {
        case 2:
            return "Car";

        case 3:
            return "Motorcycle";

        case 5:
            return "Bus";

        case 7:
            return "Truck";

        default:
            return "Unknown";
    }
}

// =====================================================
// WARNING COLOR
// =====================================================

cv::Scalar getStatusColor(float distance)
{
    // DANGER - RED
    if(distance < DANGER_DISTANCE)
    {
        return cv::Scalar(0, 0, 255);
    }

    // WARNING - YELLOW
    if(distance < WARNING_DISTANCE)
    {
        return cv::Scalar(0, 255, 255);
    }

    // SAFE - GREEN
    return cv::Scalar(0, 255, 0);
}

// =====================================================
// DRAW SYSTEM INFORMATION
// =====================================================

void drawSystemInfo(
    cv::Mat& frame,
    float fps)
{
    // Header background
    cv::rectangle(
        frame,
        cv::Rect(
            0,
            0,
            std::min(360, frame.cols),
            std::min(75, frame.rows)
        ),
        cv::Scalar(25, 25, 25),
        cv::FILLED
    );

    // System title
    cv::putText(
        frame,
        "Vehicle Distance Estimation",
        cv::Point(12, 28),
        cv::FONT_HERSHEY_SIMPLEX,
        0.62,
        cv::Scalar(255, 255, 255),
        2,
        cv::LINE_AA
    );

    // FPS
    std::ostringstream fps_text;

    fps_text
        << "FPS: "
        << std::fixed
        << std::setprecision(1)
        << fps;

    cv::putText(
        frame,
        fps_text.str(),
        cv::Point(12, 58),
        cv::FONT_HERSHEY_SIMPLEX,
        0.55,
        cv::Scalar(0, 255, 0),
        2,
        cv::LINE_AA
    );
}

// =====================================================
// DRAW VEHICLE LABEL
// =====================================================

void drawVehicleLabel(
    cv::Mat& frame,
    const Detection& det,
    const cv::Scalar& color)
{
    std::ostringstream label;

    label
        << getClassName(det.class_id)
        << " | "
        << std::fixed
        << std::setprecision(1)
        << det.distance_m
        << " m";

    const std::string text = label.str();

    const double font_scale = 0.52;
    const int thickness = 1;
    const int padding = 5;

    int baseline = 0;

    cv::Size text_size =
        cv::getTextSize(
            text,
            cv::FONT_HERSHEY_SIMPLEX,
            font_scale,
            thickness,
            &baseline
        );

    const int label_width =
        text_size.width + padding * 2;

    const int label_height =
        text_size.height + baseline + padding * 2;

    // Clamp label position inside frame
    int x = std::clamp(
        det.bbox.x,
        0,
        std::max(0, frame.cols - label_width)
    );

    int y = det.bbox.y - label_height - 3;

    // If there is no space above bbox,
    // place label inside bbox
    if(y < 0)
    {
        y = det.bbox.y + 3;
    }

    y = std::clamp(
        y,
        0,
        std::max(0, frame.rows - label_height)
    );

    cv::Rect label_rect(
        x,
        y,
        std::min(label_width, frame.cols - x),
        std::min(label_height, frame.rows - y)
    );

    // Colored background
    cv::rectangle(
        frame,
        label_rect,
        color,
        cv::FILLED
    );

    // Choose text color for readability
    cv::Scalar text_color;

    if(det.distance_m < DANGER_DISTANCE)
    {
        text_color = cv::Scalar(255, 255, 255);
    }
    else
    {
        text_color = cv::Scalar(0, 0, 0);
    }

    cv::putText(
        frame,
        text,
        cv::Point(
            x + padding,
            y + padding + text_size.height
        ),
        cv::FONT_HERSHEY_SIMPLEX,
        font_scale,
        text_color,
        thickness,
        cv::LINE_AA
    );
}

// =====================================================
// DRAW DETECTIONS
// =====================================================

void drawOverlay(
    cv::Mat& frame,
    const DetectionResult& result,
    float fps)
{
    // Draw vehicle bounding boxes
    for(const auto& det : result.detections)
    {
        // Ignore non-vehicle classes
        if(!isVehicle(det.class_id))
        {
            continue;
        }

        // Ignore invalid distance values
        if(!std::isfinite(det.distance_m) ||
           det.distance_m <= 0.0f)
        {
            continue;
        }

        cv::Scalar color =
            getStatusColor(det.distance_m);

        // Keep bbox inside image
        cv::Rect image_rect(
            0,
            0,
            frame.cols,
            frame.rows
        );

        cv::Rect bbox =
            det.bbox & image_rect;

        if(bbox.empty())
        {
            continue;
        }

        // Bounding box
        cv::rectangle(
            frame,
            bbox,
            color,
            2,
            cv::LINE_AA
        );

        // One-line label
        Detection visible_det = det;
        visible_det.bbox = bbox;

        drawVehicleLabel(
            frame,
            visible_det,
            color
        );
    }

    // Draw header last so it remains readable
    drawSystemInfo(frame, fps);
}

// =====================================================
// MAIN
// =====================================================

int main()
{
    // -------------------------------------------------
    // OPEN INPUT VIDEO
    // -------------------------------------------------

    cv::VideoCapture cap(INPUT_VIDEO);

    if(!cap.isOpened())
    {
        std::cerr
            << "Cannot open video: "
            << INPUT_VIDEO
            << std::endl;

        return -1;
    }

    double video_fps =
        cap.get(cv::CAP_PROP_FPS);

    if(!std::isfinite(video_fps) ||
       video_fps <= 0.0)
    {
        video_fps = 20.0;
    }

    std::cout
        << "Input video : "
        << INPUT_VIDEO
        << std::endl;

    std::cout
        << "Output video: "
        << OUTPUT_VIDEO
        << std::endl;

    std::cout
        << "Video FPS   : "
        << video_fps
        << std::endl;

    // -------------------------------------------------
    // INITIALIZE QUEUES
    // -------------------------------------------------

    FrameQueue frame_queue(5);

    DetectionQueue detection_queue(5);

    // -------------------------------------------------
    // INITIALIZE YOLO + MIDAS WORKER
    // -------------------------------------------------

    YOLOWorker worker(
        frame_queue,
        detection_queue
    );

    worker.start();

    // -------------------------------------------------
    // VIDEO WRITER
    // -------------------------------------------------

    cv::VideoWriter writer;

    bool writer_initialized = false;
    bool writer_error = false;

    cv::Mat frame;

    int frame_count = 0;

    auto last_time =
        std::chrono::steady_clock::now();

    // -------------------------------------------------
    // VIDEO PROCESSING LOOP
    // -------------------------------------------------

    while(cap.read(frame))
    {
        if(frame.empty())
        {
            break;
        }

        // Push frame to inference queue
        frame_queue.push(frame);

        // Wait for YOLO + MiDaS result
        DetectionResult result =
            detection_queue.pop();

        if(result.frame.empty())
        {
            std::cerr
                << "Empty detection result"
                << std::endl;

            break;
        }

        // ---------------------------------------------
        // CALCULATE PROCESSING FPS
        // ---------------------------------------------

        auto now =
            std::chrono::steady_clock::now();

        double elapsed =
            std::chrono::duration<double>(
                now - last_time
            ).count();

        float fps = 0.0f;

        if(elapsed > 0.0)
        {
            fps = static_cast<float>(
                1.0 / elapsed
            );
        }

        last_time = now;

        // ---------------------------------------------
        // DRAW OVERLAY
        // ---------------------------------------------

        cv::Mat display =
            result.frame.clone();

        drawOverlay(
            display,
            result,
            fps
        );

        // ---------------------------------------------
        // INITIALIZE OUTPUT VIDEO
        // ---------------------------------------------

        if(!writer_initialized)
        {
            writer.open(
                OUTPUT_VIDEO,
                cv::VideoWriter::fourcc(
                    'm', 'p', '4', 'v'
                ),
                video_fps,
                display.size(),
                true
            );

            if(!writer.isOpened())
            {
                std::cerr
                    << "Failed to create output MP4"
                    << std::endl;

                writer_error = true;
                break;
            }

            writer_initialized = true;
        }

        // ---------------------------------------------
        // SAVE FRAME
        // ---------------------------------------------

        writer.write(display);

        frame_count++;

        // ---------------------------------------------
        // PROGRESS LOG
        // ---------------------------------------------

        if(frame_count % 20 == 0)
        {
            std::cout
                << "[Video] Processed "
                << frame_count
                << " frames | FPS: "
                << std::fixed
                << std::setprecision(2)
                << fps
                << std::endl;
        }
    }

    // -------------------------------------------------
    // CLEANUP
    // -------------------------------------------------

    cap.release();

    frame_queue.stop();

    worker.stop();

    detection_queue.stop();

    writer.release();

    // No imshow / waitKey / destroyAllWindows
    // Headless mode for Raspberry Pi SSH

    std::cout
        << "\n================================="
        << std::endl;

    std::cout
        << "Processed frames: "
        << frame_count
        << std::endl;

    if(writer_initialized)
    {
        std::cout
            << "Saved video: "
            << OUTPUT_VIDEO
            << std::endl;
    }
    else
    {
        std::cerr
            << "No output video was created"
            << std::endl;
    }

    std::cout
        << "================================="
        << std::endl;

    return writer_error ? -1 : 0;
}