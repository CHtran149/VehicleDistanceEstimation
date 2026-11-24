#include "yolo_detector.hpp"
#include "depth_estimator.hpp"
#include "distance_estimator.hpp"

#include <opencv2/opencv.hpp>

#include <filesystem>
#include <vector>
#include <string>

#include <chrono>
#include <iostream>

namespace fs = std::filesystem;

int main()
{
    const std::string image_dir =
        "../images";

    const std::string yolo_model =
        "../models/yolov8n.onnx";

    const std::string midas_model =
        "../models/midas_v21_small_256_int8.onnx";

    YOLODetector detector;

    if(
        !detector.initialize(
            yolo_model
        )
    )
    {
        std::cerr
            << "Failed to initialize YOLO"
            << std::endl;

        return -1;
    }

    DepthEstimator depth_estimator;

    if(
        !depth_estimator.initialize(
            midas_model
        )
    )
    {
        std::cerr
            << "Failed to initialize MiDaS"
            << std::endl;

        return -1;
    }

    DistanceEstimator
        distance_estimator;

    std::vector<std::string>
        image_paths;

    for(
        const auto& entry :
        fs::directory_iterator(
            image_dir
        )
    )
    {
        if(
            entry.path().extension()
            ==
            ".jpg"
        )
        {
            image_paths.push_back(
                entry.path().string()
            );
        }
    }

    if(image_paths.empty())
    {
        std::cerr
            << "No images found"
            << std::endl;

        return -1;
    }

    std::vector<cv::Mat>
        images;

    images.reserve(
        image_paths.size()
    );

    for(
        const auto& path :
        image_paths
    )
    {
        cv::Mat image =
            cv::imread(path);

        if(image.empty())
        {
            continue;
        }

        images.push_back(
            image
        );
    }

    if(images.empty())
    {
        std::cerr
            << "Failed to load images"
            << std::endl;

        return -1;
    }

    std::cout
        << "Images loaded: "
        << images.size()
        << std::endl;

    /*
     * Warmup
     */
    detector.detect(
        images[0]
    );

    depth_estimator.estimate(
        images[0]
    );

    constexpr int NUM_LOOPS =
        10;

    uint64_t total_frames =
        0;

    double total_yolo_ms =
        0.0;

    double total_midas_ms =
        0.0;

    double total_fusion_ms =
        0.0;

    auto benchmark_start =
        std::chrono::steady_clock::now();

    for(
        int loop = 0;
        loop < NUM_LOOPS;
        ++loop
    )
    {
        for(
            const auto& image :
            images
        )
        {
            auto yolo_start =
                std::chrono::steady_clock::now();

            auto detections =
                detector.detect(
                    image
                );

            auto yolo_end =
                std::chrono::steady_clock::now();

            total_yolo_ms +=
                std::chrono::duration<double,
                                      std::milli>(
                    yolo_end -
                    yolo_start
                ).count();

            auto midas_start =
                std::chrono::steady_clock::now();

            cv::Mat depth_map =
                depth_estimator.estimate(
                    image
                );

            auto midas_end =
                std::chrono::steady_clock::now();

            total_midas_ms +=
                std::chrono::duration<double,
                                      std::milli>(
                    midas_end -
                    midas_start
                ).count();

            auto fusion_start =
                std::chrono::steady_clock::now();

            const float scale_x =
                static_cast<float>(
                    depth_map.cols
                ) / image.cols;

            const float scale_y =
                static_cast<float>(
                    depth_map.rows
                ) / image.rows;

            for(auto& det : detections)
            {
                cv::Rect depth_bbox(
                    static_cast<int>(
                        det.bbox.x *
                        scale_x
                    ),

                    static_cast<int>(
                        det.bbox.y *
                        scale_y
                    ),

                    static_cast<int>(
                        det.bbox.width *
                        scale_x
                    ),

                    static_cast<int>(
                        det.bbox.height *
                        scale_y
                    )
                );

                det.depth =
                    depth_estimator
                    .estimateDepth(
                        depth_map,
                        depth_bbox
                    );

                det.distance_m =
                    distance_estimator
                    .estimate(
                        det.depth
                    );
            }

            auto fusion_end =
                std::chrono::steady_clock::now();

            total_fusion_ms +=
                std::chrono::duration<double,
                                      std::milli>(
                    fusion_end -
                    fusion_start
                ).count();

            total_frames++;
        }
    }

    auto benchmark_end =
        std::chrono::steady_clock::now();

    double elapsed_sec =
        std::chrono::duration<double>(
            benchmark_end -
            benchmark_start
        ).count();

    double fps =
        static_cast<double>(
            total_frames
        ) /
        elapsed_sec;

    std::cout
        << "\n========== FPS BENCHMARK =========="
        << std::endl;

    std::cout
        << "Images: "
        << images.size()
        << std::endl;

    std::cout
        << "Loops: "
        << NUM_LOOPS
        << std::endl;

    std::cout
        << "Total frames: "
        << total_frames
        << std::endl;

    std::cout
        << "Elapsed time: "
        << elapsed_sec
        << " s"
        << std::endl;

    std::cout
        << "FPS: "
        << fps
        << std::endl;

    std::cout
        << "\n========== AVERAGE LATENCY =========="
        << std::endl;

    std::cout
        << "YOLO: "
        << total_yolo_ms /
               total_frames
        << " ms/frame"
        << std::endl;

    std::cout
        << "MiDaS: "
        << total_midas_ms /
               total_frames
        << " ms/frame"
        << std::endl;

    std::cout
        << "Fusion: "
        << total_fusion_ms /
               total_frames
        << " ms/frame"
        << std::endl;

    std::cout
        << "Total: "
        << (
               total_yolo_ms +
               total_midas_ms +
               total_fusion_ms
           ) /
               total_frames
        << " ms/frame"
        << std::endl;

    return 0;
}