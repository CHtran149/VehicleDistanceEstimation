#pragma once

#include <chrono>
#include <cstdint>

class FPSCounter
{
public:

    void update();

    double getFPS() const;

private:

    std::chrono::steady_clock::time_point
        last_time_ =
        std::chrono::steady_clock::now();

    uint64_t frame_count_ = 0;

    double fps_ = 0.0;
};