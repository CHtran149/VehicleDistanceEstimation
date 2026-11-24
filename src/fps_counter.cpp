#include "fps_counter.hpp"

void FPSCounter::update()
{
    frame_count_++;

    auto now =
        std::chrono::steady_clock::now();

    double elapsed =
        std::chrono::duration<double>(
            now - last_time_
        ).count();

    if(elapsed >= 1.0)
    {
        fps_ =
            static_cast<double>(
                frame_count_
            ) / elapsed;

        frame_count_ = 0;

        last_time_ = now;
    }
}

double FPSCounter::getFPS() const
{
    return fps_;
}