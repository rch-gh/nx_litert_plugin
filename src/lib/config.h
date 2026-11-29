// Copyright 2019-present Network Optix, Inc. Licensed under MPL 2.0: www.mozilla.org/MPL/2.0/

#pragma once

#include <chrono>
#include <string>
#include <vector>

#include "geometry.h"

namespace nx::vms_server_plugins::analytics::nx_litert_plugin {

using namespace std::chrono_literals;

enum class ModelType
{
    ssdMobiledet,
    yolov8,
    yolo26n,
};

enum class Accelerator
{
    cpu,
    edgetpu,
};

struct Config
{
    struct Default
    {
        static constexpr float kMinDetectionConfidence = 0.50F;
        static constexpr int kThreadCount = 0; //< Zero means using all logical CPU cores.
        static constexpr int kDetectionFrequencyFps = 5;
        static constexpr float kMinMotionPercentage = 1.0F;
        static constexpr float kMaxMotionPercentage = 80.0F;
        static constexpr std::chrono::seconds kMinIntervalBetweenTracks = 5s;
        static constexpr ModelType kModelType = ModelType::ssdMobiledet;
        static constexpr Accelerator kAccelerator = Accelerator::cpu;
        static constexpr const char* kEdgeTpuPerformance = "Max";
    };

    float minDetectionConfidence = Default::kMinDetectionConfidence;
    int threadCount = Default::kThreadCount;
    int maxInferenceFps = Default::kDetectionFrequencyFps;
    float minMotionPercentage = Default::kMinMotionPercentage;
    float maxMotionPercentage = Default::kMaxMotionPercentage;
    bool detectOnlyInRois = false;
    std::chrono::seconds minIntervalBetweenTracks = Default::kMinIntervalBetweenTracks;
    ModelType modelType = Default::kModelType;
    Accelerator accelerator = Default::kAccelerator;
    std::string edgetpuPerformance = Default::kEdgeTpuPerformance;
    std::string modelFile;
    float fps = 0;
    RoiLineList lines;
    RoiAreaList areas;

    inline int minFrameCountIntervalBetweenTracks() const
    {
        return (int) (fps * minIntervalBetweenTracks.count());
    }
};

} // namespace nx::vms_server_plugins::analytics::nx_litert_plugin
