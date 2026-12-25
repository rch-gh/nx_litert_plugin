// Copyright 2019-present Network Optix, Inc. Licensed under MPL 2.0: www.mozilla.org/MPL/2.0/

#pragma once

#include <algorithm>
#include <chrono>
#include <string>
#include <vector>

#include "geometry.h"

namespace nx::vms_server_plugins::analytics::nx_litert_plugin {

using namespace std::chrono_literals;

enum class ModelType
{
    none,
    ssdliteMobiledet,
    ssdMobilenetV2,
    yolov8,
    yolov9,
    yolo26,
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
        static constexpr float kMinDetectionConfidence = 0.60F;
        static constexpr float kMinAnimalConfidence = 0.60F;
        static constexpr int kThreadCount = 0; //< Zero means using all logical CPU cores.
        static constexpr int kDetectionFrequencyFps = 5;
        static constexpr bool kAdaptiveFps = true;
        static constexpr float kMinMotionPercentage = 0.5F;
        static constexpr float kMaxMotionPercentage = 80.0F;
        static constexpr std::chrono::seconds kMinIntervalBetweenTracks = 5s;
        static constexpr ModelType kModelType = ModelType::none;
        static constexpr Accelerator kAccelerator = Accelerator::cpu;
        static constexpr const char* kEdgeTpuPerformance = "Max";
        static constexpr bool kDetectPerson = true;
        static constexpr bool kDetectVehicle = true;
        static constexpr bool kDetectAnimal = true;
        static constexpr bool kDetectObject = true;
        static constexpr float kMinObjectWidth = 0.01F;
        static constexpr float kMinObjectHeight = 0.01F;
        static constexpr float kMaxObjectWidth = 1.0F;
        static constexpr float kMaxObjectHeight = 1.0F;
        static constexpr bool kIgnoreStationaryObjects = false;
        static constexpr std::chrono::seconds kStationaryDuration = 10s;
        static constexpr float kBoxSmoothingFactor = 0.45F;
        static constexpr int kTelemetryIntervalSec = 60;
        static constexpr bool kInlineThumbnails = false;
    };

    float minDetectionConfidence = Default::kMinDetectionConfidence;
    int threadCount = Default::kThreadCount;
    int maxInferenceFps = Default::kDetectionFrequencyFps;
    bool adaptiveFps = Default::kAdaptiveFps;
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
    bool detectPerson = Default::kDetectPerson;
    bool detectVehicle = Default::kDetectVehicle;
    bool detectAnimal = Default::kDetectAnimal;
    bool detectObject = Default::kDetectObject;
    float minPersonConfidence = Default::kMinDetectionConfidence;
    float minVehicleConfidence = Default::kMinDetectionConfidence;
    float minAnimalConfidence = Default::kMinAnimalConfidence;
    float minObjectConfidence = Default::kMinDetectionConfidence;
    float minObjectWidth = Default::kMinObjectWidth;
    float minObjectHeight = Default::kMinObjectHeight;
    float maxObjectWidth = Default::kMaxObjectWidth;
    float maxObjectHeight = Default::kMaxObjectHeight;
    bool ignoreStationaryObjects = Default::kIgnoreStationaryObjects;
    std::chrono::seconds stationaryDuration = Default::kStationaryDuration;
    float boxSmoothingFactor = Default::kBoxSmoothingFactor;
    int telemetryIntervalSec = Default::kTelemetryIntervalSec;
    bool inlineThumbnails = Default::kInlineThumbnails;

    inline int minFrameCountIntervalBetweenTracks() const
    {
        return (int) (fps * minIntervalBetweenTracks.count());
    }

    inline float minEnabledConfidence() const
    {
        float minConf = 1.0F;
        if (detectPerson)
            minConf = std::min(minConf, minPersonConfidence);
        if (detectVehicle)
            minConf = std::min(minConf, minVehicleConfidence);
        if (detectAnimal)
            minConf = std::min(minConf, minAnimalConfidence);
        if (detectObject)
            minConf = std::min(minConf, minObjectConfidence);
        return minConf;
    }
};

} // namespace nx::vms_server_plugins::analytics::nx_litert_plugin
