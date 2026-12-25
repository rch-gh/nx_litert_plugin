// Copyright 2019-present Network Optix, Inc. Licensed under MPL 2.0: www.mozilla.org/MPL/2.0/

#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include <nx/sdk/helpers/log_utils.h>

#include "config.h"
#include "detection.h"
#include "frame.h"
#include "network.h"

namespace nx::vms_server_plugins::analytics::nx_litert_plugin {

class ObjectDetector: public Network
{
public:
    ObjectDetector(
        std::filesystem::path modelDir,
        nx::sdk::LogUtils logUtils,
        const std::shared_ptr<const Config>& config);

    virtual std::string modelName() const override;
    virtual std::string purpose() const override { return "object detection"; }

    struct RunStats
    {
        bool preprocessed = false;
        bool inferred = false;
        bool postprocessed = false;
        bool backpressureSkipped = false;
        bool cropped = false;
        int64_t preprocessUs = 0;
        int64_t inferUs = 0;
        int64_t postprocessUs = 0;
    };

    struct YoloCandidate
    {
        int classId = -1;
        Rect box;
        float score = 0.0F;
    };

    DetectionList run(
        const Frame& frame,
        RunStats* outStats = nullptr,
        const std::optional<NormalizedCropRoi>& cropRoi = std::nullopt,
        int priority = 0);

protected:
    virtual std::filesystem::path resolveModelPath() const override;
    virtual void onModelLoaded() override;

private:
    struct YoloScratch
    {
        std::vector<int8_t> bestRawI8;
        std::vector<uint8_t> bestRawU8;
        std::vector<int8_t> bestCls;
        std::vector<YoloCandidate> candidates;
        std::vector<uint8_t> suppressed;
        std::vector<int> enabledClasses;
    };

    DetectionList runImpl(
        const Frame& frame,
        RunStats* outStats,
        const std::optional<NormalizedCropRoi>& cropRoi,
        int priority);
    void preprocessFrame(
        const Frame& frame,
        tflite::Interpreter* interpreter,
        const std::optional<NormalizedCropRoi>& cropRoi);
    DetectionList postprocessSsd(int64_t timestampUs, const tflite::Interpreter* interpreter) const;
    DetectionList postprocessYolov8(int64_t timestampUs, const tflite::Interpreter* interpreter) const;
    DetectionList postprocessYolo26(int64_t timestampUs, const tflite::Interpreter* interpreter) const;

private:
    int m_networkInputHeight = 0;
    int m_networkInputWidth = 0;
    int m_networkInputChannels = 3;
    bool m_inputIsNchw = false;
    TfLiteType m_inputType = kTfLiteUInt8;
    bool m_int8FastXor = false;
    std::array<int8_t, 256> m_int8Lut{};
    NormalizedCropRoi m_activeCrop;
    float m_letterboxPadX = 0.0F;
    float m_letterboxPadY = 0.0F;

    std::vector<uint8_t> m_workY;
    std::vector<uint8_t> m_workU;
    std::vector<uint8_t> m_workV;
    std::vector<uint8_t> m_resizedRgb;
    mutable YoloScratch m_yoloScratch;
};

std::optional<std::string> findMatchingModelFilename(
    const std::filesystem::path& modelDir,
    ModelType modelType,
    Accelerator accelerator);

const std::string kPersonObjectType = "nx.base.Person";
const std::string kVehicleObjectType = "nx.base.Vehicle";
const std::string kAnimalObjectType = "nx.base.Animal";
const std::string kObjectObjectType = "nx.litert.Object";

} // namespace nx::vms_server_plugins::analytics::nx_litert_plugin
