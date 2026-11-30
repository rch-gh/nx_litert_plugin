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

    DetectionList run(const Frame& frame, bool* outBackpressureSkipped = nullptr);

protected:
    virtual std::filesystem::path resolveModelPath() const override;
    virtual void onModelLoaded() override;

private:
    DetectionList runImpl(const Frame& frame, bool* outBackpressureSkipped);
    void preprocessFrame(const Frame& frame, tflite::Interpreter* interpreter);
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

    std::vector<uint8_t> m_scaledY;
    std::vector<uint8_t> m_scaledU;
    std::vector<uint8_t> m_scaledV;
    std::vector<uint8_t> m_resizedRgb;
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
