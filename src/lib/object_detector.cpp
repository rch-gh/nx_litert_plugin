// Copyright 2019-present Network Optix, Inc. Licensed under MPL 2.0: www.mozilla.org/MPL/2.0/

#include "object_detector.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <vector>

#include <libyuv.h>

#if defined(__ARM_NEON) || defined(__aarch64__)
    #include <arm_neon.h>
#endif

#define NX_PRINT_PREFIX (this->logUtils.printPrefix)
#include <nx/kit/debug.h>
#include <nx/sdk/helpers/log_utils.h>
#include <nx/sdk/helpers/uuid_helper.h>

#include "config.h"
#include "exceptions.h"
#include "inference_scheduler.h"
#include "nx_litert_plugin_ini.h"

namespace nx::vms_server_plugins::analytics::nx_litert_plugin {

using namespace nx::sdk;

namespace {

constexpr float kYoloNmsIouThreshold = 0.45F;

float readTensorFloat(const TfLiteTensor* tensor, int index)
{
    switch (tensor->type)
    {
        case kTfLiteFloat32:
            return tensor->data.f[index];
        case kTfLiteUInt8:
            return (static_cast<int>(tensor->data.uint8[index]) - tensor->params.zero_point)
                * tensor->params.scale;
        case kTfLiteInt8:
            return (static_cast<int>(tensor->data.int8[index]) - tensor->params.zero_point)
                * tensor->params.scale;
        default:
            throw InferenceError("Unsupported output tensor type.");
    }
}

int computeMinRawScore(const TfLiteTensor* tensor, float confidenceThreshold)
{
    if (tensor->params.scale <= 0.0F)
        return 0;
    return static_cast<int>(std::floor(confidenceThreshold / tensor->params.scale))
        + tensor->params.zero_point;
}

float computeIoU(const Rect& a, const Rect& b)
{
    const float x1 = std::max(a.min_corner().x(), b.min_corner().x());
    const float y1 = std::max(a.min_corner().y(), b.min_corner().y());
    const float x2 = std::min(a.max_corner().x(), b.max_corner().x());
    const float y2 = std::min(a.max_corner().y(), b.max_corner().y());
    const float interW = std::max(0.0F, x2 - x1);
    const float interH = std::max(0.0F, y2 - y1);
    const float interArea = interW * interH;
    const float areaA = std::max(0.0F, a.max_corner().x() - a.min_corner().x())
        * std::max(0.0F, a.max_corner().y() - a.min_corner().y());
    const float areaB = std::max(0.0F, b.max_corner().x() - b.min_corner().x())
        * std::max(0.0F, b.max_corner().y() - b.min_corner().y());
    const float unionArea = areaA + areaB - interArea;
    return unionArea > 0.0F ? (interArea / unionArea) : 0.0F;
}

constexpr float kByteTrackLowConfFloor = 0.20F;

float classConfidenceThreshold(const CocoClassInfo* info, const Config& config)
{
    if (!info)
        return -1.0F;

    const std::string_view typeId(info->objectTypeId);
    if (typeId == "nx.base.Person")
        return config.detectPerson ? config.minPersonConfidence : -1.0F;
    if (typeId == "nx.base.Vehicle")
        return config.detectVehicle ? config.minVehicleConfidence : -1.0F;
    if (typeId == "nx.base.Animal")
        return config.detectAnimal ? config.minAnimalConfidence : -1.0F;
    if (typeId == "nx.litert.Object")
        return config.detectObject ? config.minObjectConfidence : -1.0F;
    return -1.0F;
}

std::shared_ptr<Detection> makeCocoDetection(
    int classId,
    float xMin,
    float yMin,
    float xMax,
    float yMax,
    float confidence,
    int64_t timestampUs,
    const NormalizedCropRoi& activeCrop,
    float letterboxPadX,
    float letterboxPadY,
    const Config& config)
{
    const CocoClassInfo* info = findCocoClassInfo(classId);
    const float classThr = classConfidenceThreshold(info, config);
    if (classThr < 0.0F || confidence < std::min(classThr, kByteTrackLowConfFloor))
        return {};
    const bool isLowConf = (confidence < classThr);

    if (!std::isfinite(confidence) ||
        !std::isfinite(xMin) || !std::isfinite(yMin) ||
        !std::isfinite(xMax) || !std::isfinite(yMax))
    {
        return {};
    }

    // Undo letterbox padding (if applied) before mapping back to crop & full-frame coordinates.
    const float effW = std::max(1e-4F, 1.0F - 2.0F * letterboxPadX);
    const float effH = std::max(1e-4F, 1.0F - 2.0F * letterboxPadY);
    xMin = std::clamp((xMin - letterboxPadX) / effW, 0.0F, 1.0F);
    yMin = std::clamp((yMin - letterboxPadY) / effH, 0.0F, 1.0F);
    xMax = std::clamp((xMax - letterboxPadX) / effW, 0.0F, 1.0F);
    yMax = std::clamp((yMax - letterboxPadY) / effH, 0.0F, 1.0F);

    const float cropW = activeCrop.xMax - activeCrop.xMin;
    const float cropH = activeCrop.yMax - activeCrop.yMin;
    xMin = activeCrop.xMin + xMin * cropW;
    yMin = activeCrop.yMin + yMin * cropH;
    xMax = activeCrop.xMin + xMax * cropW;
    yMax = activeCrop.yMin + yMax * cropH;

    const float boxW = xMax - xMin;
    const float boxH = yMax - yMin;
    if (!(boxW > 0.0F && boxH > 0.0F))
        return {};

    if (boxW < config.minObjectWidth || boxH < config.minObjectHeight ||
        boxW > config.maxObjectWidth || boxH > config.maxObjectHeight)
    {
        return {};
    }

    auto det = std::make_shared<Detection>(Detection{
        /*boundingBox*/ Rect({xMin, yMin}, {xMax, yMax}),
        confidence,
        /*trackId*/ UuidHelper::randomUuid(),
        timestampUs,
        classId,
        info->objectTypeId,
        info->subType,
    });
    det->isLowConfidence = isLowConf;
    return det;
}

DetectionList postprocessYoloAnchorGrid(
    int64_t timestampUs,
    const tflite::Interpreter* interpreter,
    int inputWidth,
    int inputHeight,
    const NormalizedCropRoi& activeCrop,
    float letterboxPadX,
    float letterboxPadY,
    const Config& config,
    const char* modelLabel,
    std::vector<int8_t>& bestRawI8,
    std::vector<uint8_t>& bestRawU8,
    std::vector<int8_t>& bestCls,
    std::vector<ObjectDetector::YoloCandidate>& candidates,
    std::vector<uint8_t>& suppressed,
    std::vector<int>& enabledClasses)
{
    if (interpreter->outputs().empty())
        throw InferenceError(std::string(modelLabel) + " model has no output tensors.");

    const TfLiteTensor* outputTensor = interpreter->output_tensor(0);
    const TfLiteIntArray* dims = outputTensor ? outputTensor->dims : nullptr;
    if (!dims || dims->size != 3 || dims->data[1] <= 0 || dims->data[2] <= 0)
        throw InferenceError(std::string(modelLabel) + " expected non-empty 3D output tensor.");

    const int d1 = dims->data[1];
    const int d2 = dims->data[2];
    const bool channelsFirst = (d1 < d2); // [1, 84, 5376/8400] vs [1, 5376/8400, 84]
    const int numAttrs = channelsFirst ? d1 : d2;
    const int numBoxes = channelsFirst ? d2 : d1;
    if (numAttrs < 5)
        throw InferenceError(std::string(modelLabel) + " output tensor has too few attributes.");

    auto at = [&](int attr, int box) -> float {
        return readTensorFloat(outputTensor, channelsFirst ? (attr * numBoxes + box) : (box * numAttrs + attr));
    };

    bool isNormalized = true;
    for (int i = 0; i < std::min(numBoxes, 32); ++i)
    {
        if (at(2, i) > 2.0F || at(3, i) > 2.0F)
        {
            isNormalized = false;
            break;
        }
    }
    const float invW = isNormalized ? 1.0F : (1.0F / static_cast<float>(inputWidth));
    const float invH = isNormalized ? 1.0F : (1.0F / static_cast<float>(inputHeight));

    static constexpr int kSupportedCocoClassIds[] = {
        0, 1, 2, 3, 4, 5, 6, 7, 8,
        14, 15, 16, 17, 18, 19,
        24, 25, 26, 28, 39, 56, 57, 58, 60, 73
    };

    const int numClasses = numAttrs - 4;
    enabledClasses.clear();
    if (enabledClasses.capacity() < sizeof(kSupportedCocoClassIds) / sizeof(kSupportedCocoClassIds[0]))
        enabledClasses.reserve(sizeof(kSupportedCocoClassIds) / sizeof(kSupportedCocoClassIds[0]));
    for (int c : kSupportedCocoClassIds)
    {
        if (c >= numClasses)
            break;
        if (classConfidenceThreshold(findCocoClassInfo(c), config) >= 0.0F)
            enabledClasses.push_back(c);
    }
    if (enabledClasses.empty())
        return {};

    candidates.clear();
    if (candidates.capacity() < 64)
        candidates.reserve(64);
    const TfLiteType outType = outputTensor->type;
    const float minAnyConf = std::min(config.minEnabledConfidence(), kByteTrackLowConfFloor);
    const int minRawScore = computeMinRawScore(outputTensor, minAnyConf);

    if (channelsFirst && outType == kTfLiteInt8)
    {
        if (minRawScore >= 127)
            return {};
        const int8_t minRaw = static_cast<int8_t>(std::max(-128, minRawScore));
        bestRawI8.assign(static_cast<size_t>(numBoxes), minRaw);
        bestCls.assign(static_cast<size_t>(numBoxes), -1);

        for (int c : enabledClasses)
        {
            const int8_t* row = outputTensor->data.int8 + (4 + c) * numBoxes;
            int i = 0;
#if defined(__aarch64__)
            const int8x16_t vCls = vdupq_n_s8(static_cast<int8_t>(c));
            for (; i + 16 <= numBoxes; i += 16)
            {
                const int8x16_t vRow = vld1q_s8(row + i);
                const int8x16_t vBest = vld1q_s8(bestRawI8.data() + i);
                const uint8x16_t mask = vcgtq_s8(vRow, vBest);
                if (vmaxvq_u8(mask) != 0)
                {
                    vst1q_s8(bestRawI8.data() + i, vbslq_s8(mask, vRow, vBest));
                    const int8x16_t vOldCls = vld1q_s8(bestCls.data() + i);
                    vst1q_s8(bestCls.data() + i, vbslq_s8(mask, vCls, vOldCls));
                }
            }
#endif
            for (; i < numBoxes; ++i)
            {
                if (row[i] > bestRawI8[i])
                {
                    bestRawI8[i] = row[i];
                    bestCls[i] = static_cast<int8_t>(c);
                }
            }
        }

        const float scale = outputTensor->params.scale;
        const int32_t zp = outputTensor->params.zero_point;
        const float scaleW = scale * invW;
        const float scaleH = scale * invH;
        const int8_t* xRow = outputTensor->data.int8;
        const int8_t* yRow = xRow + numBoxes;
        const int8_t* wRow = yRow + numBoxes;
        const int8_t* hRow = wRow + numBoxes;
        for (int i = 0; i < numBoxes; ++i)
        {
            if (bestCls[i] < 0)
                continue;
            const float cx = (static_cast<int>(xRow[i]) - zp) * scaleW;
            const float cy = (static_cast<int>(yRow[i]) - zp) * scaleH;
            const float w = (static_cast<int>(wRow[i]) - zp) * scaleW;
            const float h = (static_cast<int>(hRow[i]) - zp) * scaleH;
            candidates.push_back({
                static_cast<int>(bestCls[i]),
                Rect({cx - 0.5F * w, cy - 0.5F * h}, {cx + 0.5F * w, cy + 0.5F * h}),
                (static_cast<int>(bestRawI8[i]) - zp) * scale,
            });
        }
    }
    else if (channelsFirst && outType == kTfLiteUInt8)
    {
        if (minRawScore >= 255)
            return {};
        const uint8_t minRaw = static_cast<uint8_t>(std::max(0, minRawScore));
        bestRawU8.assign(static_cast<size_t>(numBoxes), minRaw);
        bestCls.assign(static_cast<size_t>(numBoxes), -1);

        for (int c : enabledClasses)
        {
            const uint8_t* row = outputTensor->data.uint8 + (4 + c) * numBoxes;
            int i = 0;
#if defined(__aarch64__)
            const int8x16_t vCls = vdupq_n_s8(static_cast<int8_t>(c));
            for (; i + 16 <= numBoxes; i += 16)
            {
                const uint8x16_t vRow = vld1q_u8(row + i);
                const uint8x16_t vBest = vld1q_u8(bestRawU8.data() + i);
                const uint8x16_t mask = vcgtq_u8(vRow, vBest);
                if (vmaxvq_u8(mask) != 0)
                {
                    vst1q_u8(bestRawU8.data() + i, vbslq_u8(mask, vRow, vBest));
                    const int8x16_t vOldCls = vld1q_s8(bestCls.data() + i);
                    vst1q_s8(bestCls.data() + i, vbslq_s8(mask, vCls, vOldCls));
                }
            }
#endif
            for (; i < numBoxes; ++i)
            {
                if (row[i] > bestRawU8[i])
                {
                    bestRawU8[i] = row[i];
                    bestCls[i] = static_cast<int8_t>(c);
                }
            }
        }

        const float scale = outputTensor->params.scale;
        const int32_t zp = outputTensor->params.zero_point;
        const float scaleW = scale * invW;
        const float scaleH = scale * invH;
        const uint8_t* xRow = outputTensor->data.uint8;
        const uint8_t* yRow = xRow + numBoxes;
        const uint8_t* wRow = yRow + numBoxes;
        const uint8_t* hRow = wRow + numBoxes;
        for (int i = 0; i < numBoxes; ++i)
        {
            if (bestCls[i] < 0)
                continue;
            const float cx = (static_cast<int>(xRow[i]) - zp) * scaleW;
            const float cy = (static_cast<int>(yRow[i]) - zp) * scaleH;
            const float w = (static_cast<int>(wRow[i]) - zp) * scaleW;
            const float h = (static_cast<int>(hRow[i]) - zp) * scaleH;
            candidates.push_back({
                static_cast<int>(bestCls[i]),
                Rect({cx - 0.5F * w, cy - 0.5F * h}, {cx + 0.5F * w, cy + 0.5F * h}),
                (static_cast<int>(bestRawU8[i]) - zp) * scale,
            });
        }
    }
    else
    {
        for (int i = 0; i < numBoxes; ++i)
        {
            int bestClassId = -1;
            float bestScore = minAnyConf;

            if (outType == kTfLiteInt8)
            {
                int bestRaw = minRawScore;
                for (int c : enabledClasses)
                {
                    const int idx = channelsFirst ? ((4 + c) * numBoxes + i) : (i * numAttrs + 4 + c);
                    const int raw = outputTensor->data.int8[idx];
                    if (raw > bestRaw)
                    {
                        bestRaw = raw;
                        bestClassId = c;
                    }
                }
                if (bestClassId >= 0)
                    bestScore = (bestRaw - outputTensor->params.zero_point) * outputTensor->params.scale;
            }
            else if (outType == kTfLiteUInt8)
            {
                int bestRaw = minRawScore;
                for (int c : enabledClasses)
                {
                    const int idx = channelsFirst ? ((4 + c) * numBoxes + i) : (i * numAttrs + 4 + c);
                    const int raw = outputTensor->data.uint8[idx];
                    if (raw > bestRaw)
                    {
                        bestRaw = raw;
                        bestClassId = c;
                    }
                }
                if (bestClassId >= 0)
                    bestScore = (bestRaw - outputTensor->params.zero_point) * outputTensor->params.scale;
            }
            else
            {
                for (int c : enabledClasses)
                {
                    const float score = at(4 + c, i);
                    if (score > bestScore)
                    {
                        bestScore = score;
                        bestClassId = c;
                    }
                }
            }

            if (bestClassId < 0)
                continue;

            const float cx = at(0, i) * invW;
            const float cy = at(1, i) * invH;
            const float w = at(2, i) * invW;
            const float h = at(3, i) * invH;
            candidates.push_back({
                bestClassId,
                Rect({cx - 0.5F * w, cy - 0.5F * h}, {cx + 0.5F * w, cy + 0.5F * h}),
                bestScore,
            });
        }
    }

    constexpr size_t kMaxYoloCandidates = 300;
    if (candidates.size() > kMaxYoloCandidates)
    {
        std::partial_sort(candidates.begin(), candidates.begin() + kMaxYoloCandidates, candidates.end(),
            [](const ObjectDetector::YoloCandidate& a, const ObjectDetector::YoloCandidate& b) { return a.score > b.score; });
        candidates.resize(kMaxYoloCandidates);
    }
    else
    {
        std::sort(candidates.begin(), candidates.end(),
            [](const ObjectDetector::YoloCandidate& a, const ObjectDetector::YoloCandidate& b) { return a.score > b.score; });
    }

    constexpr float kCrossClassNmsIouThreshold = 0.75F;
    suppressed.assign(candidates.size(), 0);
    DetectionList result;
    result.reserve(candidates.size());
    for (size_t i = 0; i < candidates.size(); ++i)
    {
        if (suppressed[i])
            continue;

        const CocoClassInfo* infoI = findCocoClassInfo(candidates[i].classId);
        if (auto det = makeCocoDetection(
                candidates[i].classId,
                candidates[i].box.min_corner().x(),
                candidates[i].box.min_corner().y(),
                candidates[i].box.max_corner().x(),
                candidates[i].box.max_corner().y(),
                candidates[i].score,
                timestampUs,
                activeCrop,
                letterboxPadX,
                letterboxPadY,
                config))
        {
            result.push_back(std::move(det));
        }

        for (size_t j = i + 1; j < candidates.size(); ++j)
        {
            if (suppressed[j])
                continue;
            const float iou = computeIoU(candidates[i].box, candidates[j].box);
            if (candidates[i].classId == candidates[j].classId)
            {
                if (iou > kYoloNmsIouThreshold)
                    suppressed[j] = true;
            }
            else if (iou > kCrossClassNmsIouThreshold)
            {
                const CocoClassInfo* infoJ = findCocoClassInfo(candidates[j].classId);
                if (infoI && infoJ &&
                    std::string_view(infoI->objectTypeId) == std::string_view(infoJ->objectTypeId))
                {
                    suppressed[j] = true;
                }
            }
        }
    }
    return result;
}

} // namespace

ObjectDetector::ObjectDetector(
    std::filesystem::path modelDir,
    LogUtils logUtils,
    const std::shared_ptr<const Config>& config)
    :
    Network(std::move(modelDir), std::move(logUtils), config)
{
    init(config);
}

namespace {

std::string toLowerAscii(std::string s)
{
    std::transform(s.begin(), s.end(), s.begin(),
        [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

bool stemMatchesModelType(const std::string& lowerStem, ModelType modelType)
{
    switch (modelType)
    {
        case ModelType::ssdliteMobiledet:
            return lowerStem.rfind("ssdlite_mobiledet", 0) == 0;
        case ModelType::ssdMobilenetV2:
            return lowerStem.rfind("ssd_mobilenet_v2", 0) == 0;
        case ModelType::yolov8:
            return lowerStem.rfind("yolov8", 0) == 0;
        case ModelType::yolov9:
            return lowerStem.rfind("yolov9", 0) == 0;
        case ModelType::yolo26:
            return lowerStem.rfind("yolo26", 0) == 0 || lowerStem.rfind("yolov26", 0) == 0;
        case ModelType::none:
            return false;
    }
    return false;
}

} // namespace

std::optional<std::string> findMatchingModelFilename(
    const std::filesystem::path& modelDir,
    ModelType modelType,
    Accelerator accelerator)
{
    if (modelType == ModelType::none || modelDir.empty())
        return std::nullopt;

    std::error_code ec;
    if (!std::filesystem::exists(modelDir, ec) || !std::filesystem::is_directory(modelDir, ec))
        return std::nullopt;

    const bool wantEdgeTpu = (accelerator == Accelerator::edgetpu);
    std::vector<std::string> matches;
    for (const auto& entry : std::filesystem::directory_iterator(modelDir, ec))
    {
        if (ec)
            break;
        if (!entry.is_regular_file(ec))
            continue;
        const std::filesystem::path p = entry.path();
        if (toLowerAscii(p.extension().string()) != ".tflite")
            continue;
        const std::string lowerStem = toLowerAscii(p.stem().string());
        if (!stemMatchesModelType(lowerStem, modelType))
            continue;
        const bool isEdgeTpuFile = lowerStem.size() >= 8 &&
            lowerStem.compare(lowerStem.size() - 8, 8, "_edgetpu") == 0;
        if (isEdgeTpuFile == wantEdgeTpu)
            matches.push_back(p.filename().string());
    }
    if (matches.empty())
        return std::nullopt;
    std::sort(matches.begin(), matches.end());
    return matches.front();
}

std::string ObjectDetector::modelName() const
{
    const ModelType modelType = m_config ? m_config->modelType : Config::Default::kModelType;
    const Accelerator accel = m_config ? m_config->accelerator : Config::Default::kAccelerator;

    std::string baseName;
    switch (modelType)
    {
        case ModelType::none:
            return "";
        case ModelType::ssdliteMobiledet:
            baseName = "ssdlite_mobiledet";
            break;
        case ModelType::ssdMobilenetV2:
            baseName = "ssd_mobilenet_v2";
            break;
        case ModelType::yolov8:
            baseName = "yolov8";
            break;
        case ModelType::yolov9:
            baseName = "yolov9";
            break;
        case ModelType::yolo26:
            baseName = "yolo26";
            break;
    }
    if (baseName.empty())
        baseName = "ssdlite_mobiledet";
    if (accel == Accelerator::edgetpu)
        baseName += "_edgetpu";
    return baseName;
}

std::filesystem::path ObjectDetector::resolveModelPath() const
{
    if (m_config && !m_config->modelFile.empty())
    {
        std::filesystem::path customPath(m_config->modelFile);
        if (customPath.is_absolute())
            return customPath;
        return m_modelDir / customPath;
    }
    const ModelType modelType = m_config ? m_config->modelType : Config::Default::kModelType;
    const Accelerator accel = m_config ? m_config->accelerator : Config::Default::kAccelerator;
    if (const auto matched = findMatchingModelFilename(m_modelDir, modelType, accel))
        return m_modelDir / *matched;

    return Network::resolveModelPath();
}

void ObjectDetector::onModelLoaded()
{
    if (!m_pipeline)
        throw ModelLoadingError("LiteRT pipeline is not initialized.");

    auto interp = m_pipeline->checkout();
    if (interp->inputs().empty())
        throw ModelLoadingError("LiteRT model has no input tensors.");

    const TfLiteTensor* inputTensor = interp->input_tensor(0);
    if (!inputTensor || !inputTensor->dims || inputTensor->dims->size != 4)
        throw ModelLoadingError("Expected 4D input tensor.");

    const int* dims = inputTensor->dims->data;
    if (dims[1] == 3 && dims[3] != 3)
    {
        m_inputIsNchw = true;
        m_networkInputChannels = dims[1];
        m_networkInputHeight = dims[2];
        m_networkInputWidth = dims[3];
    }
    else
    {
        m_inputIsNchw = false;
        m_networkInputHeight = dims[1];
        m_networkInputWidth = dims[2];
        m_networkInputChannels = dims[3];
    }

    m_inputType = inputTensor->type;
    if (m_inputType != kTfLiteUInt8 && m_inputType != kTfLiteInt8)
    {
        throw ModelLoadingError(
            "Only quantized (uint8 or int8) models are supported; FP32 models are disabled.");
    }
    if (m_networkInputWidth <= 0 || m_networkInputHeight <= 0 || m_networkInputChannels != 3)
        throw ModelLoadingError("Expected 3-channel image input tensor with positive dimensions.");

    m_int8FastXor = false;
    if (m_inputType == kTfLiteInt8)
    {
        const float scale = inputTensor->params.scale > 0.0F ? inputTensor->params.scale : (1.0F / 255.0F);
        const int32_t zp = inputTensor->params.zero_point;
        m_int8FastXor = (zp == -128) && (std::fabs(scale - (1.0F / 255.0F)) < 1e-4F);
        for (int p = 0; p < 256; ++p)
        {
            const int q = static_cast<int>(std::lround((static_cast<float>(p) / 255.0F) / scale)) + zp;
            m_int8Lut[p] = static_cast<int8_t>(std::clamp(q, -128, 127));
        }
    }

    NX_OUTPUT << "    Input shape: " << m_networkInputWidth << "x" << m_networkInputHeight
        << "x" << m_networkInputChannels << (m_inputIsNchw ? " (NCHW)" : " (NHWC)")
        << ", quantized type=" << (m_inputType == kTfLiteUInt8 ? "uint8" : "int8");
}

DetectionList ObjectDetector::run(
    const Frame& frame,
    RunStats* outStats,
    const std::optional<NormalizedCropRoi>& cropRoi,
    int priority)
{
    if (outStats)
        *outStats = {};
    try
    {
        return runImpl(frame, outStats, cropRoi, priority);
    }
    catch (const std::exception& e)
    {
        throw ObjectDetectionError(e.what());
    }
}

void ObjectDetector::preprocessFrame(
    const Frame& frame,
    tflite::Interpreter* interpreter,
    const std::optional<NormalizedCropRoi>& cropRoi)
{
    if (!frame.yData || !frame.uData || !frame.vData || frame.width <= 0 || frame.height <= 0)
        throw InferenceError("Empty YUV420 input frame.");

    // Determine even-aligned I420 crop from configured/motion ROI if it meaningfully reduces area (< 85%).
    int srcX = 0;
    int srcY = 0;
    int srcW = frame.width;
    int srcH = frame.height;
    m_activeCrop = {};

    if (cropRoi && !cropRoi->isFullFrame() && frame.width >= 4 && frame.height >= 4)
    {
        const float nX1 = std::clamp(cropRoi->xMin, 0.0F, 1.0F);
        const float nY1 = std::clamp(cropRoi->yMin, 0.0F, 1.0F);
        const float nX2 = std::clamp(cropRoi->xMax, nX1, 1.0F);
        const float nY2 = std::clamp(cropRoi->yMax, nY1, 1.0F);
        const float cropW = nX2 - nX1;
        const float cropH = nY2 - nY1;
        if (cropW > 0.05F && cropH > 0.05F && (cropW * cropH) < 0.85F)
        {
            const int x1 = std::clamp(static_cast<int>(std::floor(nX1 * frame.width)), 0, frame.width - 2) & ~1;
            const int y1 = std::clamp(static_cast<int>(std::floor(nY1 * frame.height)), 0, frame.height - 2) & ~1;
            const int x2 = std::clamp(static_cast<int>(std::ceil(nX2 * frame.width)) + 1, x1 + 2, frame.width) & ~1;
            const int y2 = std::clamp(static_cast<int>(std::ceil(nY2 * frame.height)) + 1, y1 + 2, frame.height) & ~1;
            if (x2 > x1 && y2 > y1)
            {
                srcX = x1;
                srcY = y1;
                srcW = x2 - x1;
                srcH = y2 - y1;
                m_activeCrop = {
                    static_cast<float>(srcX) / static_cast<float>(frame.width),
                    static_cast<float>(srcY) / static_cast<float>(frame.height),
                    static_cast<float>(srcX + srcW) / static_cast<float>(frame.width),
                    static_cast<float>(srcY + srcH) / static_cast<float>(frame.height),
                };
            }
        }
    }

    const int dstW = m_networkInputWidth;
    const int dstH = m_networkInputHeight;
    const int dstChromaW = (dstW + 1) / 2;
    const int dstChromaH = (dstH + 1) / 2;

    const uint8_t* yPlane = frame.yData + static_cast<size_t>(srcY) * frame.yStride + srcX;
    const uint8_t* uPlane = frame.uData + static_cast<size_t>(srcY / 2) * frame.uStride + (srcX / 2);
    const uint8_t* vPlane = frame.vData + static_cast<size_t>(srcY / 2) * frame.vStride + (srcX / 2);
    int yStride = frame.yStride;
    int uStride = frame.uStride;
    int vStride = frame.vStride;

    m_letterboxPadX = 0.0F;
    m_letterboxPadY = 0.0F;

    if (srcW != dstW || srcH != dstH)
    {
        const float scale = std::min(
            static_cast<float>(dstW) / static_cast<float>(srcW),
            static_cast<float>(dstH) / static_cast<float>(srcH));
        int scaledW = std::clamp(static_cast<int>(std::lround(srcW * scale)), 2, dstW) & ~1;
        int scaledH = std::clamp(static_cast<int>(std::lround(srcH * scale)), 2, dstH) & ~1;
        if (scaledW == dstW && scaledH == dstH)
        {
            m_workY.resize(static_cast<size_t>(dstW) * dstH);
            m_workU.resize(static_cast<size_t>(dstChromaW) * dstChromaH);
            m_workV.resize(static_cast<size_t>(dstChromaW) * dstChromaH);

            libyuv::I420Scale(
                yPlane, yStride,
                uPlane, uStride,
                vPlane, vStride,
                srcW, srcH,
                m_workY.data(), dstW,
                m_workU.data(), dstChromaW,
                m_workV.data(), dstChromaW,
                dstW, dstH,
                libyuv::kFilterLinear);

            yPlane = m_workY.data();
            uPlane = m_workU.data();
            vPlane = m_workV.data();
            yStride = dstW;
            uStride = dstChromaW;
            vStride = dstChromaW;
        }
        else
        {
            const int padLeft = ((dstW - scaledW) / 2) & ~1;
            const int padTop = ((dstH - scaledH) / 2) & ~1;

            m_workY.resize(static_cast<size_t>(dstW) * dstH);
            m_workU.resize(static_cast<size_t>(dstChromaW) * dstChromaH);
            m_workV.resize(static_cast<size_t>(dstChromaW) * dstChromaH);

            auto fillBorders = [](uint8_t* plane, int w, int h, int x0, int y0, int sw, int sh, uint8_t val) {
                if (y0 > 0)
                    std::memset(plane, val, static_cast<size_t>(y0) * w);
                const int yEnd = y0 + sh;
                if (yEnd < h)
                    std::memset(plane + static_cast<size_t>(yEnd) * w, val, static_cast<size_t>(h - yEnd) * w);
                const int xEnd = x0 + sw;
                if (x0 > 0 || xEnd < w)
                {
                    for (int y = y0; y < yEnd; ++y)
                    {
                        uint8_t* row = plane + static_cast<size_t>(y) * w;
                        if (x0 > 0)
                            std::memset(row, val, static_cast<size_t>(x0));
                        if (xEnd < w)
                            std::memset(row + xEnd, val, static_cast<size_t>(w - xEnd));
                    }
                }
            };

            fillBorders(m_workY.data(), dstW, dstH, padLeft, padTop, scaledW, scaledH, 114);
            fillBorders(m_workU.data(), dstChromaW, dstChromaH, padLeft / 2, padTop / 2, scaledW / 2, scaledH / 2, 128);
            fillBorders(m_workV.data(), dstChromaW, dstChromaH, padLeft / 2, padTop / 2, scaledW / 2, scaledH / 2, 128);

            libyuv::I420Scale(
                yPlane, yStride,
                uPlane, uStride,
                vPlane, vStride,
                srcW, srcH,
                m_workY.data() + static_cast<size_t>(padTop) * dstW + padLeft, dstW,
                m_workU.data() + static_cast<size_t>(padTop / 2) * dstChromaW + (padLeft / 2), dstChromaW,
                m_workV.data() + static_cast<size_t>(padTop / 2) * dstChromaW + (padLeft / 2), dstChromaW,
                scaledW, scaledH,
                libyuv::kFilterLinear);

            m_letterboxPadX = static_cast<float>(padLeft) / static_cast<float>(dstW);
            m_letterboxPadY = static_cast<float>(padTop) / static_cast<float>(dstH);

            yPlane = m_workY.data();
            uPlane = m_workU.data();
            vPlane = m_workV.data();
            yStride = dstW;
            uStride = dstChromaW;
            vStride = dstChromaW;
        }
    }

    TfLiteTensor* inputTensor = interpreter->input_tensor(0);
    if (m_inputType == kTfLiteUInt8 && !m_inputIsNchw)
    {
        libyuv::I420ToRAW(
            yPlane, yStride,
            uPlane, uStride,
            vPlane, vStride,
            inputTensor->data.uint8, dstW * 3,
            dstW, dstH);
        return;
    }

    if (m_inputType == kTfLiteInt8 && !m_inputIsNchw && m_int8FastXor)
    {
        // Write RGB24 directly into the int8 tensor and XOR 0x80 in-place (uint8 - 128).
        uint8_t* rawDst = reinterpret_cast<uint8_t*>(inputTensor->data.int8);
        libyuv::I420ToRAW(
            yPlane, yStride,
            uPlane, uStride,
            vPlane, vStride,
            rawDst, dstW * 3,
            dstW, dstH);
        const size_t totalBytes = static_cast<size_t>(dstW) * dstH * 3;
        size_t i = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
        const uint8x16_t xorMask = vdupq_n_u8(0x80);
        for (; i + 16 <= totalBytes; i += 16)
        {
            uint8x16_t v = vld1q_u8(rawDst + i);
            vst1q_u8(rawDst + i, veorq_u8(v, xorMask));
        }
#endif
        for (; i < totalBytes; ++i)
            rawDst[i] ^= 0x80;
        return;
    }

    const size_t dstRgbSize = static_cast<size_t>(dstW) * dstH * 3;
    m_resizedRgb.resize(dstRgbSize);
    libyuv::I420ToRAW(
        yPlane, yStride,
        uPlane, uStride,
        vPlane, vStride,
        m_resizedRgb.data(), dstW * 3,
        dstW, dstH);

    const uint8_t* src = m_resizedRgb.data();
    const int planeSize = dstW * dstH;

    if (m_inputType == kTfLiteUInt8) // NCHW uint8
    {
        uint8_t* dstR = inputTensor->data.uint8;
        uint8_t* dstG = dstR + planeSize;
        uint8_t* dstB = dstG + planeSize;
        int i = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
        for (; i + 16 <= planeSize; i += 16)
        {
            uint8x16x3_t rgb = vld3q_u8(src + i * 3);
            vst1q_u8(dstR + i, rgb.val[0]);
            vst1q_u8(dstG + i, rgb.val[1]);
            vst1q_u8(dstB + i, rgb.val[2]);
        }
#endif
        for (; i < planeSize; ++i)
        {
            dstR[i] = src[i * 3 + 0];
            dstG[i] = src[i * 3 + 1];
            dstB[i] = src[i * 3 + 2];
        }
    }
    else if (!m_inputIsNchw) // NHWC int8
    {
        int8_t* dst = inputTensor->data.int8;
        size_t i = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
        if (m_int8FastXor)
        {
            const uint8x16_t xorMask = vdupq_n_u8(0x80);
            for (; i + 16 <= dstRgbSize; i += 16)
            {
                uint8x16_t v = vld1q_u8(src + i);
                vst1q_s8(dst + i, vreinterpretq_s8_u8(veorq_u8(v, xorMask)));
            }
        }
#endif
        for (; i < dstRgbSize; ++i)
            dst[i] = m_int8Lut[src[i]];
    }
    else // NCHW int8
    {
        int8_t* dstR = inputTensor->data.int8;
        int8_t* dstG = dstR + planeSize;
        int8_t* dstB = dstG + planeSize;
        int i = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
        if (m_int8FastXor)
        {
            const uint8x16_t xorMask = vdupq_n_u8(0x80);
            for (; i + 16 <= planeSize; i += 16)
            {
                uint8x16x3_t rgb = vld3q_u8(src + i * 3);
                vst1q_s8(dstR + i, vreinterpretq_s8_u8(veorq_u8(rgb.val[0], xorMask)));
                vst1q_s8(dstG + i, vreinterpretq_s8_u8(veorq_u8(rgb.val[1], xorMask)));
                vst1q_s8(dstB + i, vreinterpretq_s8_u8(veorq_u8(rgb.val[2], xorMask)));
            }
        }
#endif
        for (; i < planeSize; ++i)
        {
            dstR[i] = m_int8Lut[src[i * 3 + 0]];
            dstG[i] = m_int8Lut[src[i * 3 + 1]];
            dstB[i] = m_int8Lut[src[i * 3 + 2]];
        }
    }
}

DetectionList ObjectDetector::postprocessSsd(int64_t timestampUs, const tflite::Interpreter* interpreter) const
{
    if (interpreter->outputs().size() < 4)
        throw InferenceError("SSD model expected 4 output tensors.");

    const TfLiteTensor* boxesTensor = interpreter->output_tensor(0);
    const TfLiteTensor* classesTensor = interpreter->output_tensor(1);
    const TfLiteTensor* scoresTensor = interpreter->output_tensor(2);
    const TfLiteTensor* countTensor = interpreter->output_tensor(3);

    if (!boxesTensor || !classesTensor || !scoresTensor || !countTensor ||
        !boxesTensor->dims || boxesTensor->dims->size < 3 || boxesTensor->dims->data[2] < 4 ||
        !classesTensor->dims || classesTensor->dims->size < 2 ||
        !scoresTensor->dims || scoresTensor->dims->size < 2 ||
        !countTensor->dims || countTensor->dims->size < 1 || countTensor->dims->data[0] < 1)
    {
        throw InferenceError("SSD output tensor dimensions are invalid.");
    }

    const int maxDetections = std::min({
        boxesTensor->dims->data[1],
        classesTensor->dims->data[1],
        scoresTensor->dims->data[1]});
    const int rawCount = static_cast<int>(std::lround(readTensorFloat(countTensor, 0)));
    const int count = std::clamp(rawCount, 0, std::max(0, maxDetections));

    const float minAnyConf = std::min(m_config->minEnabledConfidence(), kByteTrackLowConfFloor);
    DetectionList result;
    for (int i = 0; i < count; ++i)
    {
        const int classId = static_cast<int>(std::lround(readTensorFloat(classesTensor, i)));
        const float score = readTensorFloat(scoresTensor, i);
        if (score < minAnyConf || !findCocoClassInfo(classId))
            continue;

        const float yMin = readTensorFloat(boxesTensor, i * 4 + 0);
        const float xMin = readTensorFloat(boxesTensor, i * 4 + 1);
        const float yMax = readTensorFloat(boxesTensor, i * 4 + 2);
        const float xMax = readTensorFloat(boxesTensor, i * 4 + 3);
        if (auto det = makeCocoDetection(
                classId, xMin, yMin, xMax, yMax, score, timestampUs,
                m_activeCrop, m_letterboxPadX, m_letterboxPadY, *m_config))
        {
            result.push_back(std::move(det));
        }
    }
    return result;
}

DetectionList ObjectDetector::postprocessYolov8(int64_t timestampUs, const tflite::Interpreter* interpreter) const
{
    return postprocessYoloAnchorGrid(
        timestampUs,
        interpreter,
        m_networkInputWidth,
        m_networkInputHeight,
        m_activeCrop,
        m_letterboxPadX,
        m_letterboxPadY,
        *m_config,
        "YOLOv8",
        m_yoloScratch.bestRawI8,
        m_yoloScratch.bestRawU8,
        m_yoloScratch.bestCls,
        m_yoloScratch.candidates,
        m_yoloScratch.suppressed,
        m_yoloScratch.enabledClasses);
}

DetectionList ObjectDetector::postprocessYolo26(int64_t timestampUs, const tflite::Interpreter* interpreter) const
{
    if (interpreter->outputs().empty())
        throw InferenceError("YOLO26 model has no output tensors.");

    const TfLiteTensor* outputTensor = interpreter->output_tensor(0);
    const TfLiteIntArray* dims = outputTensor ? outputTensor->dims : nullptr;
    if (!dims || dims->size != 3)
        throw InferenceError("YOLO26 expected 3D output tensor.");

    // Raw anchor-grid [1, 84, 8400] / [1, 8400, 84] export (e.g., full_integer_quant / EdgeTPU).
    if (dims->data[1] > 6 && dims->data[2] > 6)
    {
        return postprocessYoloAnchorGrid(
            timestampUs,
            interpreter,
            m_networkInputWidth,
            m_networkInputHeight,
            m_activeCrop,
            m_letterboxPadX,
            m_letterboxPadY,
            *m_config,
            "YOLO26",
            m_yoloScratch.bestRawI8,
            m_yoloScratch.bestRawU8,
            m_yoloScratch.bestCls,
            m_yoloScratch.candidates,
            m_yoloScratch.suppressed,
            m_yoloScratch.enabledClasses);
    }

    const bool channelsFirst = (dims->data[1] == 6 && dims->data[2] > 6);
    if (!channelsFirst && (dims->data[1] < 0 || dims->data[2] < 6))
        throw InferenceError("YOLO26 expected [1, N, 6] or [1, 84, N] output tensor.");

    const int numDetections = channelsFirst ? dims->data[2] : dims->data[1];
    const int stride = dims->data[2];
    auto at = [&](int detIdx, int attr) -> float {
        return readTensorFloat(
            outputTensor,
            channelsFirst ? (attr * numDetections + detIdx) : (detIdx * stride + attr));
    };

    bool isNormalized = true;
    for (int i = 0; i < std::min(numDetections, 32); ++i)
    {
        if (at(i, 2) > 2.0F || at(i, 3) > 2.0F)
        {
            isNormalized = false;
            break;
        }
    }
    const float invW = isNormalized ? 1.0F : (1.0F / static_cast<float>(m_networkInputWidth));
    const float invH = isNormalized ? 1.0F : (1.0F / static_cast<float>(m_networkInputHeight));

    const TfLiteType outType = outputTensor->type;
    const float minAnyConf = std::min(m_config->minEnabledConfidence(), kByteTrackLowConfFloor);
    const int minRawScore = computeMinRawScore(outputTensor, minAnyConf);

    DetectionList result;
    for (int i = 0; i < numDetections; ++i)
    {
        const int scoreIdx = channelsFirst ? (4 * numDetections + i) : (i * stride + 4);
        if (outType == kTfLiteInt8 && outputTensor->data.int8[scoreIdx] < minRawScore)
            continue;
        if (outType == kTfLiteUInt8 && outputTensor->data.uint8[scoreIdx] < minRawScore)
            continue;

        const float score = at(i, 4);
        const int classId = static_cast<int>(std::lround(at(i, 5)));
        if (score < minAnyConf || !findCocoClassInfo(classId))
            continue;

        if (auto det = makeCocoDetection(
                classId,
                at(i, 0) * invW,
                at(i, 1) * invH,
                at(i, 2) * invW,
                at(i, 3) * invH,
                score,
                timestampUs,
                m_activeCrop,
                m_letterboxPadX,
                m_letterboxPadY,
                *m_config))
        {
            result.push_back(std::move(det));
        }
    }
    return result;
}

DetectionList ObjectDetector::runImpl(
    const Frame& frame,
    RunStats* outStats,
    const std::optional<NormalizedCropRoi>& cropRoi,
    int priority)
{
    if (!m_config)
        throw InferenceError("Config is not set.");
    if (m_config->modelType == ModelType::none)
        return {};
    if (!m_pipeline)
        throw InferenceError("LiteRT pipeline is not set.");

    using namespace std::chrono;
    const auto startTime = high_resolution_clock::now();

    // Overlap CPU preprocessing (crop/resize/I420->RGB) with any in-flight inference on another camera.
    auto interp = m_pipeline->checkout();
    const auto preStart = high_resolution_clock::now();
    preprocessFrame(frame, interp.get(), cropRoi);
    const auto preEnd = high_resolution_clock::now();
    if (outStats)
    {
        outStats->preprocessed = true;
        outStats->cropped = !m_activeCrop.isFullFrame();
        outStats->preprocessUs = duration_cast<microseconds>(preEnd - preStart).count();
    }

    auto slot = InferenceScheduler::instance().acquire(
        m_config->accelerator, m_config->threadCount, priority);
    if (!slot)
    {
        if (outStats)
            outStats->backpressureSkipped = true;
        return {};
    }

    const auto inferStart = high_resolution_clock::now();
    if (interp->Invoke() != kTfLiteOk)
        throw InferenceError("LiteRT Invoke() failed.");
    const auto inferEnd = high_resolution_clock::now();
    if (outStats)
    {
        outStats->inferred = true;
        outStats->inferUs = duration_cast<microseconds>(inferEnd - inferStart).count();
    }

    const auto postStart = high_resolution_clock::now();
    DetectionList result;
    switch (m_config->modelType)
    {
        case ModelType::none:
            break;
        case ModelType::ssdliteMobiledet:
        case ModelType::ssdMobilenetV2:
            result = postprocessSsd(frame.timestampUs, interp.get());
            if (outStats)
                outStats->postprocessed = true;
            break;
        case ModelType::yolov8:
        case ModelType::yolov9:
            result = postprocessYolov8(frame.timestampUs, interp.get());
            if (outStats)
                outStats->postprocessed = true;
            break;
        case ModelType::yolo26:
            result = postprocessYolo26(frame.timestampUs, interp.get());
            if (outStats)
                outStats->postprocessed = true;
            break;
    }
    if (outStats && outStats->postprocessed)
    {
        outStats->postprocessUs = duration_cast<microseconds>(
            high_resolution_clock::now() - postStart).count();
    }

    if (ini().verboseDetectionLog)
    {
        const auto finishTime = high_resolution_clock::now();
        const auto duration = duration_cast<milliseconds>(finishTime - startTime);
        NX_OUTPUT << "Detection duration: " << duration.count() << " ms.";
    }

    return result;
}

} // namespace nx::vms_server_plugins::analytics::nx_litert_plugin
