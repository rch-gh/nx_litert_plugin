// Copyright 2019-present Network Optix, Inc. Licensed under MPL 2.0: www.mozilla.org/MPL/2.0/

#include "device_agent.h"

#include <bit>
#include <chrono>
#include <filesystem>
#include <optional>
#include <string>
#include <optional>

#define NX_PRINT_PREFIX (this->logUtils.printPrefix)
#include <nx/kit/debug.h>
#include <nx/kit/json.h>
#include <nx/kit/utils.h>
#include <nx/sdk/helpers/error.h>
#include <nx/sdk/analytics/helpers/event_metadata.h>
#include <nx/sdk/analytics/helpers/object_metadata.h>
#include <nx/sdk/analytics/helpers/object_metadata_packet.h>
#include <nx/sdk/analytics/helpers/object_track_best_shot_packet.h>
#include <nx/sdk/analytics/i_motion_metadata_packet.h>

#include "engine.h"
#include "lib/config.h"
#include "lib/exceptions.h"
#include "lib/geometry.h"
#include "lib/nx_litert_plugin_ini.h"
#include "lib/best_shot.h"
#include "lib/settings.h"

namespace nx::vms_server_plugins::analytics::nx_litert_plugin {

using namespace nx::sdk;
using namespace nx::sdk::analytics;

using namespace std::chrono;
using namespace std::string_literals;

Ptr<ObjectMetadataPacket> convertDetectionsToObjectMetadataPacket(
    const DetectionList& detections,
    int64_t timestampUs)
{
    if (detections.empty())
        return nullptr;

    const auto objectMetadataPacket = makePtr<ObjectMetadataPacket>();

    for (const DetectionPtr& detection: detections)
    {
        const auto objectMetadata = makePtr<ObjectMetadata>();

        objectMetadata->setBoundingBox(convertRectToNxRect(detection->boundingBox));
        objectMetadata->setConfidence(detection->confidence);
        objectMetadata->setTrackId(detection->trackId);
        objectMetadata->setTypeId(detection->objectTypeId);
        if (!detection->subType.empty())
        {
            objectMetadata->addAttribute(makePtr<Attribute>(
                IAttribute::Type::string, "Type", detection->subType));
        }

        objectMetadataPacket->addItem(objectMetadata);
    }
    objectMetadataPacket->setTimestampUs(timestampUs);

    return objectMetadataPacket;
}

MetadataPacketList convertBestShotsToMetadataPacketList(const BestShotList& bestShots)
{
    MetadataPacketList result;
    result.reserve(bestShots.size());
    for (const std::shared_ptr<BestShot>& bestShot: bestShots)
    {
        auto objectTrackBestShotPacket = makePtr<ObjectTrackBestShotPacket>(
            bestShot->trackId,
            bestShot->timestampUs,
            convertRectToNxRect(bestShot->boundingBox)
        );
        result.push_back(objectTrackBestShotPacket);
    }
    return result;
}

MetadataPacketList convertEventsToEventMetadataPackets(const EventList& events)
{
    if (events.empty())
        return {};

    MetadataPacketList eventMetadataPackets;
    eventMetadataPackets.reserve(events.size());

    for (const EventPtr& event: events)
    {
        const auto eventMetadataPacket = makePtr<EventMetadataPacket>();
        const auto eventMetadata = makePtr<EventMetadata>();

        eventMetadata->setCaption(event->caption());
        eventMetadata->setDescription(event->description());
        eventMetadata->setTypeId(event->type());
        eventMetadata->setIsActive(event->isActive);

        eventMetadataPacket->addItem(eventMetadata);
        eventMetadataPacket->setTimestampUs(event->timestampUs);

        eventMetadataPackets.push_back(eventMetadataPacket);
    }

    return eventMetadataPackets;
}

MetadataPacketList convertObjectDetectionResultToMetadataPacketList(
    const ObjectDetectionProcessor::Result& objectDetectionResult,
    int64_t timestampUs)
{
    MetadataPacketList result;
    result.reserve(bestShots.size());

    const Ptr<IMetadataPacket> objectMetadataPacket = convertDetectionsToObjectMetadataPacket(
        objectDetectionResult.detections,
        timestampUs);
    if (objectMetadataPacket)
        result.push_back(objectMetadataPacket);

    const MetadataPacketList objectTrackBestShotPackets = convertBestShotsToMetadataPacketList(
        objectDetectionResult.bestShots);
    result.insert(
        result.end(),
        std::make_move_iterator(objectTrackBestShotPackets.begin()),
        std::make_move_iterator(objectTrackBestShotPackets.end()));

    const MetadataPacketList eventMetadataPackets = convertEventsToEventMetadataPackets(
        objectDetectionResult.events);
    result.insert(
        result.end(),
        std::make_move_iterator(eventMetadataPackets.begin()),
        std::make_move_iterator(eventMetadataPackets.end()));

    const MetadataPacketList roiEventMetadataPackets = convertEventsToEventMetadataPackets(
        objectDetectionResult.roiEvents);
    result.insert(
        result.end(),
        std::make_move_iterator(roiEventMetadataPackets.begin()),
        std::make_move_iterator(roiEventMetadataPackets.end()));

    return result;
}

//-------------------------------------------------------------------------------------------------
// public

DeviceAgent::DeviceAgent(Engine* engine, const nx::sdk::IDeviceInfo* deviceInfo) noexcept
    :
    ConsumingDeviceAgent(deviceInfo, NX_DEBUG_ENABLE_OUTPUT),
    m_engine(engine)
{
}

std::string DeviceAgent::manifestString() const noexcept
{
    return /*suppress newline*/ 1 + (const char*)
R"json(
{
    "typeLibrary": {
        "eventTypes": [
            {
                "id": ")json" + PersonDetected::kType + R"json(",
                "name": ")json" + PersonDetected::kName + R"json("
            },
            {
                "id": ")json" + PersonLost::kType + R"json(",
                "name": ")json" + PersonLost::kName + R"json("
            },
            {
                "id": ")json" + PeopleDetected::kType + R"json(",
                "name": ")json" + PeopleDetected::kName + R"json(",
                "flags": "stateDependent"
            },
            {
                "id": ")json" + LineCrossed::kType + R"json(",
                "name": ")json" + LineCrossed::kName + R"json("
            },
            {
                "id": ")json" + AreaCrossed::kType + R"json(",
                "name": ")json" + AreaCrossed::kName + R"json("
            },
            {
                "id": ")json" + AreaEntranceDetected::kType + R"json(",
                "name": ")json" + AreaEntranceDetected::kName + R"json("
            },
            {
                "id": ")json" + AreaExitDetected::kType + R"json(",
                "name": ")json" + AreaExitDetected::kName + R"json("
            },
            {
                "id": ")json" + AppearanceInAreaDetected::kType + R"json(",
                "name": ")json" + AppearanceInAreaDetected::kName + R"json("
            },
            {
                "id": ")json" + DisappearanceInAreaDetected::kType + R"json(",
                "name": ")json" + DisappearanceInAreaDetected::kName + R"json("
            },
            {
                "id": ")json" + Loitering::kType + R"json(",
                "name": ")json" + Loitering::kName + R"json(",
                "flags": "stateDependent"
            }
        ]
    },
   "supportedTypes": [
        {
            "objectTypeId": ")json" + kPersonObjectType + R"json(",
            "attributes": []
        },
        {
            "objectTypeId": ")json" + kVehicleObjectType + R"json(",
            "attributes": [
                {
                    "name": "Type",
                    "type": "String"
                }
            ]
        },
        {
            "objectTypeId": ")json" + kAnimalObjectType + R"json(",
            "attributes": [
                {
                    "name": "Type",
                    "type": "String"
                }
            ]
        },
        {
            "eventTypeId": ")json" + PersonDetected::kType + R"json("
        },
         {
            "eventTypeId": ")json" + PersonLost::kType + R"json("
        },
          {
            "eventTypeId": ")json" + PeopleDetected::kType + R"json("
        },
         {
            "eventTypeId": ")json" + LineCrossed::kType + R"json("
        },
        {
            "eventTypeId": ")json" + AreaCrossed::kType + R"json("
        },
        {
            "eventTypeId": ")json" + AreaEntranceDetected::kType + R"json("
        },
        {
            "eventTypeId": ")json" + AreaExitDetected::kType + R"json("
        },
        {
            "eventTypeId": ")json" + AppearanceInAreaDetected::kType + R"json("
        },
        {
            "eventTypeId": ")json" + DisappearanceInAreaDetected::kType + R"json("
        },
        {
            "eventTypeId": ")json" + Loitering::kType + R"json("
        }
    ]
})json";
}

Result<const ISettingsResponse*> DeviceAgent::settingsReceived()
{
    try {
        parseSettings();
    } catch (std::exception const &e) {
        return error(ErrorCode::internalError, e.what());
    }
    return nullptr;
}

bool DeviceAgent::pushUncompressedVideoFrame(Ptr<const IUncompressedVideoFrame> videoFrame) noexcept
{
    if (!m_config)
        return true;

    m_terminated = m_terminated || m_objectDetectionProcessor->isTerminated();
    if (m_terminated)
    {
        if (!m_terminatedPrevious)
        {
            pushIntegrationDiagnosticEvent(
                IIntegrationDiagnosticEvent::Level::error,
                "Plugin is in broken state.",
                "Disable the plugin.");
            m_terminatedPrevious = true;
        }
        return true;
    }

    using namespace std::chrono;
    const auto startTime = high_resolution_clock::now();

    processFrame(videoFrame);

    const auto finishTime = high_resolution_clock::now();
    const auto duration = duration_cast<milliseconds>(finishTime - startTime);
    // Uncomment the line below for frame processing performance troubleshooting
    //NX_OUTPUT << "Frame processing duration: " << duration.count() << " ms.";

    return true;
}

//-------------------------------------------------------------------------------------------------
// private

void DeviceAgent::pushMetadataPackets(const MetadataPacketList& metadataPackets)
{
    for (const Ptr<IMetadataPacket>& metadataPacket: metadataPackets)
    {
        pushMetadataPacket(metadataPacket);
    }
}

namespace {

std::optional<NormalizedCropRoi> computeConfiguredRoiBounds(const Config& config) noexcept
{
    if (!config.detectOnlyInRois || (config.lines.empty() && config.areas.empty()))
        return std::nullopt;

    NormalizedCropRoi bounds{1.0F, 1.0F, 0.0F, 0.0F};
    auto expand = [&](Point p) {
        bounds.xMin = std::min(bounds.xMin, std::clamp(p.x(), 0.0F, 1.0F));
        bounds.yMin = std::min(bounds.yMin, std::clamp(p.y(), 0.0F, 1.0F));
        bounds.xMax = std::max(bounds.xMax, std::clamp(p.x(), 0.0F, 1.0F));
        bounds.yMax = std::max(bounds.yMax, std::clamp(p.y(), 0.0F, 1.0F));
    };
    for (const auto& line : config.lines)
    {
        for (const Point& p : line->value)
            expand(p);
    }
    for (const auto& area : config.areas)
    {
        for (const Point& p : area->value.vertices)
            expand(p);
    }
    if (bounds.xMax <= bounds.xMin || bounds.yMax <= bounds.yMin)
        return std::nullopt;
    return bounds;
}

float calcMotionStats(
    const IMotionMetadataPacket* motionPacket,
    const std::optional<NormalizedCropRoi>& roiFilter,
    NormalizedCropRoi* outRoi,
    std::vector<uint8_t>* outMask) noexcept
{
    const int rows = motionPacket->rowCount();
    const int cols = motionPacket->columnCount();
    const int totalCells = rows * cols;
    if (totalCells <= 0)
        return 0.0F;

    int startCol = 0;
    int endCol = cols - 1;
    int startRow = 0;
    int endRow = rows - 1;
    if (roiFilter)
    {
        startCol = std::clamp(static_cast<int>(std::floor(roiFilter->xMin * cols)), 0, cols - 1);
        endCol = std::clamp(static_cast<int>(std::ceil(roiFilter->xMax * cols)) - 1, startCol, cols - 1);
        startRow = std::clamp(static_cast<int>(std::floor(roiFilter->yMin * rows)), 0, rows - 1);
        endRow = std::clamp(static_cast<int>(std::ceil(roiFilter->yMax * rows)) - 1, startRow, rows - 1);
    }

    int motionCells = 0;
    int minCol = cols;
    int minRow = rows;
    int maxCol = -1;
    int maxRow = -1;

    const uint8_t* data = motionPacket->motionData();
    const int dataSize = motionPacket->motionDataSize();
    const int fullBytes = totalCells / 8;
    const int remBits = totalCells % 8;
    const int maskBytes = fullBytes + (remBits > 0 ? 1 : 0);

    if (outMask)
        outMask->assign(static_cast<size_t>(maskBytes), 0);

    if (!outRoi && !roiFilter && data && dataSize >= maskBytes)
    {
        for (int i = 0; i < fullBytes; ++i)
        {
            motionCells += std::popcount(data[i]);
            if (outMask)
                (*outMask)[i] = data[i];
        }
        if (remBits > 0)
        {
            const uint8_t mask = static_cast<uint8_t>((1u << remBits) - 1u);
            const uint8_t tail = static_cast<uint8_t>(data[fullBytes] & mask);
            motionCells += std::popcount(tail);
            if (outMask)
                (*outMask)[fullBytes] = tail;
        }
    }
    else
    {
        for (int c = startCol; c <= endCol; ++c)
        {
            for (int r = startRow; r <= endRow; ++r)
            {
                if (motionPacket->isMotionAt(c, r))
                {
                    ++motionCells;
                    minCol = std::min(minCol, c);
                    minRow = std::min(minRow, r);
                    maxCol = std::max(maxCol, c);
                    maxRow = std::max(maxRow, r);
                    if (outMask)
                    {
                        const int bitIdx = rows * c + r;
                        (*outMask)[bitIdx / 8] |= static_cast<uint8_t>(1u << (bitIdx % 8));
                    }
                }
            }
        }
    }

    if (outRoi)
    {
        if (motionCells > 0 && maxCol >= minCol && maxRow >= minRow)
        {
            // Pad by 1 grid cell on each side so partially overlapping objects are included.
            const int padMinCol = std::max(0, minCol - 1);
            const int padMinRow = std::max(0, minRow - 1);
            const int padMaxCol = std::min(cols - 1, maxCol + 1);
            const int padMaxRow = std::min(rows - 1, maxRow + 1);
            *outRoi = {
                static_cast<float>(padMinCol) / static_cast<float>(cols),
                static_cast<float>(padMinRow) / static_cast<float>(rows),
                static_cast<float>(padMaxCol + 1) / static_cast<float>(cols),
                static_cast<float>(padMaxRow + 1) / static_cast<float>(rows),
            };
        }
        else
        {
            *outRoi = {};
        }
    }

    return (static_cast<float>(motionCells) / static_cast<float>(totalCells)) * 100.0F;
}

} // namespace

bool DeviceAgent::needToDetectObjects(
    const IUncompressedVideoFrame *nxFrame,
    NormalizedCropRoi* outMotionRoi,
    std::vector<uint8_t>* outMotionMask,
    bool* outResetMotionHistory) const noexcept
{
    const int64_t timestampUs = nxFrame->timestampUs();
    if (m_nextInferenceTimestampUs > 0 && timestampUs < m_nextInferenceTimestampUs)
        return false;

    const Ptr<IList<IMetadataPacket>> metadataPacketList = nxFrame->metadataList();
    if (!metadataPacketList)
    {
        if (outResetMotionHistory) *outResetMotionHistory = true;
        return false;
    }

    const int metadataPacketCount = metadataPacketList->count();
    if (metadataPacketCount == 0)
    {
        if (outResetMotionHistory) *outResetMotionHistory = true;
        return false;
    }

    for (int i = 0; i < metadataPacketCount; ++i)
    {
        const auto metadataPacket = metadataPacketList->at(i);
        const auto motionPacket = metadataPacket->queryInterface<IMotionMetadataPacket>();
        if (motionPacket)
        {
            if (motionPacket->isEmpty())
            {
                if (outResetMotionHistory) *outResetMotionHistory = true;
                return false;
            }
            const float motionPct = calcMotionStats(
                motionPacket.get(), m_configuredRoiBounds, outMotionRoi, outMotionMask);
            if (motionPct <= 0.0F ||
                motionPct < m_config->minMotionPercentage ||
                motionPct > m_config->maxMotionPercentage)
            {
                if (outResetMotionHistory) *outResetMotionHistory = true;
                return false;
            }
            if (outMotionMask && !m_previousMotionMask.empty() && *outMotionMask == m_previousMotionMask)
                return false;

            return true;
        }
    }

    if (outResetMotionHistory) *outResetMotionHistory = true;
    return false;
}

void DeviceAgent::updateConfigOnFpsChange(const Frame& frame)
{
    m_mediaStreamStatistics->onData(microseconds(frame.timestampUs), 0, true);
    const float fps = m_mediaStreamStatistics->getFrameRate();
    static const float kFpsChangeFpsDifferenceThreshold = 0.10F;
    static const int64_t kFpsChangeTimestampUsDifferenceThreshold = 5000000;
    if (fps > 0 &&
        fabs(fps - m_fps) / m_fps > kFpsChangeFpsDifferenceThreshold &&
        frame.timestampUs - m_fpsChangeTimestampUs > kFpsChangeTimestampUsDifferenceThreshold)
    {
        m_fpsChangeTimestampUs = frame.timestampUs;
        NX_OUTPUT << "FPS: " << fps;
        m_fps = fps;
        m_objectDetectionProcessor->setFps(fps);
        Config newConfig(*m_config);
        newConfig.fps = fps;
        m_config = std::make_shared<const Config>(newConfig);
    }
}

void DeviceAgent::processFrame(Ptr<const IUncompressedVideoFrame> nxFrame) noexcept
{
    if (!nxFrame || nxFrame->width() <= 0 || nxFrame->height() <= 0 ||
        nxFrame->planeCount() < 3 || !m_objectDetectionProcessor)
    {
        return;
    }

    ++m_frameIndex;

    Frame frame(nxFrame.get(), m_frameIndex);

    if (m_frameIndex == 0)
        m_fpsChangeTimestampUs = frame.timestampUs;

    bool skipFpsStats = false;
    if (m_lastFrameTimestampUs)
    {
        const int64_t gapUs = frame.timestampUs - *m_lastFrameTimestampUs;
        const int64_t expectedFrameIntervalUs = std::max<int64_t>(
            1LL, static_cast<int64_t>(1000000.0F / std::max(1.0F, m_fps)));
        const int64_t maxTrackGapUs = std::max<int64_t>(
            2000000LL,
            m_config
                ? static_cast<int64_t>(m_config->minIntervalBetweenTracks.count()) * 1000000LL
                : 5000000LL);

        if (gapUs < 0 || gapUs >= maxTrackGapUs)
        {
            // Stream reset or prolonged network loss: reset pacing/motion state and flush stale tracks.
            m_nextInferenceTimestampUs = 0;
            m_emptyDetectionStreak = 0;
            m_previousMotionMask.clear();
            m_fpsChangeTimestampUs = frame.timestampUs;
            m_mediaStreamStatistics = std::make_unique<nx::sdk::MediaStreamStatistics>();

            try
            {
                const auto discontinuityResult =
                    m_objectDetectionProcessor->resetOnStreamDiscontinuity();
                const MetadataPacketList discontinuityPackets =
                    convertObjectDetectionResultToMetadataPacketList(
                        discontinuityResult,
                        *m_lastFrameTimestampUs);
                pushMetadataPackets(discontinuityPackets);
            }
            catch (const std::exception& e)
            {
                pushIntegrationDiagnosticEvent(
                    IIntegrationDiagnosticEvent::Level::error,
                    "Stream discontinuity error.",
                    e.what());
                m_terminated = true;
                return;
            }
        }
        else if (gapUs == 0)
        {
            skipFpsStats = true;
        }
        else if (gapUs > (expectedFrameIntervalUs * 3) / 2)
        {
            // Moderate missed-frame gap: clear stale motion/backoff state and age lost tracks.
            m_previousMotionMask.clear();
            m_emptyDetectionStreak = 0;
            skipFpsStats = true;

            const size_t missedFrames = static_cast<size_t>(
                std::max<int64_t>(0, (gapUs / expectedFrameIntervalUs) - 1));
            if (missedFrames > 0)
                m_objectDetectionProcessor->advanceMissedFrames(missedFrames);
        }
    }
    m_lastFrameTimestampUs = frame.timestampUs;

    if (m_config && !skipFpsStats)
        updateConfigOnFpsChange(frame);

    bool resetMotionHistory = false;
    const bool detectObjects = needToDetectObjects(
        nxFrame.get(), &frame.motionRoi, &m_currentMotionMask, &resetMotionHistory);
    if (detectObjects)
    {
        m_previousMotionMask.swap(m_currentMotionMask);
    }
    else if (resetMotionHistory)
    {
        m_previousMotionMask.clear();
        m_emptyDetectionStreak = 0;
    }

    ObjectDetectionProcessor::Result objectDetectionResult;
    try
    {
        objectDetectionResult = m_objectDetectionProcessor->run(
            frame, detectObjects);
    }
    catch (const FrameProcessingError& e)
    {
        pushIntegrationDiagnosticEvent(
            IIntegrationDiagnosticEvent::Level::error,
            "Frame processing error.",
            e.what());
        m_terminated = true;
        return;
    }

    if (detectObjects)
    {
        if (objectDetectionResult.detections.empty())
            m_emptyDetectionStreak = std::min(m_emptyDetectionStreak + 1, 9);
        else
            m_emptyDetectionStreak = 0;

        const int backoffMultiplier = 1 + (m_emptyDetectionStreak / 3);
        const int64_t intervalUs = (1000000LL / std::max(1, m_detectionFrequencyFps)) * backoffMultiplier;
        if (m_nextInferenceTimestampUs == 0 || frame.timestampUs - m_nextInferenceTimestampUs >= intervalUs)
            m_nextInferenceTimestampUs = frame.timestampUs + intervalUs;
        else
            m_nextInferenceTimestampUs += intervalUs;
    }

    try
    {
        const MetadataPacketList metadataPacketList =
            convertObjectDetectionResultToMetadataPacketList(
                objectDetectionResult,
                frame.timestampUs);

        pushMetadataPackets(metadataPacketList);
    }
    catch (const std::exception& e)
    {
        pushIntegrationDiagnosticEvent(
            IIntegrationDiagnosticEvent::Level::error,
            "Metadata sending error.",
            e.what());
        m_terminated = true;
    }
}

RoiLineList DeviceAgent::parseLinesSettings()
{
    using namespace settings::roi_line;

    RoiLineList result;

    for (int i = 1; i < RoiLine::kMaxCount; ++i)
    {
        const std::string jsonString = settingValue(polyline::name(i));
        const auto roiLine = convertJsonStringToRoiLinePtr(jsonString);
        if (roiLine)
        {
            roiLine->index = i;
            result.push_back(roiLine);
        }
    }
    return result;
}

RoiAreaList DeviceAgent::parseAreasSettings()
{
    using namespace settings::roi_area;

    RoiAreaList result;

    for (int i = 1; i <= RoiArea::kMaxCount; ++i)
    {
        const std::string jsonString = settingValue(polygon::name(i));
        const auto roiArea = convertJsonStringToRoiAreaPtr(jsonString);
        if (roiArea)
        {
            roiArea->index = i;

            const std::string detectionsEnabled = settingValue(
                settingPrefix(i) + "DetectionsEnabled");

            roiArea->entranceDetectionEnabled =
                detectionsEnabled.find(entrance_detection_enabled::name(i)) != std::string::npos;

            roiArea->exitDetectionEnabled =
                detectionsEnabled.find(exit_detection_enabled::name(i)) != std::string::npos;

            roiArea->appearanceDetectionEnabled =
                detectionsEnabled.find(appearance_detection_enabled::name(i)) != std::string::npos;

            roiArea->disappearanceDetectionEnabled =
                detectionsEnabled.find(disappearance_detection_enabled::name(i)) !=
                std::string::npos;

            roiArea->loiteringDetectionEnabled =
                detectionsEnabled.find(loitering_detection_enabled::name(i)) != std::string::npos;

            roiArea->crossingEnabled =
                detectionsEnabled.find(crossing_enabled::name(i)) != std::string::npos;

            roiArea->detectionSensitivity = std::stof(settingValue(
                detection_sensitivity::name(i))) / 100.0F;

            roiArea->loiteringDetectionDuration = seconds(std::stoi(settingValue(
                loitering_detection_duration::name(i))));

            result.push_back(roiArea);
        }
    }
    return result;
}

void DeviceAgent::parseSettings() noexcept
{
    if (m_terminated)
        return;
    try
    {
        const float minDetectionConfidence = std::clamp(
            std::stof(settingValue("minDetectionConfidence")) / 100.0F, 0.0F, 1.0F);

        const int threadCount = std::max(0, std::stoi(settingValue("threadCount")));

        m_detectionFrequencyFps = std::max(1, std::stoi(settingValue("detectionFrequencyFps")));
        m_nextInferenceTimestampUs = 0;
        m_emptyDetectionStreak = 0;
        m_previousMotionMask.clear();
        m_lastFrameTimestampUs.reset();

        const float rawMinMotion = std::clamp(std::stof(settingValue("minMotionPercentage")), 0.0F, 100.0F);
        const float rawMaxMotion = std::clamp(std::stof(settingValue("maxMotionPercentage")), 0.0F, 100.0F);
        const float minMotionPercentage = std::min(rawMinMotion, rawMaxMotion);
        const float maxMotionPercentage = std::max(rawMinMotion, rawMaxMotion);
        const bool detectOnlyInRois = toBool(settingValue("detectOnlyInRois"));

        const seconds minIntervalBetweenTracks =
            seconds(std::stoi(settingValue("minIntervalBetweenTracks")));

        const std::string modelTypeStr = settingValue("modelType");
        ModelType modelType = Config::Default::kModelType;
        if (modelTypeStr == "yolov8")
            modelType = ModelType::yolov8;
        else if (modelTypeStr == "yolo26n")
            modelType = ModelType::yolo26n;

        const std::string acceleratorStr = settingValue("accelerator");
        Accelerator accelerator = Config::Default::kAccelerator;
        if (acceleratorStr == "edgetpu")
            accelerator = Accelerator::edgetpu;
        else
            accelerator = Accelerator::cpu;

        std::string edgetpuPerformance = settingValue("edgetpuPerformance");
        if (edgetpuPerformance.empty())
            edgetpuPerformance = Config::Default::kEdgeTpuPerformance;

        const std::string modelFile = settingValue("modelFile");

        const auto lines = parseLinesSettings();
        const auto areas = parseAreasSettings();

        m_config = std::make_shared<const Config>(Config{
            minDetectionConfidence,
            threadCount,
            m_detectionFrequencyFps,
            minMotionPercentage,
            maxMotionPercentage,
            detectOnlyInRois,
            minIntervalBetweenTracks,
            modelType,
            accelerator,
            edgetpuPerformance,
            modelFile,
            m_fps,
            lines,
            areas,
        });
        m_configuredRoiBounds = computeConfiguredRoiBounds(*m_config);

        if (!m_objectDetectionProcessor)
        {
            m_objectDetectionProcessor = std::make_unique<ObjectDetectionProcessor>(
                m_engine->pluginHomeDir(), logUtils, m_config);
        }
        else
        {
            m_objectDetectionProcessor->setConfig(m_config);
        }
    }
    catch (const std::exception& e)
    {
        pushIntegrationDiagnosticEvent(
            IIntegrationDiagnosticEvent::Level::error,
            "Error loading plugin.",
            "Error loading plugin: "s + e.what());
        m_terminated = true;
        m_config = nullptr;
    }
}

void DeviceAgent::doSetNeededMetadataTypes(
    Result<void>* /*outResult*/, const IMetadataTypes* /*neededMetadataTypes*/)
{
}

} // namespace nx::vms_server_plugins::analytics::nx_litert_plugin
