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
#include <nx/sdk/helpers/active_setting_changed_response.h>
#include <nx/sdk/helpers/error.h>
#include <nx/sdk/helpers/settings_response.h>
#include <nx/sdk/helpers/string_map.h>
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
    int64_t timestampUs,
    int64_t durationUs,
    DeviceAgent::TrackColorAssigner* colorAssigner)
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
        objectMetadata->addAttribute(makePtr<Attribute>(
            IAttribute::Type::string,
            "Movement",
            detection->isStationary ? "Stationary" : "Moving"));
        if (colorAssigner)
        {
            const auto visual = colorAssigner->infoFor(*detection, timestampUs);
            if (visual.id > 0)
            {
                objectMetadata->addAttribute(makePtr<Attribute>(
                    IAttribute::Type::string,
                    "ID",
                    std::to_string(visual.id)));
            }
            objectMetadata->addAttribute(makePtr<Attribute>(
                IAttribute::Type::string,
                "nx.sys.color",
                visual.color));
        }

        objectMetadataPacket->addItem(objectMetadata);
    }
    objectMetadataPacket->setTimestampUs(timestampUs);
    if (durationUs > 0)
        objectMetadataPacket->setDurationUs(durationUs);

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
    int64_t timestampUs,
    int64_t durationUs = 0,
    DeviceAgent::TrackColorAssigner* colorAssigner = nullptr)
{
    MetadataPacketList result;

    const Ptr<IMetadataPacket> objectMetadataPacket = convertDetectionsToObjectMetadataPacket(
        objectDetectionResult.detections,
        timestampUs,
        durationUs,
        colorAssigner);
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

static float normalizedBoxIoU(const Rect& a, const Rect& b) noexcept
{
    const float x1 = std::max(a.min_corner().x(), b.min_corner().x());
    const float y1 = std::max(a.min_corner().y(), b.min_corner().y());
    const float x2 = std::min(a.max_corner().x(), b.max_corner().x());
    const float y2 = std::min(a.max_corner().y(), b.max_corner().y());
    if (x2 <= x1 || y2 <= y1)
        return 0.0F;
    const float inter = (x2 - x1) * (y2 - y1);
    const float areaA = std::max(0.0F, a.max_corner().x() - a.min_corner().x()) *
                        std::max(0.0F, a.max_corner().y() - a.min_corner().y());
    const float areaB = std::max(0.0F, b.max_corner().x() - b.min_corner().x()) *
                        std::max(0.0F, b.max_corner().y() - b.min_corner().y());
    const float uni = areaA + areaB - inter;
    return uni > 0.0F ? (inter / uni) : 0.0F;
}

static std::string formatHexRgb(uint8_t r, uint8_t g, uint8_t b) noexcept
{
    static constexpr char kHex[] = "0123456789ABCDEF";
    std::string out = "#000000";
    out[1] = kHex[(r >> 4) & 0xF];
    out[2] = kHex[r & 0xF];
    out[3] = kHex[(g >> 4) & 0xF];
    out[4] = kHex[g & 0xF];
    out[5] = kHex[(b >> 4) & 0xF];
    out[6] = kHex[b & 0xF];
    return out;
}

DeviceAgent::TrackColorAssigner::TrackVisualInfo DeviceAgent::TrackColorAssigner::infoFor(
    const Detection& detection,
    int64_t nowUs) noexcept
{
    static constexpr const char* kPalette[] = {
        "Green",
        "Cyan",
        "Orange",
        "Yellow",
        "Magenta",
        "Blue",
        "Purple",
        "Red",
    };
    constexpr size_t kPaletteSize = sizeof(kPalette) / sizeof(kPalette[0]);

    auto baseOffsetForType = [&](const std::string& typeId) -> size_t {
        if (typeId == kVehicleObjectType)
            return 1;
        if (typeId == kAnimalObjectType)
            return 2;
        if (typeId == kObjectObjectType)
            return 3;
        return 0;
    };

    const nx::sdk::Uuid& trackId = detection.trackId;
    if (!trackId.isNull())
    {
        if (const auto it = infoByTrack.find(trackId); it != infoByTrack.end())
        {
            it->second.lastBox = detection.boundingBox;
            if (detection.hasDominantColor)
            {
                if (!it->second.hasDomColor)
                {
                    it->second.domR = detection.domR;
                    it->second.domG = detection.domG;
                    it->second.domB = detection.domB;
                    it->second.hasDomColor = true;
                }
                else
                {
                    it->second.domR = static_cast<uint8_t>(
                        (static_cast<int>(it->second.domR) * 3 + static_cast<int>(detection.domR) + 2) >> 2);
                    it->second.domG = static_cast<uint8_t>(
                        (static_cast<int>(it->second.domG) * 3 + static_cast<int>(detection.domG) + 2) >> 2);
                    it->second.domB = static_cast<uint8_t>(
                        (static_cast<int>(it->second.domB) * 3 + static_cast<int>(detection.domB) + 2) >> 2);
                }
                it->second.color = formatHexRgb(it->second.domR, it->second.domG, it->second.domB);
            }
            return it->second;
        }
    }

    TrackVisualInfo info;
    info.objectTypeId = detection.objectTypeId;
    info.lastBox = detection.boundingBox;
    if (detection.hasDominantColor)
    {
        info.domR = detection.domR;
        info.domG = detection.domG;
        info.domB = detection.domB;
        info.hasDomColor = true;
        info.color = formatHexRgb(info.domR, info.domG, info.domB);
    }
    else
    {
        auto& typeIdx = nextIndexByType[detection.objectTypeId];
        const size_t paletteIndex = (baseOffsetForType(detection.objectTypeId) + typeIdx++) % kPaletteSize;
        info.color = kPalette[paletteIndex];
    }

    if (!trackId.isNull())
    {
        constexpr size_t kMaxTrackedColors = 256;
        while (infoByTrack.size() >= kMaxTrackedColors && !trackOrder.empty())
        {
            if (const auto oldIt = infoByTrack.find(trackOrder.front()); oldIt != infoByTrack.end())
            {
                activeIds.erase(oldIt->second.id);
                infoByTrack.erase(oldIt);
            }
            trackOrder.pop_front();
        }
        releaseExpiredRetired(nowUs);

        // Re-link to a recently-retired track at the same position (e.g., stopped -> moved again).
        constexpr int64_t kSpatialReacquireWindowUs = 30000000LL; // 30 s
        uint64_t reacquiredId = 0;
        float bestIou = 0.40F;
        auto bestRetiredIt = retiredIds.end();
        for (auto rIt = retiredIds.begin(); rIt != retiredIds.end(); ++rIt)
        {
            if ((nowUs - rIt->retiredAtUs) <= kSpatialReacquireWindowUs &&
                rIt->objectTypeId == detection.objectTypeId)
            {
                const float iou = normalizedBoxIoU(rIt->lastBox, detection.boundingBox);
                if (iou >= bestIou)
                {
                    bestIou = iou;
                    bestRetiredIt = rIt;
                }
            }
        }
        if (bestRetiredIt != retiredIds.end())
        {
            reacquiredId = bestRetiredIt->id;
            retiredIds.erase(bestRetiredIt);
        }

        if (reacquiredId > 0)
        {
            info.id = reacquiredId;
        }
        else
        {
            uint64_t lowestId = 1;
            while (activeIds.count(lowestId))
                ++lowestId;
            info.id = lowestId;
            activeIds.insert(info.id);
        }
        infoByTrack.emplace(trackId, info);
        trackOrder.push_back(trackId);
    }

    return info;
}

DeviceAgent::DeviceAgent(Engine* engine, const nx::sdk::IDeviceInfo* deviceInfo) noexcept
    :
    ConsumingDeviceAgent(deviceInfo, NX_DEBUG_ENABLE_OUTPUT),
    m_engine(engine)
{
    const char* deviceId = deviceInfo ? deviceInfo->id() : nullptr;
    m_cameraPhaseHash = (deviceId && deviceId[0] != '\0')
        ? std::hash<std::string>{}(deviceId)
        : reinterpret_cast<uintptr_t>(this);
    m_workerThread = std::thread(&DeviceAgent::workerLoop, this);
}

DeviceAgent::~DeviceAgent() noexcept
{
    stopWorker();
}

void DeviceAgent::finalize()
{
    stopWorker();
    ConsumingDeviceAgent::finalize();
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
            },
            {
                "id": ")json" + StoppedObject::kType + R"json(",
                "name": ")json" + StoppedObject::kName + R"json("
            }
        ],
        "objectTypes": [
            {
                "id": ")json" + kObjectObjectType + R"json(",
                "name": "Object",
                "attributes": [
                    { "name": "ID", "type": "String" },
                    { "name": "Type", "type": "String" },
                    { "name": "Movement", "type": "String" }
                ]
            }
        ]
    },
   "supportedTypes": [
        {
            "objectTypeId": ")json" + kPersonObjectType + R"json(",
            "attributes": [ "ID", "Movement" ]
        },
        {
            "objectTypeId": ")json" + kVehicleObjectType + R"json(",
            "attributes": [ "ID", "Type", "Movement" ]
        },
        {
            "objectTypeId": ")json" + kAnimalObjectType + R"json(",
            "attributes": [ "ID", "Type", "Movement" ]
        },
        {
            "objectTypeId": ")json" + kObjectObjectType + R"json(",
            "attributes": [ "ID", "Type", "Movement" ]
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
        },
        {
            "eventTypeId": ")json" + StoppedObject::kType + R"json("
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
    if (!videoFrame)
        return true;

    if (!m_loggedFirstFrame.exchange(true, std::memory_order_acq_rel))
    {
        NX_PRINT << "First video frame received: "
                 << videoFrame->width() << "x" << videoFrame->height()
                 << " planes=" << videoFrame->planeCount()
                 << " ts=" << videoFrame->timestampUs()
                 << " modelType=" << m_activeModelType.load(std::memory_order_acquire)
                 << " globalEnabled=" << (m_engine && m_engine->isGlobalProcessingEnabled() ? "true" : "false");
    }

    if (!m_activeForProcessing.load(std::memory_order_acquire) ||
        !m_engine || !m_engine->isGlobalProcessingEnabled())
        return true;

    if (!m_loggedFirstActiveFrame.exchange(true, std::memory_order_acq_rel))
    {
        NX_PRINT << "First active frame for processing: "
                 << videoFrame->width() << "x" << videoFrame->height()
                 << " modelType=" << m_activeModelType.load(std::memory_order_acquire)
                 << " engine=" << (m_activeIsEdgeTpu.load(std::memory_order_acquire) ? "EdgeTPU" : "LiteRT");
    }

    if (m_terminated.load(std::memory_order_acquire))
    {
        if (!m_terminatedPrevious.exchange(true, std::memory_order_acq_rel))
        {
            reportCriticalError(
                "Plugin is in broken state.",
                "Disable the plugin.");
        }
        return true;
    }

    {
        std::lock_guard<std::mutex> queueLock(m_queueMutex);
        recordMotionMetadataLocked(videoFrame.get());
        bufferFrameLocked(videoFrame.get(), m_nextEnqueueFrameIndex++);
        m_newestFrameTimestampUs = videoFrame->timestampUs();
    }
    m_queueCv.notify_one();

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
    int64_t frameTimestampUs,
    const PendingMotionPacket* motionPacket,
    bool hasSeenMotionMetadata,
    int64_t latestMotionTimestampUs,
    NormalizedCropRoi* outMotionRoi,
    std::vector<uint8_t>* outMotionMask,
    bool* outResetMotionHistory,
    SkipReason* outSkipReason) const noexcept
{
    auto setSkip = [&](SkipReason reason) {
        if (outSkipReason)
            *outSkipReason = reason;
    };

    auto skipOrRefreshIdleTrack = [&](SkipReason reason, bool resetHistory) {
        if (m_objectDetectionProcessor && m_objectDetectionProcessor->hasActiveTracks())
        {
            const int64_t idleRefreshIntervalUs = std::min<int64_t>(
                1000000LL,
                std::max<int64_t>(
                    500000LL,
                    (static_cast<int64_t>(m_config->minIntervalBetweenTracks.count()) * 1000000LL) / 4));
            if (m_lastInferenceTimestampUs == 0 ||
                (frameTimestampUs - m_lastInferenceTimestampUs) >= idleRefreshIntervalUs)
            {
                if (outMotionRoi) *outMotionRoi = {};
                if (outMotionMask) outMotionMask->clear();
                setSkip(SkipReason::none);
                return true;
            }
        }
        if (resetHistory && outResetMotionHistory)
            *outResetMotionHistory = true;
        setSkip(reason);
        return false;
    };

    if (m_nextInferenceTimestampUs > 0 && frameTimestampUs < m_nextInferenceTimestampUs)
    {
        setSkip(m_emptyDetectionStreak >= 3 ? SkipReason::backoff : SkipReason::fpsCap);
        return false;
    }

    if (motionPacket)
    {
        if (motionPacket->isEmpty)
        {
            if (m_config->minMotionPercentage <= 0.0F)
            {
                if (outMotionRoi) *outMotionRoi = {};
                if (outMotionMask) outMotionMask->clear();
                setSkip(SkipReason::none);
                return true;
            }
            return skipOrRefreshIdleTrack(SkipReason::noMotion, true);
        }

        const float motionPct = motionPacket->motionPct;
        if (motionPct < m_config->minMotionPercentage ||
            motionPct > m_config->maxMotionPercentage ||
            (m_config->minMotionPercentage > 0.0F && motionPct <= 0.0F))
        {
            return skipOrRefreshIdleTrack(SkipReason::noMotion, true);
        }

        if (outMotionMask)
            *outMotionMask = motionPacket->motionMask;
        if (outMotionMask && !m_previousMotionMask.empty() && *outMotionMask == m_previousMotionMask)
        {
            return skipOrRefreshIdleTrack(SkipReason::identicalMask, false);
        }

        if (outMotionRoi)
            *outMotionRoi = motionPacket->motionRoi;
        setSkip(SkipReason::none);
        return true;
    }

    // If this stream produces IMotionMetadataPackets and the motion watermark has already
    // passed this frame without any motion packet near it, treat it as no-motion when
    // minMotionPercentage > 0.
    if (hasSeenMotionMetadata &&
        frameTimestampUs <= latestMotionTimestampUs &&
        m_config->minMotionPercentage > 0.0F)
    {
        return skipOrRefreshIdleTrack(SkipReason::noMotion, true);
    }

    // No IMotionMetadataPacket on this stream (e.g., Virtual Camera, Motion Detection disabled,
    // or motion lag fallback timeout): run full-frame inference paced by detectionFrequencyFps.
    if (outMotionRoi) *outMotionRoi = {};
    if (outMotionMask) outMotionMask->clear();
    setSkip(SkipReason::none);
    return true;
}

void DeviceAgent::recordMotionMetadataLocked(const IUncompressedVideoFrame* nxFrame) noexcept
{
    if (!nxFrame)
        return;

    const Ptr<IList<IMetadataPacket>> metadataPacketList = nxFrame->metadataList();
    if (!metadataPacketList)
        return;

    const int64_t frameTs = nxFrame->timestampUs();
    const int metadataPacketCount = metadataPacketList->count();
    for (int i = 0; i < metadataPacketCount; ++i)
    {
        const auto metadataPacket = metadataPacketList->at(i);
        const auto motionPacket = metadataPacket->queryInterface<IMotionMetadataPacket>();
        if (!motionPacket)
            continue;

        const int64_t motionTs = motionPacket->timestampUs() > 0
            ? motionPacket->timestampUs()
            : frameTs;
        m_hasSeenMotionMetadata = true;
        if (motionTs > m_latestMotionTimestampUs)
            m_latestMotionTimestampUs = motionTs;

        if (!m_loggedMotionLag && motionTs < frameTs)
        {
            m_loggedMotionLag = true;
            NX_PRINT << "Motion metadata lag detected: "
                     << ((frameTs - motionTs) / 1000.0)
                     << " ms (delaying frame drain to stay synchronized)";
        }

        PendingMotionPacket pending;
        pending.timestampUs = motionTs;
        pending.isEmpty = motionPacket->isEmpty();
        if (!pending.isEmpty)
        {
            pending.motionPct = calcMotionStats(
                motionPacket.get(),
                m_queueConfiguredRoiBounds,
                &pending.motionRoi,
                &pending.motionMask);
        }

        if (!m_pendingMotion.empty() && m_pendingMotion.back().timestampUs == motionTs)
        {
            m_pendingMotion.back() = std::move(pending);
        }
        else
        {
            m_pendingMotion.push_back(std::move(pending));
            constexpr size_t kMaxPendingMotion = 120;
            while (m_pendingMotion.size() > kMaxPendingMotion)
                m_pendingMotion.pop_front();
        }
    }
}

void DeviceAgent::bufferFrameLocked(const IUncompressedVideoFrame* nxFrame, int64_t frameIndex) noexcept
{
    if (!nxFrame || nxFrame->planeCount() < 3)
        return;

    const int w = nxFrame->width();
    const int h = nxFrame->height();
    const int yStride = nxFrame->lineSize(0);
    const int uStride = nxFrame->lineSize(1);
    const int vStride = nxFrame->lineSize(2);
    const uint8_t* yPtr = reinterpret_cast<const uint8_t*>(nxFrame->data(0));
    const uint8_t* uPtr = reinterpret_cast<const uint8_t*>(nxFrame->data(1));
    const uint8_t* vPtr = reinterpret_cast<const uint8_t*>(nxFrame->data(2));
    if (!yPtr || !uPtr || !vPtr || yStride < w || uStride <= 0 || vStride <= 0)
        return;

    const int chromaH = (h + 1) / 2;
    const size_t yBytes = static_cast<size_t>(yStride) * h;
    const size_t uBytes = static_cast<size_t>(uStride) * chromaH;
    const size_t vBytes = static_cast<size_t>(vStride) * chromaH;

    constexpr size_t kMaxBufferedFrames = 60;
    while (m_frameBuffer.size() >= kMaxBufferedFrames)
    {
        if (m_recycledFrameBuffers.size() < kMaxBufferedFrames)
            m_recycledFrameBuffers.push_back(std::move(m_frameBuffer.front()));
        m_frameBuffer.pop_front();
    }

    BufferedYuvFrame buf;
    if (!m_recycledFrameBuffers.empty())
    {
        buf = std::move(m_recycledFrameBuffers.back());
        m_recycledFrameBuffers.pop_back();
    }

    buf.width = w;
    buf.height = h;
    buf.timestampUs = nxFrame->timestampUs();
    buf.frameIndex = frameIndex;
    buf.yStride = yStride;
    buf.uStride = uStride;
    buf.vStride = vStride;
    buf.yData.assign(yPtr, yPtr + yBytes);
    buf.uData.assign(uPtr, uPtr + uBytes);
    buf.vData.assign(vPtr, vPtr + vBytes);
    buf.enqueuedAt = std::chrono::steady_clock::now();
    m_frameBuffer.push_back(std::move(buf));
}

std::optional<DeviceAgent::PendingMotionPacket> DeviceAgent::findMotionForFrameLocked(
    int64_t frameTimestampUs) noexcept
{
    constexpr int64_t kMotionMatchToleranceUs = 150000LL; // 150 ms
    while (!m_pendingMotion.empty() &&
           m_pendingMotion.front().timestampUs < frameTimestampUs - kMotionMatchToleranceUs)
    {
        m_pendingMotion.pop_front();
    }

    const PendingMotionPacket* best = nullptr;
    int64_t bestDiff = kMotionMatchToleranceUs;
    for (const auto& entry : m_pendingMotion)
    {
        const int64_t diff = std::abs(entry.timestampUs - frameTimestampUs);
        if (diff <= bestDiff)
        {
            bestDiff = diff;
            best = &entry;
        }
    }
    return best ? std::optional<PendingMotionPacket>(*best) : std::nullopt;
}

bool DeviceAgent::isFrontFrameReadyLocked(std::chrono::steady_clock::time_point now) const noexcept
{
    if (m_frameBuffer.empty())
        return false;

    constexpr int64_t kMaxMotionWaitUs = 1500000LL;        // 1.5 s max lag wait
    constexpr int64_t kStartupNoMotionGraceUs = 500000LL; // 0.5 s grace when no motion metadata seen
    constexpr size_t kMaxBufferedFrames = 60;

    if (m_frameBuffer.size() >= kMaxBufferedFrames)
        return true;

    const BufferedYuvFrame& front = m_frameBuffer.front();
    const int64_t ageByStreamUs = m_newestFrameTimestampUs - front.timestampUs;
    const int64_t ageByWallUs = std::chrono::duration_cast<std::chrono::microseconds>(
        now - front.enqueuedAt).count();
    const int64_t ageUs = std::max(ageByStreamUs, ageByWallUs);

    if (m_hasSeenMotionMetadata)
        return front.timestampUs <= m_latestMotionTimestampUs || ageUs >= kMaxMotionWaitUs;

    return ageUs >= kStartupNoMotionGraceUs;
}

void DeviceAgent::reportCriticalError(
    const std::string& caption,
    const std::string& description) noexcept
{
    NX_PRINT << "ERROR: " << caption << " " << description;
    pushIntegrationDiagnosticEvent(
        IIntegrationDiagnosticEvent::Level::error,
        caption,
        description);
}

void DeviceAgent::reportTelemetryIfDue() noexcept
{
    const int intervalSec = m_engine ? m_engine->telemetryIntervalSec()
        : (m_config ? m_config->telemetryIntervalSec : 0);
    if (!m_config || intervalSec <= 0)
        return;

    const auto now = std::chrono::steady_clock::now();
    if (m_telemetry.lastReportTime.time_since_epoch().count() == 0)
    {
        m_telemetry.lastReportTime = now;
        return;
    }

    const double elapsedSec = std::chrono::duration<double>(now - m_telemetry.lastReportTime).count();
    if (elapsedSec < static_cast<double>(intervalSec))
        return;

    const double effFps = elapsedSec > 0.0 ? (static_cast<double>(m_telemetry.inferencesRun) / elapsedSec) : 0.0;
    const double avgMs = m_telemetry.inferencesRun > 0
        ? (static_cast<double>(m_telemetry.totalInferenceUs) / static_cast<double>(m_telemetry.inferencesRun) / 1000.0)
        : 0.0;
    const double maxMs = static_cast<double>(m_telemetry.maxInferenceUs) / 1000.0;
    const double avgLagMs = m_telemetry.framesReceived > 0
        ? (static_cast<double>(m_telemetry.totalLagUs) / static_cast<double>(m_telemetry.framesReceived) / 1000.0)
        : 0.0;
    const double maxLagMs = static_cast<double>(m_telemetry.maxLagUs) / 1000.0;
    const double totalFrames = static_cast<double>(std::max<int64_t>(1, m_telemetry.framesReceived));
    std::string accel = "CPU/XNNPACK";
    if (m_config->accelerator == Accelerator::edgetpu)
    {
        accel = "EdgeTPU";
        if (!m_edgeTpuDeviceInfo.empty())
            accel += " (" + m_edgeTpuDeviceInfo + ", perf=" + m_config->edgetpuPerformance + ")";
        else
            accel += " (perf=" + m_config->edgetpuPerformance + ")";
    }

    NX_OUTPUT << "Telemetry [" << accel << "]: "
              << "frames=" << m_telemetry.framesReceived
              << ", inferences=" << m_telemetry.inferencesRun
              << " (motionRoi=" << m_telemetry.inferencesMotionRoi
              << ", fullFrame=" << m_telemetry.inferencesFullFrame
              << ", " << effFps << " fps, avg=" << avgMs << " ms, max=" << maxMs << " ms)"
              << ", skip={fpsCap=" << (100.0 * m_telemetry.skippedFpsCap / totalFrames) << "%"
              << ", backoff=" << (100.0 * m_telemetry.skippedBackoff / totalFrames) << "%"
              << ", noMotion=" << (100.0 * m_telemetry.skippedNoMotion / totalFrames) << "%"
              << ", sameMask=" << (100.0 * m_telemetry.skippedIdenticalMask / totalFrames) << "%"
              << ", backpressure=" << (100.0 * m_telemetry.skippedBackpressure / totalFrames) << "%}"
              << ", queue=" << m_telemetry.lastQueueDepth
              << ", lag={avg=" << avgLagMs << " ms, max=" << maxLagMs << " ms}";

    m_telemetry.reset(now);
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

void DeviceAgent::stopWorker() noexcept
{
    {
        std::lock_guard<std::mutex> queueLock(m_queueMutex);
        m_stopWorker = true;
    }
    m_queueCv.notify_all();
    if (m_workerThread.joinable())
        m_workerThread.join();
}

void DeviceAgent::applyPendingConfig(
    const std::shared_ptr<const Config>& newConfig,
    const std::optional<NormalizedCropRoi>& newRoiBounds,
    uint64_t engineSettingsGen,
    std::string edgeTpuInfo) noexcept
{
    using namespace std::string_literals;

    std::lock_guard<std::mutex> lock(m_processingMutex);
    try
    {
        m_detectionFrequencyFps = newConfig ? newConfig->maxInferenceFps : Config::Default::kDetectionFrequencyFps;
        m_nextInferenceTimestampUs = 0;
        m_lastInferenceTimestampUs = 0;
        m_emptyDetectionStreak = 0;
        m_previousMotionMask.clear();
        m_lastFrameTimestampUs.reset();
        m_telemetry.reset();
        m_trackColorAssigner.reset();
        m_engineSettingsGeneration = engineSettingsGen;
        m_edgeTpuDeviceInfo = std::move(edgeTpuInfo);
        m_configuredRoiBounds = newRoiBounds;

        if (newConfig)
        {
            Config adjusted(*newConfig);
            adjusted.fps = m_fps;
            m_config = std::make_shared<const Config>(std::move(adjusted));
        }
        else
        {
            m_config = nullptr;
        }

        if (!m_config || m_config->modelType == ModelType::none)
        {
            m_objectDetectionProcessor.reset();
        }
        else if (!m_objectDetectionProcessor)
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
        reportCriticalError(
            "Error loading plugin.",
            "Error loading plugin: "s + e.what());
        m_terminated.store(true, std::memory_order_release);
        m_activeForProcessing.store(false, std::memory_order_release);
        m_config = nullptr;
    }
}

void DeviceAgent::workerLoop() noexcept
{
    constexpr size_t kMaxBufferedFrames = 60;

    while (true)
    {
        BufferedYuvFrame buffered;
        std::optional<PendingMotionPacket> matchedMotion;
        bool hasSeenMotion = false;
        int64_t latestMotionTs = 0;
        bool hasPendingConfig = false;
        std::shared_ptr<const Config> pendingConfig;
        std::optional<NormalizedCropRoi> pendingRoiBounds;
        uint64_t pendingEngineGen = 0;
        std::string pendingEdgeTpuInfo;

        {
            std::unique_lock<std::mutex> queueLock(m_queueMutex);
            while (!m_stopWorker &&
                   !m_hasPendingConfig &&
                   !isFrontFrameReadyLocked(std::chrono::steady_clock::now()))
            {
                if (m_frameBuffer.empty())
                    m_queueCv.wait(queueLock);
                else
                    m_queueCv.wait_for(queueLock, std::chrono::milliseconds(50));
            }

            if (m_stopWorker)
                break;

            if (m_hasPendingConfig)
            {
                hasPendingConfig = true;
                pendingConfig = std::move(m_pendingConfig);
                pendingRoiBounds = m_pendingRoiBounds;
                pendingEngineGen = m_pendingEngineSettingsGen;
                pendingEdgeTpuInfo = std::move(m_pendingEdgeTpuDeviceInfo);
                m_hasPendingConfig = false;
            }
            else
            {
                buffered = std::move(m_frameBuffer.front());
                m_frameBuffer.pop_front();
                matchedMotion = findMotionForFrameLocked(buffered.timestampUs);
                hasSeenMotion = m_hasSeenMotionMetadata;
                latestMotionTs = m_latestMotionTimestampUs;
            }
        }

        if (hasPendingConfig)
        {
            applyPendingConfig(
                pendingConfig,
                pendingRoiBounds,
                pendingEngineGen,
                std::move(pendingEdgeTpuInfo));
            continue;
        }

        processBufferedFrame(
            buffered,
            matchedMotion ? &(*matchedMotion) : nullptr,
            hasSeenMotion,
            latestMotionTs);

        {
            std::lock_guard<std::mutex> queueLock(m_queueMutex);
            if (m_recycledFrameBuffers.size() < kMaxBufferedFrames)
                m_recycledFrameBuffers.push_back(std::move(buffered));
        }
    }
}

void DeviceAgent::processBufferedFrame(
    BufferedYuvFrame& buffered,
    const PendingMotionPacket* motionPacket,
    bool hasSeenMotionMetadata,
    int64_t latestMotionTimestampUs) noexcept
{
    using namespace std::chrono;

    std::lock_guard<std::mutex> lock(m_processingMutex);
    if (m_terminated.load(std::memory_order_acquire) ||
        buffered.width <= 0 || buffered.height <= 0 ||
        !m_objectDetectionProcessor ||
        !m_engine || !m_engine->isGlobalProcessingEnabled() ||
        !m_config || m_config->modelType == ModelType::none)
    {
        return;
    }

    if (m_objectDetectionProcessor->isTerminated())
    {
        m_terminated.store(true, std::memory_order_release);
        return;
    }

    const uint64_t engineGen = m_engine->settingsGeneration();
    if (engineGen != m_engineSettingsGeneration)
    {
        m_engineSettingsGeneration = engineGen;
        Config updated(*m_config);
        updated.threadCount = m_engine->threadCount();
        updated.edgetpuPerformance = m_engine->edgetpuPerformance();
        updated.telemetryIntervalSec = m_engine->telemetryIntervalSec();
        m_config = std::make_shared<const Config>(std::move(updated));
        try
        {
            m_objectDetectionProcessor->setConfig(m_config);
        }
        catch (const std::exception& e)
        {
            reportCriticalError("Error updating global settings.", e.what());
            m_terminated.store(true, std::memory_order_release);
            return;
        }
    }

    ++m_frameIndex;

    Frame frame(
        buffered.width,
        buffered.height,
        buffered.timestampUs,
        m_frameIndex,
        buffered.yData.data(),
        buffered.yStride,
        buffered.uData.data(),
        buffered.uStride,
        buffered.vData.data(),
        buffered.vStride);

    if (m_frameIndex == 0)
        m_fpsChangeTimestampUs = frame.timestampUs;

    if (!m_lastFrameTimestampUs && m_nextInferenceTimestampUs == 0)
    {
        const int64_t baseIntervalUs = 1000000LL / std::max(1, m_detectionFrequencyFps);
        m_nextInferenceTimestampUs = frame.timestampUs +
            static_cast<int64_t>(m_cameraPhaseHash % static_cast<uint64_t>(baseIntervalUs));
    }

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
            m_lastInferenceTimestampUs = 0;
            m_emptyDetectionStreak = 0;
            m_previousMotionMask.clear();
            m_trackColorAssigner.reset();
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
                reportCriticalError("Stream discontinuity error.", e.what());
                m_terminated.store(true, std::memory_order_release);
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

    ++m_telemetry.framesReceived;

    bool resetMotionHistory = false;
    SkipReason skipReason = SkipReason::none;
    const bool detectObjects = needToDetectObjects(
        frame.timestampUs,
        motionPacket,
        hasSeenMotionMetadata,
        latestMotionTimestampUs,
        &frame.motionRoi,
        &m_currentMotionMask,
        &resetMotionHistory,
        &skipReason);

    if (detectObjects)
    {
        m_previousMotionMask.swap(m_currentMotionMask);
    }
    else
    {
        switch (skipReason)
        {
            case SkipReason::fpsCap: ++m_telemetry.skippedFpsCap; break;
            case SkipReason::backoff: ++m_telemetry.skippedBackoff; break;
            case SkipReason::noMotion: ++m_telemetry.skippedNoMotion; break;
            case SkipReason::identicalMask: ++m_telemetry.skippedIdenticalMask; break;
            case SkipReason::none: break;
        }
        if (resetMotionHistory)
        {
            m_previousMotionMask.clear();
            m_emptyDetectionStreak = 0;
        }
    }

    ObjectDetectionProcessor::Result objectDetectionResult;
    const auto inferStart = high_resolution_clock::now();
    try
    {
        objectDetectionResult = m_objectDetectionProcessor->run(frame, detectObjects);
    }
    catch (const FrameProcessingError& e)
    {
        reportCriticalError("Frame processing error.", e.what());
        m_terminated.store(true, std::memory_order_release);
        return;
    }

    if (detectObjects)
    {
        if (objectDetectionResult.backpressureSkipped)
        {
            ++m_telemetry.skippedBackpressure;
            // Clear previous motion mask so the next frame retries inference.
            m_previousMotionMask.clear();
        }
        else
        {
            if (m_telemetry.inferencesRun == 0)
            {
                NX_PRINT << "First inference ran: detections="
                         << objectDetectionResult.detections.size();
            }
            const int64_t inferUs = duration_cast<microseconds>(
                high_resolution_clock::now() - inferStart).count();
            ++m_telemetry.inferencesRun;
            m_lastInferenceTimestampUs = frame.timestampUs;
            if (!frame.motionRoi.isFullFrame())
                ++m_telemetry.inferencesMotionRoi;
            else
                ++m_telemetry.inferencesFullFrame;
            m_telemetry.totalInferenceUs += inferUs;
            m_telemetry.maxInferenceUs = std::max(m_telemetry.maxInferenceUs, inferUs);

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
    }

    reportTelemetryIfDue();

    try
    {
        int64_t newestTs = frame.timestampUs;
        size_t queueDepth = 0;
        {
            std::lock_guard<std::mutex> queueLock(m_queueMutex);
            newestTs = m_newestFrameTimestampUs;
            queueDepth = m_frameBuffer.size();
        }
        const int64_t lagUs = std::max<int64_t>(0, newestTs - frame.timestampUs);
        m_telemetry.totalLagUs += lagUs;
        m_telemetry.maxLagUs = std::max(m_telemetry.maxLagUs, lagUs);
        m_telemetry.lastQueueDepth = queueDepth;
        const int64_t packetDurationUs = std::min<int64_t>(
            2000000LL,
            (1000000LL / std::max(1, m_detectionFrequencyFps)) + lagUs);
        m_trackColorAssigner.pruneInactive(
            frame.timestampUs,
            [&](const nx::sdk::Uuid& id) { return m_objectDetectionProcessor->isTrackActive(id); });
        const MetadataPacketList metadataPacketList =
            convertObjectDetectionResultToMetadataPacketList(
                objectDetectionResult,
                frame.timestampUs,
                packetDurationUs,
                &m_trackColorAssigner);

        pushMetadataPackets(metadataPacketList);
    }
    catch (const std::exception& e)
    {
        reportCriticalError("Metadata sending error.", e.what());
        m_terminated.store(true, std::memory_order_release);
    }
}

RoiLineList DeviceAgent::parseLinesSettings()
{
    using namespace settings::roi_line;

    RoiLineList result;
    const auto allSettings = currentSettings();

    for (int i = 1; i <= RoiLine::kMaxCount; ++i)
    {
        const auto it = allSettings.find(polyline::name(i));
        if (it == allSettings.end() || it->second.empty())
            continue;
        const auto roiLine = convertJsonStringToRoiLinePtr(it->second);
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
    const auto allSettings = currentSettings();
    auto findOrEmpty = [&](const std::string& key) -> std::string {
        const auto it = allSettings.find(key);
        return it != allSettings.end() ? it->second : std::string{};
    };

    for (int i = 1; i <= RoiArea::kMaxCount; ++i)
    {
        const std::string jsonString = findOrEmpty(polygon::name(i));
        if (jsonString.empty())
            continue;
        const auto roiArea = convertJsonStringToRoiAreaPtr(jsonString);
        if (roiArea)
        {
            roiArea->index = i;

            const std::string detectionsEnabled = findOrEmpty(
                settingPrefix(i) + "DetectionsEnabled");

            roiArea->entranceDetectionEnabled =
                detectionsEnabled.find("EntranceDetectionEnabled") != std::string::npos;

            roiArea->exitDetectionEnabled =
                detectionsEnabled.find("ExitDetectionEnabled") != std::string::npos;

            roiArea->appearanceDetectionEnabled =
                detectionsEnabled.find("AppearanceDetectionEnabled") != std::string::npos;

            roiArea->disappearanceDetectionEnabled =
                detectionsEnabled.find("DisappearanceDetectionEnabled") != std::string::npos;

            roiArea->loiteringDetectionEnabled =
                detectionsEnabled.find("LoiteringDetectionEnabled") != std::string::npos;

            roiArea->crossingEnabled =
                detectionsEnabled.find("CrossingEnabled") != std::string::npos;

            const std::string sensStr = findOrEmpty(detection_sensitivity::name(i));
            roiArea->detectionSensitivity = sensStr.empty()
                ? detection_sensitivity::kDefault
                : std::clamp(std::stof(sensStr) / 100.0F, 0.01F, 1.0F);

            const std::string loitStr = findOrEmpty(loitering_detection_duration::name(i));
            roiArea->loiteringDetectionDuration = loitStr.empty()
                ? loitering_detection_duration::kDefault
                : seconds(std::max(1, std::stoi(loitStr)));

            result.push_back(roiArea);
        }
    }
    return result;
}

void DeviceAgent::parseSettings() noexcept
{
    m_terminated = false;
    m_terminatedPrevious = false;
    try
    {
        const auto allSettings = currentSettings();
        auto findOrEmpty = [&](const std::string& key) -> std::string {
            const auto it = allSettings.find(key);
            return it != allSettings.end() ? it->second : std::string{};
        };

        const auto parseIntOrDefault = [&](const char* key, int defVal) {
            const std::string val = findOrEmpty(key);
            return val.empty() ? defVal : std::stoi(val);
        };
        const auto parseFloatOrDefault = [&](const char* key, float defVal) {
            const std::string val = findOrEmpty(key);
            return val.empty() ? defVal : std::stof(val);
        };
        const auto parseBoolOrDefault = [&](const char* key, bool defVal) {
            const std::string val = findOrEmpty(key);
            return val.empty() ? defVal : toBool(val);
        };

        const float minDetectionConfidence = std::clamp(
            parseFloatOrDefault("minDetectionConfidence", Config::Default::kMinDetectionConfidence * 100.0F) / 100.0F,
            0.0F, 1.0F);
        const bool detectPerson = parseBoolOrDefault("detectPerson", Config::Default::kDetectPerson);
        const bool detectVehicle = parseBoolOrDefault("detectVehicle", Config::Default::kDetectVehicle);
        const bool detectAnimal = parseBoolOrDefault("detectAnimal", Config::Default::kDetectAnimal);
        const bool detectObject = parseBoolOrDefault("detectObject", Config::Default::kDetectObject);
        const float minPersonConfidence = std::clamp(
            parseFloatOrDefault("minPersonConfidence", minDetectionConfidence * 100.0F) / 100.0F,
            0.0F, 1.0F);
        const float minVehicleConfidence = std::clamp(
            parseFloatOrDefault("minVehicleConfidence", minDetectionConfidence * 100.0F) / 100.0F,
            0.0F, 1.0F);
        const float minAnimalConfidence = std::clamp(
            parseFloatOrDefault("minAnimalConfidence", minDetectionConfidence * 100.0F) / 100.0F,
            0.0F, 1.0F);
        const float minObjectConfidence = std::clamp(
            parseFloatOrDefault("minObjectConfidence", minDetectionConfidence * 100.0F) / 100.0F,
            0.0F, 1.0F);
        float minObjectWidth = Config::Default::kMinObjectWidth;
        float minObjectHeight = Config::Default::kMinObjectHeight;
        float maxObjectWidth = Config::Default::kMaxObjectWidth;
        float maxObjectHeight = Config::Default::kMaxObjectHeight;
        const std::string sizeConstraintsJsonStr = settingValue("objectSizeConstraints");
        if (!sizeConstraintsJsonStr.empty())
        {
            std::string parseErr;
            const auto constraintsJson = nx::kit::Json::parse(sizeConstraintsJsonStr, parseErr);
            if (parseErr.empty() && constraintsJson.is_object())
            {
                const auto& minArr = constraintsJson["minimum"].array_items();
                const auto& maxArr = constraintsJson["maximum"].array_items();
                if (minArr.size() >= 2 && maxArr.size() >= 2)
                {
                    minObjectWidth = std::clamp(static_cast<float>(minArr[0].number_value()), 0.0F, 1.0F);
                    minObjectHeight = std::clamp(static_cast<float>(minArr[1].number_value()), 0.0F, 1.0F);
                    maxObjectWidth = std::clamp(static_cast<float>(maxArr[0].number_value()), minObjectWidth, 1.0F);
                    maxObjectHeight = std::clamp(static_cast<float>(maxArr[1].number_value()), minObjectHeight, 1.0F);
                }
            }
        }
        const bool ignoreStationaryObjects = parseBoolOrDefault(
            "ignoreStationaryObjects", Config::Default::kIgnoreStationaryObjects);
        const seconds stationaryDuration = seconds(std::clamp(
            parseIntOrDefault("stationaryDurationSec", (int) Config::Default::kStationaryDuration.count()),
            1, 3600));
        const float boxSmoothingFactor = std::clamp(
            parseFloatOrDefault("boxSmoothingPct", Config::Default::kBoxSmoothingFactor * 100.0F) / 100.0F,
            0.0F, 0.90F);
        const int telemetryIntervalSec = m_engine
            ? m_engine->telemetryIntervalSec()
            : Config::Default::kTelemetryIntervalSec;
        const int threadCount = m_engine
            ? m_engine->threadCount()
            : Config::Default::kThreadCount;

        const int detectionFrequencyFps = std::max(
            1, parseIntOrDefault("detectionFrequencyFps", Config::Default::kDetectionFrequencyFps));

        const float rawMinMotion = std::clamp(
            parseFloatOrDefault("minMotionPercentage", Config::Default::kMinMotionPercentage), 0.0F, 100.0F);
        const float rawMaxMotion = std::clamp(
            parseFloatOrDefault("maxMotionPercentage", Config::Default::kMaxMotionPercentage), 0.0F, 100.0F);
        const float minMotionPercentage = std::min(rawMinMotion, rawMaxMotion);
        const float maxMotionPercentage = std::max(rawMinMotion, rawMaxMotion);
        const bool detectOnlyInRois = parseBoolOrDefault("detectOnlyInRois", false);

        const seconds minIntervalBetweenTracks = seconds(std::max(
            1, parseIntOrDefault("minIntervalBetweenTracks", (int) Config::Default::kMinIntervalBetweenTracks.count())));

        const std::string modelTypeStr = settingValue("modelType");
        ModelType modelType = Config::Default::kModelType;
        if (modelTypeStr == "ssdlite_mobiledet" || modelTypeStr == "ssd_mobiledet")
            modelType = ModelType::ssdliteMobiledet;
        else if (modelTypeStr == "ssd_mobilenet_v2")
            modelType = ModelType::ssdMobilenetV2;
        else if (modelTypeStr == "yolov8")
            modelType = ModelType::yolov8;
        else if (modelTypeStr == "yolov9")
            modelType = ModelType::yolov9;
        else if (modelTypeStr == "yolo26")
            modelType = ModelType::yolo26;

        const std::string acceleratorStr = settingValue("accelerator");
        Accelerator accelerator = Config::Default::kAccelerator;
        if (acceleratorStr == "edgetpu")
            accelerator = Accelerator::edgetpu;
        else
            accelerator = Accelerator::cpu;

        NX_PRINT << "Applying camera settings: modelType="
                 << (modelTypeStr.empty() ? "(default)" : modelTypeStr)
                 << ", engine=" << (accelerator == Accelerator::edgetpu ? "EdgeTPU" : "LiteRT");

        std::string edgetpuPerformance = m_engine ? m_engine->edgetpuPerformance() : std::string{};
        if (edgetpuPerformance.empty())
            edgetpuPerformance = Config::Default::kEdgeTpuPerformance;

        const uint64_t engineSettingsGen = m_engine ? m_engine->settingsGeneration() : 0;

        std::string edgeTpuInfo = (modelType != ModelType::none && accelerator == Accelerator::edgetpu)
            ? getUsbEdgeTpuDeviceInfo()
            : std::string{};

        const std::string modelFile;

        const auto lines = parseLinesSettings();
        const auto areas = parseAreasSettings();

        auto newConfig = std::make_shared<const Config>(Config{
            minDetectionConfidence,
            threadCount,
            detectionFrequencyFps,
            minMotionPercentage,
            maxMotionPercentage,
            detectOnlyInRois,
            minIntervalBetweenTracks,
            modelType,
            accelerator,
            edgetpuPerformance,
            modelFile,
            0.0F,
            lines,
            areas,
            detectPerson,
            detectVehicle,
            detectAnimal,
            detectObject,
            minPersonConfidence,
            minVehicleConfidence,
            minAnimalConfidence,
            minObjectConfidence,
            minObjectWidth,
            minObjectHeight,
            maxObjectWidth,
            maxObjectHeight,
            ignoreStationaryObjects,
            stationaryDuration,
            boxSmoothingFactor,
            telemetryIntervalSec,
        });
        const auto newRoiBounds = computeConfiguredRoiBounds(*newConfig);

        m_terminated.store(false, std::memory_order_release);
        m_terminatedPrevious.store(false, std::memory_order_release);
        m_activeModelType.store(static_cast<int>(modelType), std::memory_order_release);
        m_activeIsEdgeTpu.store(accelerator == Accelerator::edgetpu, std::memory_order_release);
        m_activeForProcessing.store(modelType != ModelType::none, std::memory_order_release);

        {
            std::lock_guard<std::mutex> queueLock(m_queueMutex);
            m_pendingConfig = std::move(newConfig);
            m_pendingRoiBounds = newRoiBounds;
            m_pendingEngineSettingsGen = engineSettingsGen;
            m_pendingEdgeTpuDeviceInfo = std::move(edgeTpuInfo);
            m_hasPendingConfig = true;
            m_frameBuffer.clear();
            m_pendingMotion.clear();
            m_hasSeenMotionMetadata = false;
            m_latestMotionTimestampUs = 0;
            m_newestFrameTimestampUs = 0;
            m_loggedMotionLag = false;
            m_queueConfiguredRoiBounds = newRoiBounds;
        }
        m_queueCv.notify_one();
    }
    catch (const std::exception& e)
    {
        reportCriticalError(
            "Error loading plugin.",
            "Error loading plugin: "s + e.what());
        m_terminated.store(true, std::memory_order_release);
        m_activeForProcessing.store(false, std::memory_order_release);
    }
}

void DeviceAgent::doSetNeededMetadataTypes(
    Result<void>* /*outResult*/, const IMetadataTypes* /*neededMetadataTypes*/)
{
}

void DeviceAgent::doGetSettingsOnActiveSettingChange(
    Result<const IActiveSettingChangedResponse*>* outResult,
    const IActiveSettingChangedAction* activeSettingChangedAction)
{
    if (!outResult || !activeSettingChangedAction)
        return;

    const char* name = activeSettingChangedAction->activeSettingName();
    if (!name || std::string_view(name) != "accelerator")
        return;

    const auto values = activeSettingChangedAction->settingsValues();
    const char* accelVal = values ? values->value("accelerator") : nullptr;
    const bool showEdgeTpuPerf = accelVal && std::string_view(accelVal) == "edgetpu";

    auto settingsResponse = makePtr<SettingsResponse>();
    settingsResponse->setModel(m_engine->deviceAgentSettingsModelString(showEdgeTpuPerf));
    if (values)
    {
        auto copiedValues = makePtr<StringMap>();
        for (int i = 0; i < values->count(); ++i)
        {
            const char* k = values->key(i);
            const char* v = values->value(i);
            if (k && v)
                copiedValues->setItem(k, v);
        }
        settingsResponse->setValues(copiedValues);
    }

    auto activeResponse = makePtr<ActiveSettingChangedResponse>();
    activeResponse->setSettingsResponse(settingsResponse);
    *outResult = activeResponse.releasePtr();
}

} // namespace nx::vms_server_plugins::analytics::nx_litert_plugin
