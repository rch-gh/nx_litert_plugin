// Copyright 2019-present Network Optix, Inc. Licensed under MPL 2.0: www.mozilla.org/MPL/2.0/

#include "device_agent.h"

#include <bit>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <optional>
#include <sstream>
#include <string>
#include <utility>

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
#include <nx/sdk/analytics/helpers/object_track_title_packet.h>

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

Ptr<ObjectMetadata> buildObjectMetadataForDetection(
    const DetectionPtr& detection,
    int64_t timestampUs,
    DeviceAgent::TrackColorAssigner* colorAssigner)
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
    int confidencePct = static_cast<int>(
        std::lround(std::clamp(detection->confidence, 0.0F, 1.0F) * 100.0F));
    std::string confidenceStr;
    if (colorAssigner)
    {
        const auto visual = colorAssigner->infoFor(*detection, timestampUs);
        if (!visual.confidenceStr.empty())
            confidenceStr = visual.confidenceStr;
        else if (visual.confidencePct >= 0)
            confidencePct = visual.confidencePct;
        if (visual.id > 0)
        {
            objectMetadata->addAttribute(makePtr<Attribute>(
                IAttribute::Type::string,
                "ID",
                visual.idStr.empty() ? std::to_string(visual.id) : visual.idStr));
        }
        objectMetadata->addAttribute(makePtr<Attribute>(
            IAttribute::Type::string,
            "nx.sys.color",
            visual.color));
        objectMetadata->addAttribute(makePtr<Attribute>(
            IAttribute::Type::string,
            "Color",
            visual.colorName));
    }
    objectMetadata->addAttribute(makePtr<Attribute>(
        IAttribute::Type::string,
        "Confidence",
        confidenceStr.empty() ? (std::to_string(confidencePct) + "%") : confidenceStr));

    return objectMetadata;
}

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
        objectMetadataPacket->addItem(buildObjectMetadataForDetection(detection, timestampUs, colorAssigner));
    objectMetadataPacket->setTimestampUs(timestampUs);
    if (durationUs > 0)
        objectMetadataPacket->setDurationUs(durationUs);

    return objectMetadataPacket;
}

MetadataPacketList convertBestShotsToMetadataPacketList(
    const BestShotList& bestShots,
    DeviceAgent::TrackColorAssigner* colorAssigner)
{
    MetadataPacketList result;
    result.reserve(bestShots.size() * 2);
    for (const std::shared_ptr<BestShot>& bestShot: bestShots)
    {
        const nx::sdk::analytics::Rect nxRect = convertRectToNxRect(bestShot->boundingBox);
        const bool hasImage = !bestShot->imageData.empty() && !bestShot->imageDataFormat.empty();
        // When inline cropped imageData is attached, Nx VMS interprets boundingBox relative
        // to that image rather than the full video frame.
        const nx::sdk::analytics::Rect bestShotRect = hasImage
            ? nx::sdk::analytics::Rect(0.0F, 0.0F, 1.0F, 1.0F)
            : nxRect;
        auto objectTrackBestShotPacket = makePtr<ObjectTrackBestShotPacket>(
            bestShot->trackId,
            bestShot->timestampUs,
            bestShotRect
        );
        if (hasImage)
            objectTrackBestShotPacket->setImage(bestShot->imageDataFormat, bestShot->imageData);
        result.push_back(objectTrackBestShotPacket);

        std::string title = "Object";
        int confidencePct = static_cast<int>(
            std::lround(std::clamp(bestShot->confidence, 0.0F, 1.0F) * 100.0F));
        if (colorAssigner && !bestShot->trackId.isNull())
        {
            const auto it = colorAssigner->infoByTrack.find(bestShot->trackId);
            if (it != colorAssigner->infoByTrack.end())
            {
                const auto& info = it->second;
                if (info.objectTypeId == kPersonObjectType)
                    title = "Person";
                else if (info.objectTypeId == kVehicleObjectType)
                    title = "Vehicle";
                else if (info.objectTypeId == kAnimalObjectType)
                    title = "Animal";
                if (info.id > 0)
                    title += " #" + std::to_string(info.id);
                if (info.confidencePct >= 0)
                    confidencePct = info.confidencePct;
            }
        }
        title += " (" + std::to_string(confidencePct) + "%)";

        auto titlePacket = makePtr<ObjectTrackTitlePacket>(
            bestShot->trackId,
            bestShot->timestampUs,
            nxRect,
            title);
        result.push_back(titlePacket);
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
        if (const std::string eventKey = event->key(); !eventKey.empty())
            eventMetadata->setKey(eventKey);
        if (const auto personEvent = std::dynamic_pointer_cast<PersonEvent>(event);
            personEvent && !personEvent->trackId.isNull())
        {
            eventMetadata->setTrackId(personEvent->trackId);
        }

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
        objectDetectionResult.bestShots,
        colorAssigner);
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

static const char* classifyColorName(uint8_t r, uint8_t g, uint8_t b) noexcept
{
    const float rf = static_cast<float>(r) / 255.0F;
    const float gf = static_cast<float>(g) / 255.0F;
    const float bf = static_cast<float>(b) / 255.0F;
    const float maxC = std::max({rf, gf, bf});
    const float minC = std::min({rf, gf, bf});
    const float delta = maxC - minC;
    const float sat = (maxC > 0.0F) ? (delta / maxC) : 0.0F;

    if (maxC < 0.20F)
        return "Black";
    if (sat < 0.16F)
    {
        if (maxC >= 0.78F)
            return "White";
        return "Gray";
    }

    float hue = 0.0F;
    if (delta > 0.0F)
    {
        if (maxC == rf)
            hue = 60.0F * std::fmod((gf - bf) / delta, 6.0F);
        else if (maxC == gf)
            hue = 60.0F * (((bf - rf) / delta) + 2.0F);
        else
            hue = 60.0F * (((rf - gf) / delta) + 4.0F);
        if (hue < 0.0F)
            hue += 360.0F;
    }

    if (hue < 15.0F || hue >= 340.0F)
        return (maxC > 0.70F && sat < 0.55F) ? "Pink" : "Red";
    if (hue < 42.0F)
        return (maxC < 0.55F) ? "Brown" : "Orange";
    if (hue < 70.0F)
        return "Yellow";
    if (hue < 165.0F)
        return "Green";
    if (hue < 205.0F)
        return "Cyan";
    if (hue < 260.0F)
        return "Blue";
    if (hue < 305.0F)
        return "Purple";
    return "Pink";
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
                    it->second.reportedR = detection.domR;
                    it->second.reportedG = detection.domG;
                    it->second.reportedB = detection.domB;
                    it->second.colorSamples = 1;
                    it->second.hasDomColor = true;
                    it->second.color = formatHexRgb(it->second.reportedR, it->second.reportedG, it->second.reportedB);
                    it->second.colorName = classifyColorName(it->second.reportedR, it->second.reportedG, it->second.reportedB);
                }
                else
                {
                    it->second.domR = static_cast<uint8_t>(
                        (static_cast<int>(it->second.domR) * 3 + static_cast<int>(detection.domR) + 2) >> 2);
                    it->second.domG = static_cast<uint8_t>(
                        (static_cast<int>(it->second.domG) * 3 + static_cast<int>(detection.domG) + 2) >> 2);
                    it->second.domB = static_cast<uint8_t>(
                        (static_cast<int>(it->second.domB) * 3 + static_cast<int>(detection.domB) + 2) >> 2);
                    ++it->second.colorSamples;

                    const int dr = static_cast<int>(it->second.domR) - static_cast<int>(it->second.reportedR);
                    const int dg = static_cast<int>(it->second.domG) - static_cast<int>(it->second.reportedG);
                    const int db = static_cast<int>(it->second.domB) - static_cast<int>(it->second.reportedB);
                    const int distSq = dr * dr + dg * dg + db * db;
                    // Stabilize reported color: ignore minor lighting jitter; lock tightly after 5 samples.
                    const int updateThrSq = (it->second.colorSamples >= 5) ? (80 * 80) : (32 * 32);
                    if (distSq > updateThrSq)
                    {
                        it->second.reportedR = it->second.domR;
                        it->second.reportedG = it->second.domG;
                        it->second.reportedB = it->second.domB;
                        it->second.color = formatHexRgb(it->second.reportedR, it->second.reportedG, it->second.reportedB);
                        it->second.colorName = classifyColorName(it->second.reportedR, it->second.reportedG, it->second.reportedB);
                    }
                }
            }
            return it->second;
        }
    }

    TrackVisualInfo info;
    info.objectTypeId = detection.objectTypeId;
    info.lastBox = detection.boundingBox;
    info.confidencePct = static_cast<int>(
        std::lround(std::clamp(detection.confidence, 0.0F, 1.0F) * 100.0F));
    info.confidenceStr = std::to_string(info.confidencePct) + "%";
    if (detection.hasDominantColor)
    {
        info.domR = detection.domR;
        info.domG = detection.domG;
        info.domB = detection.domB;
        info.reportedR = detection.domR;
        info.reportedG = detection.domG;
        info.reportedB = detection.domB;
        info.colorSamples = 1;
        info.hasDomColor = true;
        info.color = formatHexRgb(info.reportedR, info.reportedG, info.reportedB);
        info.colorName = classifyColorName(info.reportedR, info.reportedG, info.reportedB);
    }
    else
    {
        auto& typeIdx = nextIndexByType[detection.objectTypeId];
        const size_t paletteIndex = (baseOffsetForType(detection.objectTypeId) + typeIdx++) % kPaletteSize;
        info.color = kPalette[paletteIndex];
        info.colorName = kPalette[paletteIndex];
    }

    if (!trackId.isNull())
    {
        constexpr size_t kMaxTrackedColors = 256;
        while (infoByTrack.size() >= kMaxTrackedColors && !trackOrder.empty())
        {
            if (const auto oldIt = infoByTrack.find(trackOrder.front()); oldIt != infoByTrack.end())
            {
                activeIdsByType[oldIt->second.objectTypeId].erase(oldIt->second.id);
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
        auto& activeIdsForType = activeIdsByType[detection.objectTypeId];
        for (auto rIt = retiredIds.begin(); rIt != retiredIds.end(); ++rIt)
        {
            if ((nowUs - rIt->retiredAtUs) <= kSpatialReacquireWindowUs &&
                rIt->objectTypeId == detection.objectTypeId &&
                !activeIdsForType.count(rIt->id))
            {
                if (info.hasDomColor && rIt->hasDomColor)
                {
                    const int dr = static_cast<int>(info.domR) - static_cast<int>(rIt->domR);
                    const int dg = static_cast<int>(info.domG) - static_cast<int>(rIt->domG);
                    const int db = static_cast<int>(info.domB) - static_cast<int>(rIt->domB);
                    // Reject re-link when dominant RGB colors differ sharply (e.g. red vs white car).
                    if ((dr * dr + dg * dg + db * db) > (110 * 110))
                        continue;
                }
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
            activeIdsForType.insert(info.id);
        }
        else
        {
            uint64_t lowestId = 1;
            while (activeIdsForType.count(lowestId))
                ++lowestId;
            info.id = lowestId;
            activeIdsForType.insert(info.id);
        }
        info.idStr = std::to_string(info.id);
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
                "name": ")json" + StoppedObject::kName + R"json(",
                "flags": "stateDependent"
            }
        ],
        "objectTypes": [
            {
                "id": ")json" + kObjectObjectType + R"json(",
                "name": "Object",
                "attributes": [
                    { "name": "ID", "type": "String" },
                    { "name": "Type", "type": "String" },
                    { "name": "Movement", "type": "String" },
                    { "name": "Color", "type": "String" },
                    { "name": "Confidence", "type": "String" }
                ]
            }
        ]
    },
   "supportedTypes": [
        {
            "objectTypeId": ")json" + kPersonObjectType + R"json(",
            "attributes": [ "ID", "Movement", "Color", "Confidence" ]
        },
        {
            "objectTypeId": ")json" + kVehicleObjectType + R"json(",
            "attributes": [ "ID", "Type", "Movement", "Color", "Confidence" ]
        },
        {
            "objectTypeId": ")json" + kAnimalObjectType + R"json(",
            "attributes": [ "ID", "Type", "Movement", "Color", "Confidence" ]
        },
        {
            "objectTypeId": ")json" + kObjectObjectType + R"json(",
            "attributes": [ "ID", "Type", "Movement", "Color", "Confidence" ]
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

void DeviceAgent::doPushDataPacket(Result<void>* outResult, IDataPacket* dataPacket)
{
    if (dataPacket)
    {
        if (const auto motionPacket = dataPacket->queryInterface<IMotionMetadataPacket>())
        {
            handleNvrMotionPacket(motionPacket.get());
            if (outResult)
                *outResult = Result<void>();
            return;
        }
    }
    ConsumingDeviceAgent::doPushDataPacket(outResult, dataPacket);
}

bool DeviceAgent::NvrMotionGrid::overlapsBox(const Rect& box) const noexcept
{
    if (rows <= 0 || cols <= 0 || bits.empty() || maxCol < minCol || maxRow < minRow)
        return false;

    const float xMin = std::clamp(box.min_corner().x(), 0.0F, 1.0F);
    const float yMin = std::clamp(box.min_corner().y(), 0.0F, 1.0F);
    const float xMax = std::clamp(box.max_corner().x(), xMin, 1.0F);
    const float yMax = std::clamp(box.max_corner().y(), yMin, 1.0F);

    const int c0 = std::clamp(static_cast<int>(std::floor(xMin * cols)), 0, cols - 1);
    const int c1 = std::clamp(static_cast<int>(std::ceil(xMax * cols)) - 1, c0, cols - 1);
    const int r0 = std::clamp(static_cast<int>(std::floor(yMin * rows)), 0, rows - 1);
    const int r1 = std::clamp(static_cast<int>(std::ceil(yMax * rows)) - 1, r0, rows - 1);

    // Fast reject against precomputed grid motion bounding box.
    if (c1 < minCol || c0 > maxCol || r1 < minRow || r0 > maxRow)
        return false;

    const int sc0 = std::max(c0, minCol);
    const int sc1 = std::min(c1, maxCol);
    const int sr0 = std::max(r0, minRow);
    const int sr1 = std::min(r1, maxRow);

    for (int col = sc0; col <= sc1; ++col)
    {
        for (int row = sr0; row <= sr1; ++row)
        {
            if (isMotionAt(col, row))
                return true;
        }
    }
    return false;
}

void DeviceAgent::handleNvrMotionPacket(const IMotionMetadataPacket* motionPacket) noexcept
{
    if (!motionPacket)
        return;

    const int64_t ts = motionPacket->timestampUs();
    if (ts < 0)
        return;

    MetadataPacketList toEmit;
    {
        std::lock_guard<std::mutex> lock(m_motionOutputMutex);

        if (!motionPacket->isEmpty())
        {
            const uint8_t* raw = motionPacket->motionData();
            const int rawSize = motionPacket->motionDataSize();
            const int rows = motionPacket->rowCount();
            const int cols = motionPacket->columnCount();
            if (raw && rawSize > 0 && rows > 0 && cols > 0)
            {
                NvrMotionGrid grid;
                grid.timestampUs = ts;
                grid.endTimestampUs = ts;
                grid.rows = rows;
                grid.cols = cols;
                grid.bits.assign(raw, raw + rawSize);
                grid.computeBounds();

                if (grid.maxCol >= grid.minCol && grid.maxRow >= grid.minRow)
                {
                    m_nvrMotionHistory.push_back(std::move(grid));
                    constexpr size_t kMaxMotionHistory = 128;
                    constexpr int64_t kMaxMotionHistoryAgeUs = 6000000LL;
                    while (m_nvrMotionHistory.size() > kMaxMotionHistory ||
                           (!m_nvrMotionHistory.empty() &&
                            (ts - m_nvrMotionHistory.front().endTimestampUs) > kMaxMotionHistoryAgeUs))
                    {
                        m_nvrMotionHistory.pop_front();
                    }
                }
            }
        }

        toEmit = collectConfirmedOutputsLocked(ts);
    }

    if (!toEmit.empty())
        pushMetadataPackets(toEmit);
}

MetadataPacketList DeviceAgent::collectConfirmedOutputsLocked(int64_t nowTsUs) noexcept
{
    constexpr int64_t kMotionTimeToleranceUs = 500000LL;    // 0.5 s timestamp skew tolerance
    constexpr int64_t kMaxPendingOutputAgeUs = 5000000LL;   // 5 s TTL before dropping orphan
    constexpr size_t kMaxPendingOutputs = 150;
    constexpr int64_t kConfirmedTrackGraceUs = 3000000LL;   // keep confirmed tracks linked across brief stills

    // Prune expired confirmed tracks.
    for (auto it = m_confirmedNvrTracks.begin(); it != m_confirmedNvrTracks.end(); )
    {
        if (nowTsUs > it->second && (nowTsUs - it->second) > kConfirmedTrackGraceUs)
            it = m_confirmedNvrTracks.erase(it);
        else
            ++it;
    }

    MetadataPacketList emit;
    auto entryIt = m_pendingOutputs.begin();
    while (entryIt != m_pendingOutputs.end())
    {
        const bool tooMany = m_pendingOutputs.size() > kMaxPendingOutputs;
        const bool expired = nowTsUs > entryIt->timestampUs &&
            (nowTsUs - entryIt->timestampUs) > kMaxPendingOutputAgeUs;

        std::unordered_set<nx::sdk::Uuid, TrackColorAssigner::UuidHash> matchedIds;
        bool anyMotionMatched = false;

        for (const auto& item : entryIt->objects)
        {
            bool overlapped = false;
            const int64_t minTs = entryIt->timestampUs - kMotionTimeToleranceUs;
            const int64_t maxTs = entryIt->timestampUs + kMotionTimeToleranceUs;
            auto gIt = std::lower_bound(
                m_nvrMotionHistory.begin(),
                m_nvrMotionHistory.end(),
                minTs,
                [](const NvrMotionGrid& g, int64_t t) { return g.endTimestampUs < t; });
            for (; gIt != m_nvrMotionHistory.end() && gIt->timestampUs <= maxTs; ++gIt)
            {
                if (gIt->overlapsBox(item.boundingBox))
                {
                    overlapped = true;
                    break;
                }
            }
            if (overlapped)
            {
                anyMotionMatched = true;
                if (!item.trackId.isNull())
                {
                    matchedIds.insert(item.trackId);
                    m_confirmedNvrTracks[item.trackId] = entryIt->timestampUs;
                }
            }
            else if (!item.trackId.isNull())
            {
                if (const auto cIt = m_confirmedNvrTracks.find(item.trackId);
                    cIt != m_confirmedNvrTracks.end() &&
                    entryIt->timestampUs >= cIt->second &&
                    (entryIt->timestampUs - cIt->second) <= kConfirmedTrackGraceUs)
                {
                    matchedIds.insert(item.trackId);
                }
            }
        }

        const bool hasMatchedObjects = !matchedIds.empty();
        if (hasMatchedObjects)
        {
            // Flush confirmed objects for this frame.
            const auto objPacket = makePtr<ObjectMetadataPacket>();
            for (const auto& item : entryIt->objects)
            {
                if (item.metadata &&
                    (matchedIds.count(item.trackId) > 0 || (item.trackId.isNull() && anyMotionMatched)))
                {
                    objPacket->addItem(item.metadata);
                }
            }
            if (objPacket->count() > 0)
            {
                objPacket->setTimestampUs(entryIt->timestampUs);
                if (entryIt->durationUs > 0)
                    objPacket->setDurationUs(entryIt->durationUs);
                emit.push_back(objPacket);
            }

            for (const auto& pbs : entryIt->bestShots)
            {
                if (!pbs.bestShot || matchedIds.count(pbs.bestShot->trackId) == 0)
                    continue;
                const nx::sdk::analytics::Rect nxRect = convertRectToNxRect(pbs.bestShot->boundingBox);
                const bool hasImage = !pbs.bestShot->imageData.empty() && !pbs.bestShot->imageDataFormat.empty();
                const nx::sdk::analytics::Rect bestShotRect = hasImage
                    ? nx::sdk::analytics::Rect(0.0F, 0.0F, 1.0F, 1.0F)
                    : nxRect;
                auto bsPacket = makePtr<ObjectTrackBestShotPacket>(
                    pbs.bestShot->trackId,
                    pbs.bestShot->timestampUs,
                    bestShotRect);
                if (hasImage)
                    bsPacket->setImage(pbs.bestShot->imageDataFormat, std::move(pbs.bestShot->imageData));
                emit.push_back(bsPacket);

                auto titlePacket = makePtr<ObjectTrackTitlePacket>(
                    pbs.bestShot->trackId,
                    pbs.bestShot->timestampUs,
                    nxRect,
                    pbs.title);
                emit.push_back(titlePacket);
            }

            if (anyMotionMatched)
            {
                for (const auto& ev : entryIt->eventPackets)
                    emit.push_back(ev);
            }

            entryIt = m_pendingOutputs.erase(entryIt);
            continue;
        }

        // No overlapping NVR motion yet: drop if expired/overflowing, otherwise wait for motion packet.
        if (expired || tooMany)
        {
            if (!entryIt->objects.empty() || !entryIt->bestShots.empty() || !entryIt->eventPackets.empty())
                ++m_nvrDroppedOrphans;
            entryIt = m_pendingOutputs.erase(entryIt);
            continue;
        }

        // If this entry has only events (e.g., PersonLost finish) and no objects, emit immediately if recent.
        if (entryIt->objects.empty() && entryIt->bestShots.empty() && !entryIt->eventPackets.empty())
        {
            for (const auto& ev : entryIt->eventPackets)
                emit.push_back(ev);
            entryIt = m_pendingOutputs.erase(entryIt);
            continue;
        }

        ++entryIt;
    }

    return emit;
}

void DeviceAgent::queueAndFlushOutput(PendingDetectionEntry entry, int64_t nowTsUs) noexcept
{
    MetadataPacketList toEmit;
    {
        std::lock_guard<std::mutex> lock(m_motionOutputMutex);
        m_pendingOutputs.push_back(std::move(entry));
        toEmit = collectConfirmedOutputsLocked(nowTsUs);
    }
    if (!toEmit.empty())
        pushMetadataPackets(toEmit);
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

    bool enqueued = false;
    {
        std::lock_guard<std::mutex> queueLock(m_queueMutex);
        ++m_queueFramesOffered;
        const int64_t ts = videoFrame->timestampUs();
        const int64_t nextInferTs = m_nextInferenceTsAtomic.load(std::memory_order_acquire);
        const bool hasActiveTracks = m_hasActiveTracks.load(std::memory_order_acquire);
        const bool canSkipIdleCopy =
            !hasActiveTracks &&
            !m_backoffActive.load(std::memory_order_acquire) &&
            nextInferTs > 0 &&
            ts > 0 &&
            ts >= m_lastEnqueuedTimestampUs &&
            ts < nextInferTs;
        bool skipThisFrame = canSkipIdleCopy;
        bool hasPeekedSample = false;
        LumaGrid peekedSample{};
        if (canSkipIdleCopy &&
            m_motionIdle.load(std::memory_order_acquire) &&
            m_hasPeekLumaSample &&
            videoFrame->width() == m_peekLumaFrameW &&
            videoFrame->height() == m_peekLumaFrameH &&
            videoFrame->planeCount() >= 1)
        {
            const float minPct = m_minMotionPctAtomic.load(std::memory_order_relaxed);
            const float maxPct = m_maxMotionPctAtomic.load(std::memory_order_relaxed);
            const uint8_t* yData = reinterpret_cast<const uint8_t*>(videoFrame->data(0));
            const int yStride = videoFrame->lineSize(0);
            if (minPct > 0.0F && yData && yStride >= m_peekLumaFrameW)
            {
                constexpr int kPixelDiffThreshold = 12;
                constexpr int kTotalCells = kLumaGridW * kLumaGridH;
                int changed = 0;
                int idx = 0;
                for (int gy = 0; gy < kLumaGridH; ++gy)
                {
                    const int py0 = std::min(m_peekLumaFrameH - 1,
                        (gy * m_peekLumaFrameH + m_peekLumaFrameH / 2) / kLumaGridH);
                    const int py1 = std::min(m_peekLumaFrameH - 1, py0 + 1);
                    const uint8_t* row0 = yData + static_cast<size_t>(py0) * yStride;
                    const uint8_t* row1 = yData + static_cast<size_t>(py1) * yStride;
                    for (int gx = 0; gx < kLumaGridW; ++gx)
                    {
                        const int px0 = std::min(m_peekLumaFrameW - 1,
                            (gx * m_peekLumaFrameW + m_peekLumaFrameW / 2) / kLumaGridW);
                        const int px1 = std::min(m_peekLumaFrameW - 1, px0 + 1);
                        const int avg = (static_cast<int>(row0[px0]) + static_cast<int>(row0[px1]) +
                                         static_cast<int>(row1[px0]) + static_cast<int>(row1[px1]) + 2) >> 2;
                        peekedSample[idx] = static_cast<uint8_t>(avg);
                        const bool suppressed =
                            (m_peekSuppressedMask[static_cast<size_t>(idx / 8)] &
                             static_cast<uint8_t>(1u << (idx % 8))) != 0;
                        if (!suppressed &&
                            std::abs(avg - static_cast<int>(m_peekPrevLumaSample[idx])) > kPixelDiffThreshold)
                            ++changed;
                        ++idx;
                    }
                }
                hasPeekedSample = true;
                const float motionPct = (static_cast<float>(changed) / static_cast<float>(kTotalCells)) * 100.0F;
                if (motionPct >= minPct && motionPct <= maxPct)
                    skipThisFrame = false; // Wake worker immediately on motion onset.
            }
        }
        if (skipThisFrame)
        {
            ++m_queueSkippedIdleCopy;
        }
        else
        {
            bufferFrameLocked(
                std::move(videoFrame),
                m_nextEnqueueFrameIndex++,
                hasPeekedSample ? &peekedSample : nullptr);
            m_newestFrameTimestampUs = ts;
            m_lastEnqueuedTimestampUs = ts;
            enqueued = true;
        }
    }
    if (enqueued)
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

NormalizedCropRoi clampAspectRatio(NormalizedCropRoi r, float minAspect, float maxAspect) noexcept
{
    float w = std::max(0.01F, r.xMax - r.xMin);
    float h = std::max(0.01F, r.yMax - r.yMin);
    const float aspect = w / h;
    if (aspect < minAspect)
    {
        const float targetW = std::min(1.0F, h * minAspect);
        const float cx = 0.5F * (r.xMin + r.xMax);
        r.xMin = std::clamp(cx - 0.5F * targetW, 0.0F, 1.0F - targetW);
        r.xMax = r.xMin + targetW;
    }
    else if (aspect > maxAspect)
    {
        const float targetH = std::min(1.0F, w / maxAspect);
        const float cy = 0.5F * (r.yMin + r.yMax);
        r.yMin = std::clamp(cy - 0.5F * targetH, 0.0F, 1.0F - targetH);
        r.yMax = r.yMin + targetH;
    }
    return r;
}

bool isMotionMaskSimilar(
    const std::vector<uint8_t>& cur,
    const std::vector<uint8_t>& prev,
    float /*minChangePct*/) noexcept
{
    if (cur.empty() || cur.size() != prev.size())
        return false;

    int interBits = 0;
    int unionBits = 0;
    for (size_t i = 0; i < cur.size(); ++i)
    {
        interBits += std::popcount(static_cast<uint8_t>(cur[i] & prev[i]));
        unionBits += std::popcount(static_cast<uint8_t>(cur[i] | prev[i]));
    }
    if (unionBits == 0)
        return true;

    const float iou = static_cast<float>(interBits) / static_cast<float>(unionBits);
    return iou >= 0.75F;
}

} // namespace

float DeviceAgent::computeLumaMotion(
    const Frame& frame,
    const std::optional<NormalizedCropRoi>& roiFilter,
    const std::vector<NormalizedCropRoi>& ignoreBoxes,
    const LumaGrid* precomputedLuma,
    std::vector<uint8_t>* outMask,
    std::optional<NormalizedCropRoi>* outBounds) noexcept
{
    if (outBounds)
        outBounds->reset();
    if (!frame.yData || frame.width <= 0 || frame.height <= 0 || frame.yStride < frame.width)
        return 100.0F;

    if (precomputedLuma)
    {
        m_curLumaSample = *precomputedLuma;
    }
    else
    {
        int idx = 0;
        for (int gy = 0; gy < kLumaGridH; ++gy)
        {
            const int py0 = std::min(frame.height - 1, (gy * frame.height + frame.height / 2) / kLumaGridH);
            const int py1 = std::min(frame.height - 1, py0 + 1);
            const uint8_t* row0 = frame.yData + static_cast<size_t>(py0) * frame.yStride;
            const uint8_t* row1 = frame.yData + static_cast<size_t>(py1) * frame.yStride;
            for (int gx = 0; gx < kLumaGridW; ++gx)
            {
                const int px0 = std::min(frame.width - 1, (gx * frame.width + frame.width / 2) / kLumaGridW);
                const int px1 = std::min(frame.width - 1, px0 + 1);
                const int avg = (static_cast<int>(row0[px0]) + static_cast<int>(row0[px1]) +
                                 static_cast<int>(row1[px0]) + static_cast<int>(row1[px1]) + 2) >> 2;
                m_curLumaSample[idx++] = static_cast<uint8_t>(avg);
            }
        }
    }

    if (!m_hasPrevLumaSample || m_prevLumaFrameW != frame.width || m_prevLumaFrameH != frame.height)
    {
        m_prevLumaSample = m_curLumaSample;
        m_cellNoiseEma.fill(0.0F);
        m_hasPrevLumaSample = true;
        m_prevLumaFrameW = frame.width;
        m_prevLumaFrameH = frame.height;
        if (outMask)
            outMask->clear();
        return 100.0F;
    }

    int startCol = 0;
    int endCol = kLumaGridW - 1;
    int startRow = 0;
    int endRow = kLumaGridH - 1;
    if (roiFilter)
    {
        startCol = std::clamp(static_cast<int>(std::floor(roiFilter->xMin * kLumaGridW)), 0, kLumaGridW - 1);
        endCol = std::clamp(static_cast<int>(std::ceil(roiFilter->xMax * kLumaGridW)) - 1, startCol, kLumaGridW - 1);
        startRow = std::clamp(static_cast<int>(std::floor(roiFilter->yMin * kLumaGridH)), 0, kLumaGridH - 1);
        endRow = std::clamp(static_cast<int>(std::ceil(roiFilter->yMax * kLumaGridH)) - 1, startRow, kLumaGridH - 1);
    }

    constexpr int kPixelDiffThreshold = 12;
    constexpr int kTotalCells = kLumaGridW * kLumaGridH;
    constexpr int kMaskBytes = (kTotalCells + 7) / 8;
    if (outMask)
        outMask->assign(static_cast<size_t>(kMaskBytes), 0);

    int changed = 0;
    int minCol = kLumaGridW;
    int maxCol = -1;
    int minRow = kLumaGridH;
    int maxRow = -1;

    constexpr float kNoiseSuppressThreshold = 0.70F;
    for (int gy = startRow; gy <= endRow; ++gy)
    {
        const float cellCy = (static_cast<float>(gy) + 0.5F) / static_cast<float>(kLumaGridH);
        for (int gx = startCol; gx <= endCol; ++gx)
        {
            const int cellIdx = gy * kLumaGridW + gx;
            if (m_cellNoiseEma[cellIdx] >= kNoiseSuppressThreshold)
                continue;

            if (!ignoreBoxes.empty())
            {
                const float cellCx = (static_cast<float>(gx) + 0.5F) / static_cast<float>(kLumaGridW);
                bool insideStationary = false;
                for (const auto& box : ignoreBoxes)
                {
                    if (cellCx >= box.xMin && cellCx <= box.xMax &&
                        cellCy >= box.yMin && cellCy <= box.yMax)
                    {
                        insideStationary = true;
                        break;
                    }
                }
                if (insideStationary)
                    continue;
            }

            if (std::abs(static_cast<int>(m_curLumaSample[cellIdx]) -
                         static_cast<int>(m_prevLumaSample[cellIdx])) > kPixelDiffThreshold)
            {
                ++changed;
                if (outMask)
                    (*outMask)[cellIdx / 8] |= static_cast<uint8_t>(1u << (cellIdx % 8));
                if (outBounds)
                {
                    minCol = std::min(minCol, gx);
                    maxCol = std::max(maxCol, gx);
                    minRow = std::min(minRow, gy);
                    maxRow = std::max(maxRow, gy);
                }
            }
        }
    }

    if (outBounds && maxCol >= minCol && maxRow >= minRow)
    {
        *outBounds = NormalizedCropRoi{
            static_cast<float>(minCol) / static_cast<float>(kLumaGridW),
            static_cast<float>(minRow) / static_cast<float>(kLumaGridH),
            static_cast<float>(maxCol + 1) / static_cast<float>(kLumaGridW),
            static_cast<float>(maxRow + 1) / static_cast<float>(kLumaGridH),
        };
    }

    return (static_cast<float>(changed) / static_cast<float>(kTotalCells)) * 100.0F;
}

bool DeviceAgent::needToDetectObjects(
    int64_t frameTimestampUs,
    const Frame& frame,
    const LumaGrid* precomputedLuma,
    std::vector<uint8_t>* outMotionMask,
    std::optional<NormalizedCropRoi>* outMotionBounds,
    bool* outResetMotionHistory,
    SkipReason* outSkipReason) noexcept
{
    auto setSkip = [&](SkipReason reason) {
        if (outSkipReason)
            *outSkipReason = reason;
    };
    if (outMotionBounds)
        outMotionBounds->reset();

    auto skipOrRefreshIdleTrack = [&](SkipReason reason, bool resetHistory) {
        if (m_objectDetectionProcessor && m_objectDetectionProcessor->hasActiveTracks())
        {
            const bool allStationary = m_objectDetectionProcessor->areAllTracksStationary();
            const int64_t idleRefreshIntervalUs = allStationary
                ? std::min<int64_t>(
                    3000000LL,
                    std::max<int64_t>(
                        2000000LL,
                        (static_cast<int64_t>(m_config->minIntervalBetweenTracks.count()) * 1000000LL) / 2))
                : std::min<int64_t>(
                    1000000LL,
                    std::max<int64_t>(
                        500000LL,
                        (static_cast<int64_t>(m_config->minIntervalBetweenTracks.count()) * 1000000LL) / 4));
            if (m_lastInferenceTimestampUs == 0 ||
                (frameTimestampUs - m_lastInferenceTimestampUs) >= idleRefreshIntervalUs)
            {
                // Keep a zeroed motion mask (rather than clearing) so stationary objects
                // refreshed by the heartbeat stay classified as Stationary, and crop to active tracks.
                if (outMotionMask)
                {
                    constexpr size_t kMaskBytes = (static_cast<size_t>(kLumaGridW * kLumaGridH) + 7) / 8;
                    outMotionMask->assign(kMaskBytes, 0);
                }
                if (outMotionBounds)
                    *outMotionBounds = m_objectDetectionProcessor->activeTracksBounds();
                setSkip(SkipReason::none);
                return true;
            }
        }
        if (resetHistory && outResetMotionHistory)
            *outResetMotionHistory = true;
        setSkip(reason);
        return false;
    };

    const bool motionEnabled = m_config->minMotionPercentage > 0.0F;
    float lumaMotionPct = 100.0F;
    std::vector<uint8_t> lumaMask;
    std::optional<NormalizedCropRoi> lumaBounds;
    if (motionEnabled)
    {
        if (m_objectDetectionProcessor)
            m_objectDetectionProcessor->fillStationaryTrackBounds(m_stationaryBoxes);
        else
            m_stationaryBoxes.clear();
        lumaMotionPct = computeLumaMotion(
            frame,
            m_configuredRoiBounds,
            m_stationaryBoxes,
            precomputedLuma,
            outMotionMask ? &lumaMask : nullptr,
            outMotionBounds ? &lumaBounds : nullptr);
    }

    const bool hasActiveTracks = m_objectDetectionProcessor && m_objectDetectionProcessor->hasActiveTracks();
    if (m_nextInferenceTimestampUs > 0 && frameTimestampUs < m_nextInferenceTimestampUs)
    {
        const bool motionInRange =
            motionEnabled &&
            lumaMotionPct >= m_config->minMotionPercentage &&
            lumaMotionPct <= m_config->maxMotionPercentage;
        // Break immediately out of fpsCap on fresh motion onset after a quiet scene
        // so fast-moving objects are caught on their entry frame without waiting for the pacing tick.
        const bool motionOnsetWake = motionInRange && m_wasMotionIdle && !hasActiveTracks;
        // If new luma motion arrives while in empty-detection backoff, break out of backoff at 1x FPS.
        const int64_t baseIntervalUs = 1000000LL / std::max(1, m_config->maxInferenceFps);
        const bool motionBreaksBackoff =
            motionInRange &&
            m_emptyDetectionStreak >= 3 &&
            (m_lastInferenceTimestampUs == 0 ||
             (frameTimestampUs - m_lastInferenceTimestampUs) >= baseIntervalUs);
        if (!motionOnsetWake && !motionBreaksBackoff)
        {
            setSkip(m_emptyDetectionStreak >= 3 ? SkipReason::backoff : SkipReason::fpsCap);
            return false;
        }
    }

    if (!motionEnabled)
    {
        if (outMotionMask) outMotionMask->clear();
        setSkip(SkipReason::none);
        return true;
    }

    if (lumaMotionPct < m_config->minMotionPercentage ||
        lumaMotionPct > m_config->maxMotionPercentage)
    {
        return skipOrRefreshIdleTrack(SkipReason::noLumaMotion, true);
    }

    // Min-object-size motion gate: skip tiny motion blobs smaller than configured minimums
    // when no active tracks are currently being updated.
    if (!hasActiveTracks && lumaBounds)
    {
        const float motionW = lumaBounds->xMax - lumaBounds->xMin;
        const float motionH = lumaBounds->yMax - lumaBounds->yMin;
        if (motionW < m_config->minObjectWidth * 0.8F ||
            motionH < m_config->minObjectHeight * 0.8F)
        {
            return skipOrRefreshIdleTrack(SkipReason::noLumaMotion, false);
        }
    }

    if (outMotionMask)
    {
        *outMotionMask = std::move(lumaMask);
        if (isMotionMaskSimilar(*outMotionMask, m_previousMotionMask, m_config->minMotionPercentage))
            return skipOrRefreshIdleTrack(SkipReason::identicalMask, false);
    }
    if (outMotionBounds)
        *outMotionBounds = lumaBounds;

    setSkip(SkipReason::none);
    return true;
}

void DeviceAgent::bufferFrameLocked(
    Ptr<const IUncompressedVideoFrame> nxFrame,
    int64_t frameIndex,
    const LumaGrid* peekedLuma) noexcept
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

    constexpr size_t kMaxBufferedFrames = 2;
    while (m_frameBuffer.size() >= kMaxBufferedFrames)
    {
        ++m_queueDroppedStale;
        m_frameBuffer.pop_front();
    }

    BufferedYuvFrame buf;
    buf.width = w;
    buf.height = h;
    buf.timestampUs = nxFrame->timestampUs();
    buf.frameIndex = frameIndex;
    if (peekedLuma)
    {
        buf.hasLumaSample = true;
        buf.lumaSample = *peekedLuma;
    }
    buf.enqueuedAt = std::chrono::steady_clock::now();
    buf.nxFrame = std::move(nxFrame);
    m_frameBuffer.push_back(std::move(buf));
}

void DeviceAgent::reportCriticalError(
    const std::string& caption,
    const std::string& description) noexcept
{
    NX_PRINT << "ERROR: " << caption << " " << description;
    if (!m_engine || m_engine->isDiagnosticEventsEnabled())
    {
        pushIntegrationDiagnosticEvent(
            IIntegrationDiagnosticEvent::Level::error,
            caption,
            description);
    }
}

void DeviceAgent::reportTelemetryIfDue() noexcept
{
    const bool diagEnabled = !m_engine || m_engine->isDiagnosticEventsEnabled();
    const int intervalSec = m_engine ? m_engine->telemetryIntervalSec()
        : (m_config ? m_config->telemetryIntervalSec : 0);
    if (!m_config || intervalSec <= 0 || !diagEnabled)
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

    int64_t queueOffered = 0;
    int64_t queueIdleCopy = 0;
    int64_t queueDroppedStale = 0;
    int64_t nvrDroppedOrphans = 0;
    {
        std::lock_guard<std::mutex> queueLock(m_queueMutex);
        queueOffered = std::exchange(m_queueFramesOffered, 0);
        queueIdleCopy = std::exchange(m_queueSkippedIdleCopy, 0);
        queueDroppedStale = std::exchange(m_queueDroppedStale, 0);
    }
    {
        std::lock_guard<std::mutex> motionLock(m_motionOutputMutex);
        nvrDroppedOrphans = std::exchange(m_nvrDroppedOrphans, 0);
    }
    m_telemetry.framesOffered += queueOffered;
    m_telemetry.skippedIdleCopy += queueIdleCopy;
    m_telemetry.droppedQueueStale += queueDroppedStale;
    m_telemetry.droppedNvrOrphans += nvrDroppedOrphans;

    if (m_telemetry.framesReceived <= 0 || m_telemetry.inferencesRun <= 0)
    {
        m_telemetry.reset(now);
        return;
    }

    const int64_t totalOffered = std::max(m_telemetry.framesOffered, m_telemetry.framesReceived);
    const double denomOffered = static_cast<double>(std::max<int64_t>(1, totalOffered));
    const int64_t totalReduced = std::max<int64_t>(0, totalOffered - m_telemetry.inferencesRun);
    auto pct = [denomOffered](int64_t count) {
        return 100.0 * static_cast<double>(count) / denomOffered;
    };

    const double effFps = elapsedSec > 0.0 ? (static_cast<double>(m_telemetry.inferencesRun) / elapsedSec) : 0.0;
    const double avgPreMs = m_telemetry.framesPreprocessed > 0
        ? (static_cast<double>(m_telemetry.totalPreprocessUs) / static_cast<double>(m_telemetry.framesPreprocessed) / 1000.0)
        : 0.0;
    const double maxPreMs = static_cast<double>(m_telemetry.maxPreprocessUs) / 1000.0;
    const double avgMs = m_telemetry.inferencesRun > 0
        ? (static_cast<double>(m_telemetry.totalInferenceUs) / static_cast<double>(m_telemetry.inferencesRun) / 1000.0)
        : 0.0;
    const double maxMs = static_cast<double>(m_telemetry.maxInferenceUs) / 1000.0;
    const double avgPostMs = m_telemetry.framesPostprocessed > 0
        ? (static_cast<double>(m_telemetry.totalPostprocessUs) / static_cast<double>(m_telemetry.framesPostprocessed) / 1000.0)
        : 0.0;
    const double maxPostMs = static_cast<double>(m_telemetry.maxPostprocessUs) / 1000.0;
    const double avgLagMs = m_telemetry.framesReceived > 0
        ? (static_cast<double>(m_telemetry.totalLagUs) / static_cast<double>(m_telemetry.framesReceived) / 1000.0)
        : 0.0;
    const double maxLagMs = static_cast<double>(m_telemetry.maxLagUs) / 1000.0;
    std::string accel = "CPU/XNNPACK";
    if (m_config->accelerator == Accelerator::edgetpu)
    {
        accel = "EdgeTPU";
        if (!m_edgeTpuDeviceInfo.empty())
            accel += " (" + m_edgeTpuDeviceInfo + ", perf=" + m_config->edgetpuPerformance + ")";
        else
            accel += " (perf=" + m_config->edgetpuPerformance + ")";
    }

    const char* motionMode = (m_config->minMotionPercentage <= 0.0F) ? "off" : "luma";

    std::ostringstream oss;
    oss << std::fixed << std::setprecision(1)
        << "Engine: " << accel << " | motion=" << motionMode;
    if (m_config->minMotionPercentage > 0.0F)
        oss << " (" << kLumaGridW << "x" << kLumaGridH << ")";
    oss << " | fps=" << effFps << "\n"
        << "Frames: offered=" << totalOffered
        << ", queue=" << m_telemetry.lastQueueDepth
        << ", nvrOrphanDrop=" << m_telemetry.droppedNvrOrphans
        << ", lag={avg=" << avgLagMs << " ms, max=" << maxLagMs << " ms}\n"
        << "Preprocessed: " << m_telemetry.framesPreprocessed
        << " {avg=" << avgPreMs << " ms, max=" << maxPreMs << " ms}\n"
        << "Inferred: " << m_telemetry.inferencesRun
        << " {full=" << m_telemetry.inferredFull
        << ", crop=" << m_telemetry.inferredCropped
        << ", avg=" << avgMs << " ms, max=" << maxMs << " ms}\n"
        << "Postprocessed: " << m_telemetry.framesPostprocessed
        << " {avg=" << avgPostMs << " ms, max=" << maxPostMs << " ms}\n"
        << "Reduction: " << pct(totalReduced) << "% {"
        << "idleCopy=" << pct(m_telemetry.skippedIdleCopy) << "%"
        << ", staleDrop=" << pct(m_telemetry.droppedQueueStale) << "%"
        << ", fpsCap=" << pct(m_telemetry.skippedFpsCap) << "%"
        << ", backoff=" << pct(m_telemetry.skippedBackoff) << "%"
        << ", noLumaMotion=" << pct(m_telemetry.skippedNoLumaMotion) << "%"
        << ", similarMask=" << pct(m_telemetry.skippedIdenticalMask) << "%"
        << ", backpressure=" << pct(m_telemetry.skippedBackpressure) << "%}";

    pushIntegrationDiagnosticEvent(
        IIntegrationDiagnosticEvent::Level::info,
        "LiteRT Telemetry",
        oss.str());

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
        m_nextInferenceTsAtomic.store(0, std::memory_order_release);
        m_hasActiveTracks.store(false, std::memory_order_release);
        m_lastInferenceTimestampUs = 0;
        m_emptyDetectionStreak = 0;
        m_backoffActive.store(false, std::memory_order_release);
        m_previousMotionMask.clear();
        m_previousMotionMaskTsUs = 0;
        m_cellNoiseEma.fill(0.0F);
        m_suppressedMaskDirty = true;
        m_lastSuppressedStationaryCount = 0;
        m_hasPrevLumaSample = false;
        m_wasMotionIdle = false;
        m_motionIdle.store(false, std::memory_order_release);
        m_minMotionPctAtomic.store(newConfig ? newConfig->minMotionPercentage : 0.0F, std::memory_order_relaxed);
        m_maxMotionPctAtomic.store(newConfig ? newConfig->maxMotionPercentage : 100.0F, std::memory_order_relaxed);
        m_prevLumaFrameW = 0;
        m_prevLumaFrameH = 0;
        m_lastFrameTimestampUs.reset();
        {
            std::lock_guard<std::mutex> queueLock(m_queueMutex);
            m_queueFramesOffered = 0;
            m_queueSkippedIdleCopy = 0;
            m_queueDroppedStale = 0;
        }
        {
            std::lock_guard<std::mutex> motionLock(m_motionOutputMutex);
            m_nvrMotionHistory.clear();
            m_pendingOutputs.clear();
            m_confirmedNvrTracks.clear();
            m_nvrDroppedOrphans = 0;
        }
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
    constexpr size_t kMaxBufferedFrames = 2;

    while (true)
    {
        BufferedYuvFrame buffered;
        bool hasPendingConfig = false;
        std::shared_ptr<const Config> pendingConfig;
        std::optional<NormalizedCropRoi> pendingRoiBounds;
        uint64_t pendingEngineGen = 0;
        std::string pendingEdgeTpuInfo;

        bool idleTelemetryCheck = false;
        {
            std::unique_lock<std::mutex> queueLock(m_queueMutex);
            while (!m_stopWorker &&
                   !m_hasPendingConfig &&
                   m_frameBuffer.empty())
            {
                const bool diagEnabled = !m_engine || m_engine->isDiagnosticEventsEnabled();
                const int telSec = (m_engine && diagEnabled) ? m_engine->telemetryIntervalSec() : 0;
                if (telSec > 0)
                {
                    const auto status = m_queueCv.wait_for(
                        queueLock, std::chrono::seconds(std::min(telSec, 5)));
                    if (status == std::cv_status::timeout &&
                        !m_stopWorker &&
                        !m_hasPendingConfig &&
                        m_frameBuffer.empty())
                    {
                        idleTelemetryCheck = true;
                        break;
                    }
                }
                else
                {
                    m_queueCv.wait(queueLock);
                }
            }

            if (m_stopWorker)
                break;

            if (idleTelemetryCheck)
            {
                // Flush telemetry below without holding m_queueMutex.
            }
            else if (m_hasPendingConfig)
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
                // Always process the newest ready frame so live-view metadata does not trail behind a stale queue.
                while (m_frameBuffer.size() > 1)
                {
                    ++m_queueDroppedStale;
                    m_frameBuffer.pop_front();
                }
                buffered = std::move(m_frameBuffer.front());
                m_frameBuffer.pop_front();
            }
        }

        if (idleTelemetryCheck)
        {
            std::lock_guard<std::mutex> lock(m_processingMutex);
            reportTelemetryIfDue();
            continue;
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

        processBufferedFrame(buffered);
        buffered.nxFrame.reset();
        buffered.hasLumaSample = false;
    }
}

void DeviceAgent::processBufferedFrame(BufferedYuvFrame& buffered) noexcept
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

    if (!buffered.nxFrame)
        return;

    Frame frame(buffered.nxFrame.get(), m_frameIndex);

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
            m_nextInferenceTsAtomic.store(0, std::memory_order_release);
            m_hasActiveTracks.store(false, std::memory_order_release);
            m_lastInferenceTimestampUs = 0;
            m_emptyDetectionStreak = 0;
            m_backoffActive.store(false, std::memory_order_release);
            m_previousMotionMask.clear();
            m_hasPrevLumaSample = false;
            m_prevLumaFrameW = 0;
            m_prevLumaFrameH = 0;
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
            m_backoffActive.store(false, std::memory_order_release);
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
    std::optional<NormalizedCropRoi> motionBounds;
    const bool detectObjects = needToDetectObjects(
        frame.timestampUs,
        frame,
        buffered.hasLumaSample ? &buffered.lumaSample : nullptr,
        &m_currentMotionMask,
        &motionBounds,
        &resetMotionHistory,
        &skipReason);

    if (detectObjects)
    {
        m_previousMotionMask.swap(m_currentMotionMask);
        m_previousMotionMaskTsUs = frame.timestampUs;
        m_wasMotionIdle = false;
        m_motionIdle.store(false, std::memory_order_release);
        if (m_config->minMotionPercentage > 0.0F && m_hasPrevLumaSample)
        {
            m_prevLumaSample = m_curLumaSample;
            const bool needRebuild = m_suppressedMaskDirty ||
                (m_stationaryBoxes.size() != m_lastSuppressedStationaryCount);
            if (needRebuild)
            {
                std::array<uint8_t, (kLumaGridW * kLumaGridH + 7) / 8> suppressedMask{};
                constexpr float kNoiseSuppressThr = 0.70F;
                for (int gy = 0; gy < kLumaGridH; ++gy)
                {
                    const float cellCy = (static_cast<float>(gy) + 0.5F) / static_cast<float>(kLumaGridH);
                    for (int gx = 0; gx < kLumaGridW; ++gx)
                    {
                        const int i = gy * kLumaGridW + gx;
                        bool suppress = (m_cellNoiseEma[i] >= kNoiseSuppressThr);
                        if (!suppress && !m_stationaryBoxes.empty())
                        {
                            const float cellCx = (static_cast<float>(gx) + 0.5F) / static_cast<float>(kLumaGridW);
                            for (const auto& box : m_stationaryBoxes)
                            {
                                if (cellCx >= box.xMin && cellCx <= box.xMax &&
                                    cellCy >= box.yMin && cellCy <= box.yMax)
                                {
                                    suppress = true;
                                    break;
                                }
                            }
                        }
                        if (suppress)
                            suppressedMask[static_cast<size_t>(i / 8)] |= static_cast<uint8_t>(1u << (i % 8));
                    }
                }
                std::lock_guard<std::mutex> queueLock(m_queueMutex);
                m_peekPrevLumaSample = m_curLumaSample;
                m_peekSuppressedMask = suppressedMask;
                m_hasPeekLumaSample = true;
                m_peekLumaFrameW = frame.width;
                m_peekLumaFrameH = frame.height;
                m_suppressedMaskDirty = false;
                m_lastSuppressedStationaryCount = m_stationaryBoxes.size();
            }
            else
            {
                std::lock_guard<std::mutex> queueLock(m_queueMutex);
                m_peekPrevLumaSample = m_curLumaSample;
                m_hasPeekLumaSample = true;
                m_peekLumaFrameW = frame.width;
                m_peekLumaFrameH = frame.height;
            }
        }
    }
    else
    {
        switch (skipReason)
        {
            case SkipReason::fpsCap: ++m_telemetry.skippedFpsCap; break;
            case SkipReason::backoff: ++m_telemetry.skippedBackoff; break;
            case SkipReason::noLumaMotion: ++m_telemetry.skippedNoLumaMotion; break;
            case SkipReason::identicalMask: ++m_telemetry.skippedIdenticalMask; break;
            case SkipReason::none: break;
        }
        if (skipReason == SkipReason::noLumaMotion)
        {
            m_wasMotionIdle = true;
            m_motionIdle.store(true, std::memory_order_release);
        }
        if (resetMotionHistory)
        {
            // Keep previous motion mask across brief quiet gaps (3 s) so similarMask can catch repetitive motion.
            if (m_previousMotionMaskTsUs > 0 &&
                (frame.timestampUs - m_previousMotionMaskTsUs) > 3000000LL)
            {
                m_previousMotionMask.clear();
                m_previousMotionMaskTsUs = 0;
            }
            m_emptyDetectionStreak = 0;
            m_backoffActive.store(false, std::memory_order_release);
        }
    }

    std::optional<NormalizedCropRoi> effectiveCropRoi = m_configuredRoiBounds;
    if (detectObjects && motionBounds)
    {
        NormalizedCropRoi crop = *motionBounds;
        const float padX = std::max(0.04F, 0.15F * (crop.xMax - crop.xMin));
        const float padY = std::max(0.04F, 0.15F * (crop.yMax - crop.yMin));
        crop.xMin = std::clamp(crop.xMin - padX, 0.0F, 1.0F);
        crop.yMin = std::clamp(crop.yMin - padY, 0.0F, 1.0F);
        crop.xMax = std::clamp(crop.xMax + padX, 0.0F, 1.0F);
        crop.yMax = std::clamp(crop.yMax + padY, 0.0F, 1.0F);

        // Union motion crop only with moving tracks so distant stationary objects
        // do not inflate the crop past 85% and force full-frame inference.
        if (const auto trackBounds = m_objectDetectionProcessor->movingTracksBounds())
        {
            crop.xMin = std::min(crop.xMin, trackBounds->xMin);
            crop.yMin = std::min(crop.yMin, trackBounds->yMin);
            crop.xMax = std::max(crop.xMax, trackBounds->xMax);
            crop.yMax = std::max(crop.yMax, trackBounds->yMax);
        }

        crop = clampAspectRatio(crop, 0.5F, 2.0F);

        // Snap crop bounds to a coarse 1/16 grid so minor motion noise does not constantly
        // resize the crop window and trigger anchor-box scale jitter in quantized detectors.
        constexpr float kCropGrid = 16.0F;
        crop.xMin = std::clamp(std::floor(crop.xMin * kCropGrid) / kCropGrid, 0.0F, 1.0F);
        crop.yMin = std::clamp(std::floor(crop.yMin * kCropGrid) / kCropGrid, 0.0F, 1.0F);
        crop.xMax = std::clamp(std::ceil(crop.xMax * kCropGrid) / kCropGrid, crop.xMin + (1.0F / kCropGrid), 1.0F);
        crop.yMax = std::clamp(std::ceil(crop.yMax * kCropGrid) / kCropGrid, crop.yMin + (1.0F / kCropGrid), 1.0F);

        if (effectiveCropRoi)
        {
            crop.xMin = std::max(crop.xMin, effectiveCropRoi->xMin);
            crop.yMin = std::max(crop.yMin, effectiveCropRoi->yMin);
            crop.xMax = std::min(crop.xMax, effectiveCropRoi->xMax);
            crop.yMax = std::min(crop.yMax, effectiveCropRoi->yMax);
        }

        if (crop.xMax > crop.xMin && crop.yMax > crop.yMin)
            effectiveCropRoi = crop;
    }

    int inferPriority = 0;
    if (m_objectDetectionProcessor)
    {
        const size_t activeCount = m_objectDetectionProcessor->activeTrackCount();
        const bool allStationary = m_objectDetectionProcessor->areAllTracksStationary();
        if (activeCount >= 2 && !allStationary)
            inferPriority = 2;
        else if (activeCount == 1 && !allStationary)
            inferPriority = 1;
    }

    ObjectDetectionProcessor::Result objectDetectionResult;
    try
    {
        objectDetectionResult = m_objectDetectionProcessor->run(
            frame,
            detectObjects,
            effectiveCropRoi,
            inferPriority,
            (detectObjects && m_config->minMotionPercentage > 0.0F) ? &m_previousMotionMask : nullptr,
            kLumaGridW,
            kLumaGridH);
    }
    catch (const FrameProcessingError& e)
    {
        reportCriticalError("Frame processing error.", e.what());
        m_terminated.store(true, std::memory_order_release);
        return;
    }

    if (objectDetectionResult.preprocessed)
    {
        ++m_telemetry.framesPreprocessed;
        m_telemetry.totalPreprocessUs += objectDetectionResult.preprocessUs;
        m_telemetry.maxPreprocessUs = std::max(m_telemetry.maxPreprocessUs, objectDetectionResult.preprocessUs);
    }
    if (objectDetectionResult.postprocessed)
    {
        ++m_telemetry.framesPostprocessed;
        m_telemetry.totalPostprocessUs += objectDetectionResult.postprocessUs;
        m_telemetry.maxPostprocessUs = std::max(m_telemetry.maxPostprocessUs, objectDetectionResult.postprocessUs);
    }

    if (detectObjects)
    {
        if (objectDetectionResult.backpressureSkipped)
        {
            ++m_telemetry.skippedBackpressure;
            // Clear previous motion mask so the next frame retries inference.
            m_previousMotionMask.clear();
        }
        else if (objectDetectionResult.inferred)
        {
            if (m_telemetry.inferencesRun == 0)
            {
                NX_PRINT << "First inference ran: detections="
                         << objectDetectionResult.detections.size();
            }
            const int64_t inferUs = objectDetectionResult.inferUs;
            ++m_telemetry.inferencesRun;
            if (objectDetectionResult.cropped)
                ++m_telemetry.inferredCropped;
            else
                ++m_telemetry.inferredFull;
            m_lastInferenceTimestampUs = frame.timestampUs;
            m_telemetry.totalInferenceUs += inferUs;
            m_telemetry.maxInferenceUs = std::max(m_telemetry.maxInferenceUs, inferUs);

            if (m_config && m_config->minMotionPercentage > 0.0F && objectDetectionResult.detections.empty())
                m_emptyDetectionStreak = std::min(m_emptyDetectionStreak + 1, 3);
            else
                m_emptyDetectionStreak = 0;
            m_backoffActive.store(m_emptyDetectionStreak >= 3, std::memory_order_release);

            // Update per-cell static-noise EMA: always bump motion cells NOT covered by any
            // detection (even when unrelated objects exist elsewhere), and decay covered cells.
            if (m_config && m_config->minMotionPercentage > 0.0F)
            {
                constexpr int kTotalCells = kLumaGridW * kLumaGridH;
                const auto& inferredMask = m_previousMotionMask;
                std::array<uint8_t, (kTotalCells + 7) / 8> detCovered{};
                for (const auto& det : objectDetectionResult.detections)
                {
                    if (!det)
                        continue;
                    const int c0 = std::clamp(static_cast<int>(std::floor(det->boundingBox.min_corner().x() * kLumaGridW)), 0, kLumaGridW - 1);
                    const int c1 = std::clamp(static_cast<int>(std::ceil(det->boundingBox.max_corner().x() * kLumaGridW)) - 1, c0, kLumaGridW - 1);
                    const int r0 = std::clamp(static_cast<int>(std::floor(det->boundingBox.min_corner().y() * kLumaGridH)), 0, kLumaGridH - 1);
                    const int r1 = std::clamp(static_cast<int>(std::ceil(det->boundingBox.max_corner().y() * kLumaGridH)) - 1, r0, kLumaGridH - 1);
                    for (int gy = r0; gy <= r1; ++gy)
                    {
                        for (int gx = c0; gx <= c1; ++gx)
                        {
                            const int idx = gy * kLumaGridW + gx;
                            detCovered[static_cast<size_t>(idx / 8)] |= static_cast<uint8_t>(1u << (idx % 8));
                        }
                    }
                }

                const bool hasMask = !inferredMask.empty();
                constexpr float kNoiseSuppressThr = 0.70F;
                for (int i = 0; i < kTotalCells; ++i)
                {
                    const size_t byteIdx = static_cast<size_t>(i / 8);
                    const uint8_t bit = static_cast<uint8_t>(1u << (i % 8));
                    const bool wasSuppressed = (m_cellNoiseEma[i] >= kNoiseSuppressThr);
                    if ((detCovered[byteIdx] & bit) != 0)
                    {
                        m_cellNoiseEma[i] *= 0.70F;
                    }
                    else if (hasMask && (inferredMask[byteIdx] & bit) != 0)
                    {
                        m_cellNoiseEma[i] = std::min(1.0F, m_cellNoiseEma[i] * 0.85F + 0.15F);
                    }
                    else
                    {
                        m_cellNoiseEma[i] *= 0.98F;
                    }
                    if ((m_cellNoiseEma[i] >= kNoiseSuppressThr) != wasSuppressed)
                        m_suppressedMaskDirty = true;
                }
            }

            const int backoffMultiplier = 1 + (m_emptyDetectionStreak / 3);
            const int maxFps = std::max(1, m_detectionFrequencyFps);
            int targetFps = maxFps;
            if (m_config && m_config->adaptiveFps)
            {
                const size_t activeTracks = m_objectDetectionProcessor
                    ? m_objectDetectionProcessor->activeTrackCount()
                    : 0;
                const bool allStationary = m_objectDetectionProcessor &&
                    m_objectDetectionProcessor->areAllTracksStationary();
                if (activeTracks == 0)
                    targetFps = std::min(maxFps, 3);
                else if (allStationary)
                    targetFps = std::min(maxFps, 2);
                else if (activeTracks >= 2)
                    targetFps = maxFps;
                else
                    targetFps = std::min(maxFps, std::max(3, (maxFps + 1) / 2));

                size_t queueDepthForPace = 0;
                {
                    std::lock_guard<std::mutex> queueLock(m_queueMutex);
                    queueDepthForPace = m_frameBuffer.size();
                }
                if (queueDepthForPace > 0 || inferUs > 60000)
                    targetFps = std::max(std::min(maxFps, 2), targetFps / 2);
            }
            const int64_t baseIntervalUs = 1000000LL / std::max(1, targetFps);
            const int64_t intervalUs = std::min<int64_t>(1000000LL, baseIntervalUs * backoffMultiplier);
            if (m_nextInferenceTimestampUs == 0 || frame.timestampUs - m_nextInferenceTimestampUs >= intervalUs)
                m_nextInferenceTimestampUs = frame.timestampUs + intervalUs;
            else
                m_nextInferenceTimestampUs += intervalUs;
            m_nextInferenceTsAtomic.store(m_nextInferenceTimestampUs, std::memory_order_release);
        }
    }
    m_hasActiveTracks.store(
        m_objectDetectionProcessor && m_objectDetectionProcessor->hasActiveTracks(),
        std::memory_order_release);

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
        const int64_t frameIntervalUs = std::max<int64_t>(
            10000LL, static_cast<int64_t>(1000000.0F / std::max(1.0F, m_fps)));
        const int64_t packetDurationUs = std::min<int64_t>(
            100000LL,
            frameIntervalUs + (frameIntervalUs / 2));
        m_trackColorAssigner.pruneInactive(
            frame.timestampUs,
            [&](const nx::sdk::Uuid& id) { return m_objectDetectionProcessor->isTrackActive(id); });

        PendingDetectionEntry pending;
        pending.timestampUs = frame.timestampUs;
        pending.durationUs = packetDurationUs;

        pending.objects.reserve(objectDetectionResult.detections.size());
        for (const auto& det : objectDetectionResult.detections)
        {
            if (!det)
                continue;
            pending.objects.push_back(PendingDetectionEntry::TrackedItem{
                det->trackId,
                det->boundingBox,
                buildObjectMetadataForDetection(det, frame.timestampUs, &m_trackColorAssigner),
            });
        }

        pending.bestShots.reserve(objectDetectionResult.bestShots.size());
        for (const auto& bs : objectDetectionResult.bestShots)
        {
            if (!bs)
                continue;
            std::string title = "Object";
            int confidencePct = static_cast<int>(
                std::lround(std::clamp(bs->confidence, 0.0F, 1.0F) * 100.0F));
            if (!bs->trackId.isNull())
            {
                const auto it = m_trackColorAssigner.infoByTrack.find(bs->trackId);
                if (it != m_trackColorAssigner.infoByTrack.end())
                {
                    const auto& info = it->second;
                    if (info.objectTypeId == kPersonObjectType)
                        title = "Person";
                    else if (info.objectTypeId == kVehicleObjectType)
                        title = "Vehicle";
                    else if (info.objectTypeId == kAnimalObjectType)
                        title = "Animal";
                    if (info.id > 0)
                        title += " #" + std::to_string(info.id);
                    if (info.confidencePct >= 0)
                        confidencePct = info.confidencePct;
                }
            }
            title += " (" + std::to_string(confidencePct) + "%)";
            pending.bestShots.push_back(PendingDetectionEntry::PendingBestShot{bs, std::move(title)});
        }

        const MetadataPacketList evPackets = convertEventsToEventMetadataPackets(objectDetectionResult.events);
        const MetadataPacketList roiEvPackets = convertEventsToEventMetadataPackets(objectDetectionResult.roiEvents);
        pending.eventPackets.reserve(evPackets.size() + roiEvPackets.size());
        pending.eventPackets.insert(pending.eventPackets.end(), evPackets.begin(), evPackets.end());
        pending.eventPackets.insert(pending.eventPackets.end(), roiEvPackets.begin(), roiEvPackets.end());

        queueAndFlushOutput(std::move(pending), frame.timestampUs);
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
            parseFloatOrDefault("minAnimalConfidence", Config::Default::kMinAnimalConfidence * 100.0F) / 100.0F,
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
        const bool inlineThumbnails = parseBoolOrDefault(
            "inlineThumbnails", Config::Default::kInlineThumbnails);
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
        const std::string fpsCapModeStr = settingValue("fpsCapMode");
        const bool adaptiveFps = fpsCapModeStr.empty()
            ? Config::Default::kAdaptiveFps
            : (fpsCapModeStr == "adaptive");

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
                 << ", engine=" << (accelerator == Accelerator::edgetpu ? "EdgeTPU" : "LiteRT")
                 << ", person=" << (detectPerson ? "on" : "off") << "@" << (int) (minPersonConfidence * 100.0F) << "%"
                 << ", vehicle=" << (detectVehicle ? "on" : "off") << "@" << (int) (minVehicleConfidence * 100.0F) << "%"
                 << ", animal=" << (detectAnimal ? "on" : "off") << "@" << (int) (minAnimalConfidence * 100.0F) << "%"
                 << ", object=" << (detectObject ? "on" : "off") << "@" << (int) (minObjectConfidence * 100.0F) << "%";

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
            adaptiveFps,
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
            inlineThumbnails,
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
            m_newestFrameTimestampUs = 0;
            m_lastEnqueuedTimestampUs = 0;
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
