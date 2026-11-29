//// Copyright 2018-present Network Optix, Inc. Licensed under MPL 2.0: www.mozilla.org/MPL/2.0/

#include "object_tracker_utils.h"

#include <nx/sdk/helpers/uuid_helper.h>
#include <tbm/tracking_by_matching.hpp>

namespace nx::vms_server_plugins::analytics::nx_litert_plugin {

using namespace tbm;
using namespace nx::sdk;

Uuid IdMapper::get(int64_t id)
{
    const auto it = m_map.find(id);
    if (it == m_map.end())
    {
        Uuid result = UuidHelper::randomUuid();
        m_map[id] = result;
        return result;
    }
    return it->second;
}

void IdMapper::removeAllExcept(const std::set<Uuid>& idsToKeep)
{
    for (auto it = m_map.begin(); it != m_map.end();)
    {
        if (idsToKeep.find(it->second) == idsToKeep.end())
            it = m_map.erase(it);
        else
            ++it;
    }
}

DetectionInternalPtr convertTrackedObjectToDetection(
    const Frame& frame,
    const TrackedObject& trackedDetection,
    IdMapper* idMapper)
{
    const auto boundingBox = convertTbmRectToRect(
        trackedDetection.rect,
        frame.width,
        frame.height);
    const auto* info = findCocoClassInfo(trackedDetection.class_id);
    auto detection = std::make_shared<Detection>(Detection{
        boundingBox,
        (float) trackedDetection.confidence,
        /*trackId*/ idMapper->get(trackedDetection.object_id),
        (int64_t) trackedDetection.timestamp,
        trackedDetection.class_id,
        info ? info->objectTypeId : "nx.base.Person",
        info ? info->subType : "",
    });
    return std::make_shared<DetectionInternal>(DetectionInternal{
        detection,
        /*cvTrackId*/ trackedDetection.object_id,
    });
}

DetectionInternalList convertTrackedObjectsToDetections(
    const Frame& frame,
    const TrackedObjects& trackedDetections,
    IdMapper* idMapper)
{
    DetectionInternalList result;
    result.reserve(trackedDetections.size());
    for (const tbm::TrackedObject& trackedDetection: trackedDetections)
    {
        result.push_back(convertTrackedObjectToDetection(
            frame,
            trackedDetection,
            idMapper));
    }

    return result;
}

TrackedObjects convertDetectionsToTrackedObjects(
    const Frame& frame,
    const DetectionList& detections)
{
    TrackedObjects result;
    result.reserve(detections.size());

    for (const std::shared_ptr<Detection>& detection: detections)
    {
        const tbm::Rect tbmRect = convertRectToTbmRect(
            detection->boundingBox, frame.width, frame.height);
        result.push_back(TrackedObject(
            /*rect*/ tbmRect,
            /*confidence*/ detection->confidence,
            /*frame_idx*/ (int) frame.index,
            /*object_id*/ -1, //< Placeholder, to be filled in PersonTracker::process().
            /*class_id*/ detection->classId));
    }

    return result;
}

DetectionList extractDetectionList(const DetectionInternalList& detectionsInternal)
{
    DetectionList result;
    for (const std::shared_ptr<DetectionInternal>& detection: detectionsInternal)
        result.push_back(detection->detection);
    return result;
}

} // namespace nx::vms_server_plugins::analytics::nx_litert_plugin
