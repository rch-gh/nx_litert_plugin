// Copyright 2019-present Network Optix, Inc. Licensed under MPL 2.0: www.mozilla.org/MPL/2.0/

#pragma once

#include <deque>
#include <map>
#include <memory>
#include <utility>
#include <vector>

#include <optional>

#include <nx/sdk/analytics/rect.h>
#include <nx/sdk/uuid.h>

#include "best_shot.h"
#include "detection.h"
#include "geometry.h"
#include "status.h"

namespace nx::vms_server_plugins::analytics::nx_litert_plugin {

class Track
{
public:
    Track(const nx::sdk::Uuid& id, int maxDetectionCount);

    nx::sdk::Uuid id() const;
    BestShotPtr bestShot() const;
    BestShotPtr consumeBestShot();
    Status status() const;
    void activate();
    void finish();

    void addDetection(
        int64_t timestampUs,
        const DetectionPtr& detection,
        bool isTrackStarted = true,
        float boxSmoothingFactor = 0.0F,
        int64_t stationaryDurationUs = 10000000LL,
        bool fromCroppedInference = false);
    bool consumeStoppedEvent();
    bool consumeStoppedFinishEvent();
    bool isStationary() const { return m_isStationary; }
    bool isConfirmed() const { return m_confirmed; }

public:
    std::deque<DetectionPtr> detections;

private:
    const nx::sdk::Uuid m_id;
    Status m_status = Status::inactive;
    const int m_maxDetectionCount;
    BestShotPtr m_bestShot;
    float m_bestShotScore = -1.0F;
    bool m_bestShotDirty = false;
    Point m_anchorCentroid{0.0F, 0.0F};
    Rect m_anchorBox{{0.0F, 0.0F}, {0.0F, 0.0F}};
    int64_t m_anchorTimestampUs = 0;
    int m_moveDebounceCount = 0;
    bool m_hasAnchor = false;
    bool m_isStationary = false;
    bool m_stoppedEventPending = false;
    bool m_stoppedEventFinishPending = false;
    bool m_stoppedEventActive = false;
    bool m_stoppedEventEmitted = false;
    int m_hitCount = 0;
    bool m_confirmed = false;
    std::vector<std::pair<int, float>> m_classScoreHist;
    int m_dominantClassId = -1;
    float m_dominantClassScore = -1.0F;
    float m_totalClassScore = 0.0F;
    bool m_classLocked = false;
};

using TrackPtr = std::shared_ptr<Track>;
using TrackList = std::vector<TrackPtr>;
using TrackMap = std::map</*trackId*/ const nx::sdk::Uuid, /*track*/ TrackPtr>;

} // namespace nx::vms_server_plugins::analytics::nx_litert_plugin
