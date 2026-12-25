// Copyright 2018-present Network Optix, Inc. Licensed under MPL 2.0: www.mozilla.org/MPL/2.0/

#pragma once

#include <algorithm>
#include <filesystem>
#include <map>
#include <optional>
#include <vector>

#include <tbm/tracking_by_matching.hpp>

#include <nx/sdk/analytics/helpers/object_metadata.h>
#include <nx/sdk/analytics/rect.h>
#include <nx/sdk/helpers/log_utils.h>
#include <nx/sdk/helpers/uuid_helper.h>
#include <nx/sdk/uuid.h>

#include "config.h"
#include "detection.h"
#include "event.h"
#include "frame.h"
#include "geometry.h"
#include "object_tracker_utils.h"
#include "track.h"

namespace nx::vms_server_plugins::analytics::nx_litert_plugin {

using namespace std::chrono_literals;

class PersonTracker
{
public:
    struct Result
    {
        BestShotList bestShots;
        DetectionList detections;
        EventList events;
        TrackList tracks;
    };

public:
    PersonTracker(
        std::filesystem::path modelDir,
        nx::sdk::LogUtils logUtils,
        const std::shared_ptr<const Config>& config);

    void setConfig(const std::shared_ptr<const Config> config, bool updateFpsOnly = false);
    Result run(
        const Frame& frame,
        const DetectionList& detections,
        bool hasDetections = true,
        bool fromCroppedInference = false);
    bool hasActiveTracks() const;
    size_t activeTrackCount() const noexcept { return m_tracks.size(); }
    size_t activePersonTrackCount() const noexcept;
    bool areAllTracksStationary() const noexcept;
    DetectionList cachedDetections() const;
    std::optional<NormalizedCropRoi> activeTracksBounds() const noexcept;
    std::optional<NormalizedCropRoi> movingTracksBounds() const noexcept;
    void fillStationaryTrackBounds(std::vector<NormalizedCropRoi>& out) const;
    bool isTrackActive(const nx::sdk::Uuid& trackId) const { return m_tracks.find(trackId) != m_tracks.end(); }
    void advanceMissedFrames(size_t missedFrames);
    EventList finishAllTracks();

private:
    Result runImpl(
        const Frame& frame,
        const DetectionList& detections,
        bool hasDetections,
        bool fromCroppedInference);
    std::shared_ptr<Track> getOrCreateTrack(const nx::sdk::Uuid& trackId);
    void copyDetectionsHistoryToTrack(const Frame& frame, int64_t cvTrackId, Track* track) const;
    void processDetection(
        const Frame& frame,
        const std::shared_ptr<DetectionInternal>& detection,
        bool fromCroppedInference);
    void processDetections(
        const Frame& frame,
        const DetectionInternalList& detectionsInternal,
        bool fromCroppedInference);
    EventList generateEvents();
    void cleanupIds();
    void cleanupTracks();
    void cleanup();
    std::shared_ptr<tbm::ITrackerByMatching> createPersonTrackerByMatching(int forgetDelay);
    void finishTracks();
    TrackList extractTracks() const;
    BestShotList extractBestShots(const Frame& frame);

private:
    nx::sdk::LogUtils logUtils;
    std::filesystem::path m_modelDir;
    std::shared_ptr<const Config> m_config;
    std::shared_ptr<tbm::ITrackerByMatching> m_tracker;
    std::unique_ptr<IdMapper> m_idMapper = std::make_unique<IdMapper>();
    TrackMap m_tracks;
    std::optional<int64_t> m_personDetectionStartTimestampUs;
};

} // namespace nx::vms_server_plugins::analytics::nx_litert_plugin
