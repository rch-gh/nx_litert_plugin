// Copyright 2019-present Network Optix, Inc. Licensed under MPL 2.0: www.mozilla.org/MPL/2.0/

#pragma once

#include <filesystem>
#include <optional>

#include <nx/sdk/analytics/helpers/object_metadata.h> //< TODO: Remove the dependency.
#include <nx/sdk/helpers/log_utils.h>

#include "config.h"
#include "object_detector.h"
#include "reid_embedder.h"
#include "roi_processor.h"
#include "track.h"
#include "status.h"
#include "frame.h"
#include "person_tracker.h"

namespace nx::vms_server_plugins::analytics::nx_litert_plugin {

class ObjectDetectionProcessor
{
public:
    struct Result
    {
        BestShotList bestShots;
        DetectionList detections;
        EventList events;
        RoiProcessor::Result roiEvents;
        bool backpressureSkipped = false;
        bool preprocessed = false;
        bool inferred = false;
        bool postprocessed = false;
        bool cropped = false;
        int64_t preprocessUs = 0;
        int64_t inferUs = 0;
        int64_t postprocessUs = 0;
    };

public:
    ObjectDetectionProcessor (
        const std::filesystem::path& modelDir,
        nx::sdk::LogUtils logUtils,
        const std::shared_ptr<const Config>& config = std::make_shared<const Config>());

    Result run(
        const Frame& frame,
        bool needToDetectObjects,
        const std::optional<NormalizedCropRoi>& cropRoi = std::nullopt,
        int priority = 0,
        const std::vector<uint8_t>* motionMask = nullptr,
        int motionGridW = 0,
        int motionGridH = 0);
    void advanceMissedFrames(size_t missedFrames);
    Result resetOnStreamDiscontinuity();
    void setConfig(const std::shared_ptr<const Config> config);
    void setFps(float fps);
    bool isTerminated() const { return m_terminated; };
    bool hasActiveTracks() const { return m_personTracker && m_personTracker->hasActiveTracks(); }
    size_t activeTrackCount() const noexcept { return m_personTracker ? m_personTracker->activeTrackCount() : 0; }
    bool areAllTracksStationary() const noexcept { return m_personTracker && m_personTracker->areAllTracksStationary(); }
    std::optional<NormalizedCropRoi> activeTracksBounds() const noexcept
    {
        return m_personTracker ? m_personTracker->activeTracksBounds() : std::nullopt;
    }
    std::optional<NormalizedCropRoi> movingTracksBounds() const noexcept
    {
        return m_personTracker ? m_personTracker->movingTracksBounds() : std::nullopt;
    }
    void fillStationaryTrackBounds(std::vector<NormalizedCropRoi>& out) const
    {
        if (m_personTracker)
            m_personTracker->fillStationaryTrackBounds(out);
        else
            out.clear();
    }
    bool isTrackActive(const nx::sdk::Uuid& trackId) const { return m_personTracker && m_personTracker->isTrackActive(trackId); }
    void reinitializeObjectTrackerOnFrameSizeChanges(const Frame &frame);

protected:
    nx::sdk::LogUtils logUtils;

private:
    std::unique_ptr<ObjectDetector> m_objectDetector;
    std::unique_ptr<PersonTracker> m_personTracker;
    std::unique_ptr<RoiProcessor> m_roiProcessor;
    ReidEmbedder* m_reidEmbedder = nullptr;
    std::shared_ptr<const Config> m_config;
    std::filesystem::path m_modelDir;
    bool m_terminated = false;

    // Used for checking whether the frame size changed, and for reinitializing the tracker.
    int m_previousFrameWidth = 0;
    int m_previousFrameHeight = 0;
};

} // namespace nx::vms_server_plugins::analytics::nx_litert_plugin
