// Copyright 2018-present Network Optix, Inc. Licensed under MPL 2.0: www.mozilla.org/MPL/2.0/

#include "person_tracker.h"

#include <cmath>

#include "exceptions.h"

namespace nx::vms_server_plugins::analytics::nx_litert_plugin {

namespace {

float computeBestShotScore(const Frame& frame, const Detection& det)
{
    const float x1 = std::clamp(det.boundingBox.min_corner().x(), 0.0F, 1.0F);
    const float y1 = std::clamp(det.boundingBox.min_corner().y(), 0.0F, 1.0F);
    const float x2 = std::clamp(det.boundingBox.max_corner().x(), 0.0F, 1.0F);
    const float y2 = std::clamp(det.boundingBox.max_corner().y(), 0.0F, 1.0F);
    const float boxW = x2 - x1;
    const float boxH = y2 - y1;
    if (boxW <= 0.0F || boxH <= 0.0F)
        return det.confidence;

    float sharpnessScore = 0.0F;
    if (frame.yData && frame.width > 1 && frame.height > 1 && frame.yStride >= frame.width)
    {
        const int px1 = std::clamp(static_cast<int>(x1 * frame.width), 0, frame.width - 2);
        const int py1 = std::clamp(static_cast<int>(y1 * frame.height), 0, frame.height - 2);
        const int px2 = std::clamp(static_cast<int>(x2 * frame.width), px1 + 1, frame.width - 1);
        const int py2 = std::clamp(static_cast<int>(y2 * frame.height), py1 + 1, frame.height - 1);
        const int stepX = std::max(1, (px2 - px1) / 8);
        const int stepY = std::max(1, (py2 - py1) / 8);

        int gradSum = 0;
        int sampleCount = 0;
        for (int y = py1; y < py2; y += stepY)
        {
            const uint8_t* row = frame.yData + static_cast<size_t>(y) * frame.yStride;
            const uint8_t* nextRow = row + frame.yStride;
            for (int x = px1; x < px2; x += stepX)
            {
                gradSum += std::abs(static_cast<int>(row[x + 1]) - static_cast<int>(row[x])) +
                           std::abs(static_cast<int>(nextRow[x]) - static_cast<int>(row[x]));
                ++sampleCount;
            }
        }
        if (sampleCount > 0)
        {
            const float avgGrad = static_cast<float>(gradSum) / static_cast<float>(sampleCount);
            sharpnessScore = std::min(1.0F, avgGrad / 32.0F);
        }
    }

    const float sizeScore = std::min(1.0F, std::sqrt(boxW * boxH) * 2.0F);
    const float marginScore = (x1 > 0.02F && y1 > 0.02F && x2 < 0.98F && y2 < 0.98F) ? 1.0F : 0.7F;
    return det.confidence * (0.50F + 0.25F * sharpnessScore + 0.15F * sizeScore + 0.10F * marginScore);
}

} // namespace

using namespace std::string_literals;
using namespace tbm;
using namespace nx::sdk;
using namespace nx::sdk::analytics;

PersonTracker::PersonTracker(
    std::filesystem::path modelDir,
    LogUtils logUtils,
    const std::shared_ptr<const Config>& config)
    :
    logUtils(std::move(logUtils)),
    m_modelDir(std::move(modelDir))
{
    setConfig(config);
}

void PersonTracker::setConfig(const std::shared_ptr<const Config> config, bool updateFpsOnly)
{
    m_config = config;
    if (updateFpsOnly && m_tracker)
    {
        TrackerParams params = m_tracker->params();
        params.forget_delay = static_cast<size_t>(std::clamp(config->minFrameCountIntervalBetweenTracks(), 0, 10000));
        params.forget_delay_us = static_cast<uint64_t>(std::max<int64_t>(1, config->minIntervalBetweenTracks.count())) * 1000000ULL;
        m_tracker->setParams(params);
        return;
    }
    m_tracks.clear();
    m_idMapper = std::make_unique<IdMapper>();
    m_personDetectionStartTimestampUs = std::nullopt;
    m_tracker = createPersonTrackerByMatching(config->minFrameCountIntervalBetweenTracks());
}

bool PersonTracker::hasActiveTracks() const
{
    return !m_tracks.empty() || (m_tracker && !m_tracker->tracks().empty());
}

bool PersonTracker::areAllTracksStationary() const noexcept
{
    if (m_tracks.empty())
        return false;
    for (const auto& pair : m_tracks)
    {
        if (!pair.second || !pair.second->isStationary())
            return false;
    }
    return true;
}

DetectionList PersonTracker::cachedDetections() const
{
    DetectionList result;
    result.reserve(m_tracks.size());
    for (const auto& pair : m_tracks)
    {
        const TrackPtr& track = pair.second;
        if (!track || track->detections.empty())
            continue;
        const auto& det = track->detections.back();
        if (!det)
            continue;
        if (m_config && m_config->ignoreStationaryObjects && det->isStationary)
            continue;
        result.push_back(std::make_shared<Detection>(*det));
    }
    return result;
}

std::optional<NormalizedCropRoi> PersonTracker::activeTracksBounds() const noexcept
{
    NormalizedCropRoi bounds{1.0F, 1.0F, 0.0F, 0.0F};
    bool any = false;
    for (const auto& pair : m_tracks)
    {
        if (!pair.second || pair.second->detections.empty())
            continue;
        const auto& box = pair.second->detections.back()->boundingBox;
        bounds.xMin = std::min(bounds.xMin, std::clamp(box.min_corner().x(), 0.0F, 1.0F));
        bounds.yMin = std::min(bounds.yMin, std::clamp(box.min_corner().y(), 0.0F, 1.0F));
        bounds.xMax = std::max(bounds.xMax, std::clamp(box.max_corner().x(), 0.0F, 1.0F));
        bounds.yMax = std::max(bounds.yMax, std::clamp(box.max_corner().y(), 0.0F, 1.0F));
        any = true;
    }
    if (!any || bounds.xMax <= bounds.xMin || bounds.yMax <= bounds.yMin)
        return std::nullopt;
    return bounds;
}

void PersonTracker::advanceMissedFrames(size_t missedFrames)
{
    if (m_tracker && missedFrames > 0)
        m_tracker->advanceLostTracks(missedFrames);
}

EventList PersonTracker::finishAllTracks()
{
    if (m_tracks.empty())
        return {};

    for (auto& pair: m_tracks)
    {
        if (pair.second)
            pair.second->finish();
    }

    EventList events = generateEvents();
    m_tracks.clear();
    m_personDetectionStartTimestampUs = std::nullopt;
    return events;
}

PersonTracker::Result PersonTracker::run(
    const Frame& frame,
    const DetectionList& detections,
    bool hasDetections)
{
    try
    {
        return runImpl(frame, detections, hasDetections);
    }
    catch (const std::exception& e)
    {
        throw ObjectTrackingError(e.what());
    }
}

//-------------------------------------------------------------------------------------------------
// private

PersonTracker::Result PersonTracker::runImpl(
    const Frame& frame,
    const DetectionList& detections,
    bool hasDetections)
{
    TrackedObjects detectionsToTrack = convertDetectionsToTrackedObjects(frame, detections);

    // Perform tracking and extract tracked detections.
    m_tracker->process(frame.mat, detectionsToTrack, (uint64_t) frame.timestampUs, hasDetections);
    const TrackedObjects trackedDetections = m_tracker->trackedDetections();

    DetectionInternalList detectionsInternal =
        convertTrackedObjectsToDetections(frame, trackedDetections, m_idMapper.get());

    processDetections(frame, detectionsInternal);

    finishTracks();

    EventList events = generateEvents();
    BestShotList bestShots = extractBestShots();

    cleanup();

    DetectionList resultingDetections = extractDetectionList(detectionsInternal);
    if (m_config && m_config->ignoreStationaryObjects)
    {
        resultingDetections.erase(
            std::remove_if(
                resultingDetections.begin(),
                resultingDetections.end(),
                [](const DetectionPtr& det) { return det && det->isStationary; }),
            resultingDetections.end());
    }

    return {
        std::move(bestShots),
        std::move(resultingDetections),
        std::move(events),
        std::move(extractTracks()),
    };
}

BestShotList PersonTracker::extractBestShots()
{
    BestShotList result;
    for (const auto& pair: m_tracks)
    {
        const TrackPtr& track = pair.second;
        if (!track || track->detections.empty())
            continue;
        if (auto bestShot = track->consumeBestShot())
            result.push_back(std::move(bestShot));
    }
    return result;
}

TrackList PersonTracker::extractTracks() const
{
    TrackList result;
    result.reserve(m_tracks.size());
    for (const auto& pair: m_tracks)
        result.push_back(pair.second);
    return result;
}

void PersonTracker::finishTracks()
{
    const auto& tbmTracks = m_tracker->tracks();
    for (const auto& pair: tbmTracks)
    {
        const size_t tbmTrackId = pair.first;
        const tbm::Track& tbmTrack = pair.second;

        const Uuid trackId = m_idMapper->get(tbmTrack.first_object.object_id);

        if (m_tracker->isTrackForgotten(tbmTrackId))
        {
            if (m_tracks.find(trackId) != m_tracks.end())
                m_tracks[trackId]->finish();
        }
    }
}

std::shared_ptr<ITrackerByMatching> PersonTracker::createPersonTrackerByMatching(int forgetDelay)
{
    TrackerParams params;

    params.min_track_duration = 0;
    params.aff_thr_fast = 0.25F;
    params.motion_affinity_w = 0.6F;
    params.iou_weight = 0.80F;
    params.low_conf_iou_thr = 0.40F;
    params.iou_gate_thr = 0.10F;
    params.min_det_conf = 0.30F;
    params.max_coast_inferences = 1;
    params.max_coast_duration_us = 1250000ULL;
    params.predict = 6;
    params.drop_forgotten_tracks = false; //< To detect just finished tracks
    params.forget_delay = static_cast<size_t>(std::clamp(forgetDelay, 0, 10000));
    params.forget_delay_us = m_config
        ? static_cast<uint64_t>(std::max<int64_t>(1, m_config->minIntervalBetweenTracks.count())) * 1000000ULL
        : 5000000ULL;
    params.max_num_objects_in_track = 0; //< Unlimited
    params.bbox_aspect_ratios_range = Vec2f(0.15F, 6.0F);
    params.bbox_heights_range = Vec2f(2.0F, 4320.0F);

    std::shared_ptr<ITrackerByMatching> tracker = createTrackerByMatching(params);

    static const Size kDescriptorFastSize(16, 32);
    std::shared_ptr<IImageDescriptor> descriptorFast =
        std::make_shared<ResizedImageDescriptor>(kDescriptorFastSize);
    std::shared_ptr<IDescriptorDistance> distanceFast =
        std::make_shared<MatchTemplateDistance>();

    tracker->setDescriptorFast(descriptorFast);
    tracker->setDistanceFast(distanceFast);

    return tracker;
}

void PersonTracker::cleanupIds()
{
    std::set<Uuid> validIds;
    for (const auto& pair: m_tracks)
        validIds.insert(pair.first);
    m_idMapper->removeAllExcept(validIds);
}

void PersonTracker::cleanupTracks()
{
    for (const auto& pair: m_tracker->tracks())
    {
        const auto tbmTrackId = (int64_t) pair.first;
        if (m_tracker->isTrackForgotten((size_t) tbmTrackId))
        {
            const tbm::Track& tbmTrack = pair.second;
            const Uuid trackId = m_idMapper->get(tbmTrack.first_object.object_id);
            m_tracks.erase(trackId);
        }
    }
}

void PersonTracker::cleanup()
{
    cleanupTracks();
    m_tracker->dropForgottenTracks();
    cleanupIds();
}

std::shared_ptr<Track> PersonTracker::getOrCreateTrack(const Uuid& trackId)
{
    std::shared_ptr<Track> result;
    if (m_tracks.find(trackId) == m_tracks.end())
    {
        result = std::make_shared<Track>(
            /*id*/ trackId,
            /*maxDetectionCount*/ m_tracker->params().max_num_objects_in_track);
        m_tracks.insert(std::make_pair(trackId, result));
    }
    else
    {
        result = m_tracks[trackId];
    }
    return result;
}

void PersonTracker::copyDetectionsHistoryToTrack(
    const Frame& frame,
    int64_t tbmTrackId,
    Track* track) const
{
    const tbm::Track& tbmTrack = m_tracker->tracks().at((size_t) tbmTrackId);
    for (const TrackedObject& trackedDetection: tbmTrack.objects)
    {
        if ((int64_t) trackedDetection.timestamp == frame.timestampUs)
            continue;

        std::shared_ptr<const DetectionInternal> detection = convertTrackedObjectToDetection(
            frame,
            trackedDetection,
            m_idMapper.get());
        track->addDetection(
            (int64_t) trackedDetection.timestamp,
            detection->detection,
            /*isTrackStarted*/ false);
    }
}

void PersonTracker::processDetection(
    const Frame& frame,
    const std::shared_ptr<DetectionInternal>& detection)
{
    const int64_t tbmTrackId = detection->cvTrackId;
    TrackPtr track = getOrCreateTrack(m_idMapper->get(tbmTrackId));

    if (!detection->detection->isPredicted)
        detection->detection->bestShotScore = computeBestShotScore(frame, *detection->detection);

    const float smoothingFactor = m_config ? m_config->boxSmoothingFactor : 0.0F;
    const int64_t stationaryDurationUs = m_config
        ? static_cast<int64_t>(m_config->stationaryDuration.count()) * 1000000LL
        : 10000000LL;
    track->addDetection(
        frame.timestampUs,
        detection->detection,
        /*isTrackStarted*/ true,
        smoothingFactor,
        stationaryDurationUs);

    const Status trackStatus = track->status();

    if (trackStatus == Status::started)
        copyDetectionsHistoryToTrack(frame, tbmTrackId, track.get());
}

void PersonTracker::processDetections(
    const Frame& frame,
    const DetectionInternalList& detectionsInternal)
{
    for (const DetectionInternalPtr& detection: detectionsInternal)
        processDetection(frame, detection);
}

EventList PersonTracker::generateEvents()
{
    if (m_tracks.empty())
        return {};

    EventList result;
    bool allTracksAreFinished = true;

    for (const auto& pair: m_tracks)
    {
        const TrackPtr& track = pair.second;
        if (!track || track->detections.empty())
            continue;

        if (track->status() == Status::started)
        {
            track->activate();

            const auto objectEnterEvent = std::make_shared<PersonDetected>(PersonDetected{
                track->detections[0]->timestampUs,
                track->id(),
            });
            result.push_back(objectEnterEvent);

            if (!m_personDetectionStartTimestampUs)
            {
                const auto timestampUs = track->detections[0]->timestampUs;
                result.push_back(std::make_shared<PeopleDetected>(timestampUs));

                m_personDetectionStartTimestampUs = timestampUs;
            }

            allTracksAreFinished = false;
        }
        else if (track->status() == Status::finished)
        {
            if (track->isConfirmed())
            {
                const auto event = std::make_shared<PersonLost>(PersonLost{
                    track->detections[track->detections.size() - 1]->timestampUs,
                    track->id(),
                });
                result.push_back(event);
            }
        }
        else
        {
            allTracksAreFinished = false;
        }

        if (track->consumeStoppedEvent() && !track->detections.empty())
        {
            result.push_back(std::make_shared<StoppedObject>(
                track->detections.back()->timestampUs,
                track->id()));
        }
    }

    if (m_personDetectionStartTimestampUs && allTracksAreFinished)
    {
        const auto& track = m_tracks.begin()->second;
        if (track && !track->detections.empty())
        {
            const auto timestampUs = track->detections.back()->timestampUs;
            result.push_back(std::make_shared<PeopleDetected>(
                timestampUs, timestampUs - *m_personDetectionStartTimestampUs));
        }

        m_personDetectionStartTimestampUs = std::nullopt;
    }

    return result;
}

} // namespace nx::vms_server_plugins::analytics::nx_litert_plugin
