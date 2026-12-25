// Copyright 2019-present Network Optix, Inc. Licensed under MPL 2.0: www.mozilla.org/MPL/2.0/

#include "object_detection_processor.h"

#include <cmath>
#include <vector>

#define NX_PRINT_PREFIX (this->logUtils.printPrefix)
#include <nx/sdk/analytics/helpers/object_metadata.h>
#include <nx/sdk/helpers/log_utils.h>

#include "config.h"
#include "exceptions.h"
#include "roi_processor.h"
#include "track.h"

namespace nx::vms_server_plugins::analytics::nx_litert_plugin {

using namespace std::string_literals;

using namespace nx::sdk;
using namespace nx::sdk::analytics;

ObjectDetectionProcessor::ObjectDetectionProcessor(
    const std::filesystem::path& modelDir,
    LogUtils logUtils,
    const std::shared_ptr<const Config>& config)
    :
    m_config(config),
    m_modelDir(modelDir),
    logUtils(logUtils),
    m_objectDetector(std::make_unique<ObjectDetector>(modelDir, logUtils, config)),
    m_personTracker(std::make_unique<PersonTracker>(modelDir, logUtils, config)),
    m_roiProcessor(std::make_unique<RoiProcessor>(logUtils, config)),
    m_reidEmbedder(ReidEmbedder::isAvailable() ? &ReidEmbedder::sharedInstance() : nullptr)
{
}

ObjectDetectionProcessor::Result ObjectDetectionProcessor::run(
    const Frame& frame,
    bool needToDetectObjects,
    const std::optional<NormalizedCropRoi>& cropRoi,
    int priority,
    const std::vector<uint8_t>* motionMask,
    int motionGridW,
    int motionGridH)
{
    if (m_terminated || !m_config || m_config->modelType == ModelType::none)
        return {};

    Result result;

    reinitializeObjectTrackerOnFrameSizeChanges(frame);

    DetectionList detections;
    ObjectDetector::RunStats detectorStats;
    if (needToDetectObjects)
    {
        try
        {
            detections = m_objectDetector->run(frame, &detectorStats, cropRoi, priority);
        }
        catch (const ObjectDetectionError& e)
        {
            m_terminated = true;
            throw FrameProcessingError("Object detection error: "s + e.what());
        }
    }

    if (detections.empty() &&
        (!m_personTracker->hasActiveTracks() ||
         (!needToDetectObjects && m_personTracker->areAllTracksStationary())))
    {
        DetectionList cached;
        if (!needToDetectObjects && m_personTracker->hasActiveTracks())
            cached = m_personTracker->cachedDetections();
        return {
            {},
            std::move(cached),
            {},
            {},
            detectorStats.backpressureSkipped,
            detectorStats.preprocessed,
            detectorStats.inferred,
            detectorStats.postprocessed,
            detectorStats.cropped,
            detectorStats.preprocessUs,
            detectorStats.inferUs,
            detectorStats.postprocessUs,
        };
    }

    // Annotate each detection with whether actual luma motion overlaps its own bounding box.
    // Objects outside the motion ROI start as Stationary; objects inside start as Moving.
    if (motionMask && !motionMask->empty() && motionGridW > 0 && motionGridH > 0)
    {
        for (const auto& det : detections)
        {
            if (!det)
                continue;
            const int c0 = std::clamp(static_cast<int>(std::floor(det->boundingBox.min_corner().x() * motionGridW)), 0, motionGridW - 1);
            const int c1 = std::clamp(static_cast<int>(std::ceil(det->boundingBox.max_corner().x() * motionGridW)) - 1, c0, motionGridW - 1);
            const int r0 = std::clamp(static_cast<int>(std::floor(det->boundingBox.min_corner().y() * motionGridH)), 0, motionGridH - 1);
            const int r1 = std::clamp(static_cast<int>(std::ceil(det->boundingBox.max_corner().y() * motionGridH)) - 1, r0, motionGridH - 1);
            const int boxCells = std::max(1, (c1 - c0 + 1) * (r1 - r0 + 1));
            const int requiredCells = (boxCells <= 4) ? 1 : 2;
            int activeCells = 0;
            for (int gy = r0; gy <= r1 && activeCells < requiredCells; ++gy)
            {
                for (int gx = c0; gx <= c1; ++gx)
                {
                    const int idx = gy * motionGridW + gx;
                    const size_t byteIdx = static_cast<size_t>(idx / 8);
                    if (byteIdx < motionMask->size() &&
                        ((*motionMask)[byteIdx] & static_cast<uint8_t>(1u << (idx % 8))) != 0)
                    {
                        if (++activeCells >= requiredCells)
                            break;
                    }
                }
            }
            det->hasLocalMotion = (activeCells >= requiredCells);
        }
    }
    else
    {
        // When no motion mask is available (motion gating disabled or initial frame),
        // default to true so newly appearing objects are not falsely frozen as Stationary.
        for (const auto& det : detections)
        {
            if (det)
                det->hasLocalMotion = true;
        }
    }

    // Run embedded CPU OSNet-x0.25 Re-ID strictly on person detections when there are
    // multiple people present (2+ detections or 2+ active person tracks for occlusion recovery).
    if (m_reidEmbedder && !detections.empty())
    {
        size_t personCount = 0;
        for (const auto& det : detections)
        {
            if (det && det->classId == 0 && !det->isLowConfidence && det->hasLocalMotion)
                ++personCount;
        }
        if (personCount >= 2 ||
            (personCount >= 1 && m_personTracker->activePersonTrackCount() >= 2))
        {
            const auto reidStart = std::chrono::high_resolution_clock::now();
            for (const auto& det : detections)
            {
                if (det && det->classId == 0 && !det->isLowConfidence && det->hasLocalMotion)
                    m_reidEmbedder->extractEmbedding(frame, det->boundingBox, det->reidEmbedding);
            }
            const auto reidEnd = std::chrono::high_resolution_clock::now();
            detectorStats.postprocessUs +=
                std::chrono::duration_cast<std::chrono::microseconds>(reidEnd - reidStart).count();
        }
    }

    PersonTracker::Result trackerResult;
    try
    {
        const bool hasDetections = needToDetectObjects && !detectorStats.backpressureSkipped;
        trackerResult = m_personTracker->run(
            frame, detections, hasDetections, detectorStats.cropped);
    }
    catch (const ObjectTrackingError& e)
    {
        m_terminated = true;
        throw FrameProcessingError("Object tracking error: "s + e.what());
    }

    RoiProcessor::Result roiEvents;
    try
    {
        roiEvents = m_roiProcessor->run(
            trackerResult.tracks,
            trackerResult.events,
            !needToDetectObjects);
    }
    catch (const RoiError &e)
    {
        m_terminated = true;
        throw FrameProcessingError("Regions of interests error: "s + e.what());
    }

    return {
        trackerResult.bestShots,
        trackerResult.detections,
        trackerResult.events,
        roiEvents,
        detectorStats.backpressureSkipped,
        detectorStats.preprocessed,
        detectorStats.inferred,
        detectorStats.postprocessed,
        detectorStats.cropped,
        detectorStats.preprocessUs,
        detectorStats.inferUs,
        detectorStats.postprocessUs,
    };
}

void ObjectDetectionProcessor::advanceMissedFrames(size_t missedFrames)
{
    if (m_terminated || !m_personTracker || missedFrames == 0)
        return;

    if (m_personTracker->hasActiveTracks())
        m_personTracker->advanceMissedFrames(missedFrames);
}

ObjectDetectionProcessor::Result ObjectDetectionProcessor::resetOnStreamDiscontinuity()
{
    if (m_terminated)
        return {};

    Result result;
    if (m_personTracker && m_personTracker->hasActiveTracks())
    {
        try
        {
            result.events = m_personTracker->finishAllTracks();
            if (m_roiProcessor && !result.events.empty())
                result.roiEvents = m_roiProcessor->run({}, result.events, true);
        }
        catch (const std::exception& e)
        {
            m_terminated = true;
            throw FrameProcessingError("Stream discontinuity reset error: "s + e.what());
        }
    }

    m_personTracker = std::make_unique<PersonTracker>(m_modelDir, logUtils, m_config);
    m_roiProcessor = std::make_unique<RoiProcessor>(logUtils, m_config);
    return result;
}

void ObjectDetectionProcessor::setConfig(const std::shared_ptr<const Config> config)
{
    m_config = config;
    m_objectDetector->setConfig(config);
    m_personTracker->setConfig(config);
    m_roiProcessor->setConfig(config);
}

void ObjectDetectionProcessor::reinitializeObjectTrackerOnFrameSizeChanges(const Frame& frame)
{
    const bool frameSizeUnset = m_previousFrameWidth == 0 && m_previousFrameHeight == 0;
    if (frameSizeUnset)
    {
        m_previousFrameWidth = frame.width;
        m_previousFrameHeight = frame.height;
        return;
    }

    const bool frameSizeChanged = frame.width != m_previousFrameWidth ||
        frame.height != m_previousFrameHeight;
    if (frameSizeChanged)
    {
        m_personTracker = std::make_unique<PersonTracker>(m_modelDir, logUtils, m_config);
        m_previousFrameWidth = frame.width;
        m_previousFrameHeight = frame.height;
    }
}

void ObjectDetectionProcessor::setFps(float fps)
{
    Config newConfig(*m_config);
    newConfig.fps = fps;
    m_config = std::make_shared<const Config>(newConfig);
    m_personTracker->setConfig(m_config, /*updateFpsOnly*/ true);
}

} // namespace nx::vms_server_plugins::analytics::nx_litert_plugin
