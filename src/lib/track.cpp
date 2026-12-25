// Copyright 2019-present Network Optix, Inc. Licensed under MPL 2.0: www.mozilla.org/MPL/2.0/

#include "track.h"

#include <algorithm>
#include <cmath>

#include "detection.h"

namespace nx::vms_server_plugins::analytics::nx_litert_plugin {

Track::Track(const nx::sdk::Uuid& id, int maxDetectionCount):
    m_id(id),
    m_maxDetectionCount(maxDetectionCount)
{
}

nx::sdk::Uuid Track::id() const
{
    return m_id;
}

std::shared_ptr<BestShot> Track::bestShot() const
{
    return m_bestShot;
}

Status Track::status() const
{
    return m_status;
}

void Track::addDetection(
    int64_t timestampUs,
    const DetectionPtr& detection,
    bool isTrackStarted,
    float boxSmoothingFactor,
    int64_t stationaryDurationUs,
    bool fromCroppedInference)
{
    const size_t maxHistory = m_maxDetectionCount > 0
        ? static_cast<size_t>(m_maxDetectionCount)
        : size_t(120);
    while (detections.size() >= maxHistory)
        detections.pop_front();

    if (isTrackStarted)
    {
        if (detection->isPredicted)
        {
            if (m_status == Status::inactive)
                m_status = Status::started;
            else if (m_status == Status::started)
                m_status = Status::active;
            detection->isStationary = m_isStationary;
            if (m_isStationary && m_hasAnchor)
                detection->boundingBox = m_anchorBox;
            if (m_dominantClassId >= 0)
            {
                if (const CocoClassInfo* domInfo = findCocoClassInfo(m_dominantClassId))
                {
                    detection->classId = domInfo->classId;
                    detection->objectTypeId = domInfo->objectTypeId;
                    detection->subType = m_classLocked ? domInfo->subType : "";
                }
            }
            else if (!m_classLocked)
            {
                detection->subType.clear();
            }
            return;
        }

        ++m_hitCount;
        if (!m_confirmed && (m_hitCount >= 2 || (!detection->isLowConfidence && detection->confidence >= 0.70F)))
            m_confirmed = true;

        if (m_status == Status::inactive && m_confirmed)
            m_status = Status::started;
        else if (m_status == Status::started)
            m_status = Status::active;

        // Confidence-squared class/subType stabilization with hysteresis and statistical lock.
        const float conf = std::clamp(detection->confidence, 0.0F, 1.0F);
        const float classWeight = detection->isLowConfidence ? (0.25F * conf * conf) : (conf * conf);
        m_totalClassScore += classWeight;
        float accScore = 0.0F;
        bool foundClass = false;
        for (auto& entry : m_classScoreHist)
        {
            if (entry.first == detection->classId)
            {
                entry.second += classWeight;
                accScore = entry.second;
                foundClass = true;
                break;
            }
        }
        if (!foundClass)
        {
            m_classScoreHist.emplace_back(detection->classId, classWeight);
            accScore = classWeight;
        }
        if (m_dominantClassId < 0)
        {
            m_dominantClassId = detection->classId;
            m_dominantClassScore = accScore;
        }
        else if (detection->classId == m_dominantClassId)
        {
            m_dominantClassScore = accScore;
        }
        else if (!m_classLocked && accScore > m_dominantClassScore * 1.35F)
        {
            m_dominantClassId = detection->classId;
            m_dominantClassScore = accScore;
        }
        if (!m_classLocked &&
            (m_hitCount >= 5 || (!detection->isLowConfidence && conf >= 0.85F)))
        {
            m_classLocked = true;
        }
        if (m_dominantClassId >= 0)
        {
            if (const CocoClassInfo* domInfo = findCocoClassInfo(m_dominantClassId))
            {
                detection->classId = domInfo->classId;
                detection->objectTypeId = domInfo->objectTypeId;
                detection->subType = m_classLocked ? domInfo->subType : "";
            }
        }
        else if (!m_classLocked)
        {
            detection->subType.clear();
        }

        const Rect rawBoundingBox = detection->boundingBox;

        if (!detections.empty() && boxSmoothingFactor > 0.0F)
        {
            const Rect& prev = detections.back()->boundingBox;
            const Rect& cur = detection->boundingBox;
            const Point prevC = returnCentroid(prev);
            const Point curC = returnCentroid(cur);
            const float boxW = std::max(0.01F, cur.max_corner().x() - cur.min_corner().x());
            const float boxH = std::max(0.01F, cur.max_corner().y() - cur.min_corner().y());
            const float relDisp = std::hypot(
                (curC.x() - prevC.x()) / boxW,
                (curC.y() - prevC.y()) / boxH);
            // Velocity-adaptive EMA: keep stationary boxes steady, respond quickly to fast movement.
            const float baseKeep = std::clamp(boxSmoothingFactor, 0.0F, 0.90F);
            const float keep = baseKeep * std::clamp(1.0F - relDisp * 1.5F, 0.0F, 1.0F);
            const float update = 1.0F - keep;
            const float x1 = std::clamp(update * cur.min_corner().x() + keep * prev.min_corner().x(), 0.0F, 1.0F);
            const float y1 = std::clamp(update * cur.min_corner().y() + keep * prev.min_corner().y(), 0.0F, 1.0F);
            const float x2 = std::clamp(update * cur.max_corner().x() + keep * prev.max_corner().x(), 0.0F, 1.0F);
            const float y2 = std::clamp(update * cur.max_corner().y() + keep * prev.max_corner().y(), 0.0F, 1.0F);
            if (x2 > x1 && y2 > y1)
                detection->boundingBox = Rect({x1, y1}, {x2, y2});
        }

        const Point centroid = returnCentroid(detection->boundingBox);
        if (!m_hasAnchor)
        {
            m_anchorCentroid = centroid;
            m_anchorBox = detection->boundingBox;
            m_anchorTimestampUs = timestampUs;
            m_moveDebounceCount = 0;
            m_hasAnchor = true;
            if (!fromCroppedInference)
                m_isStationary = true;
        }
        else
        {
            const float boxW = std::max(0.01F,
                detection->boundingBox.max_corner().x() - detection->boundingBox.min_corner().x());
            const float boxH = std::max(0.01F,
                detection->boundingBox.max_corner().y() - detection->boundingBox.min_corner().y());
            const float hysteresis = m_isStationary ? 1.4F : 1.0F;
            const float threshX = std::max(0.025F, 0.22F * boxW) * hysteresis;
            const float threshY = std::max(0.025F, 0.22F * boxH) * hysteresis;
            const float normDx = (centroid.x() - m_anchorCentroid.x()) / threshX;
            const float normDy = (centroid.y() - m_anchorCentroid.y()) / threshY;

            const float ix1 = std::max(m_anchorBox.min_corner().x(), detection->boundingBox.min_corner().x());
            const float iy1 = std::max(m_anchorBox.min_corner().y(), detection->boundingBox.min_corner().y());
            const float ix2 = std::min(m_anchorBox.max_corner().x(), detection->boundingBox.max_corner().x());
            const float iy2 = std::min(m_anchorBox.max_corner().y(), detection->boundingBox.max_corner().y());
            const float inter = (ix2 > ix1 && iy2 > iy1) ? ((ix2 - ix1) * (iy2 - iy1)) : 0.0F;
            const float anchorArea = std::max(0.0F, m_anchorBox.max_corner().x() - m_anchorBox.min_corner().x()) *
                                     std::max(0.0F, m_anchorBox.max_corner().y() - m_anchorBox.min_corner().y());
            const float curArea = boxW * boxH;
            const float uni = anchorArea + curArea - inter;
            const float anchorIou = uni > 0.0F ? (inter / uni) : 0.0F;
            const float iouBreakThr = m_isStationary ? 0.55F : 0.65F;

            const bool displaced = ((normDx * normDx + normDy * normDy) > 1.0F) && (anchorIou < iouBreakThr);
            if (displaced && (!m_isStationary || fromCroppedInference))
            {
                if (++m_moveDebounceCount >= 3)
                {
                    m_anchorCentroid = centroid;
                    m_anchorBox = detection->boundingBox;
                    m_anchorTimestampUs = timestampUs;
                    m_moveDebounceCount = 0;
                    m_isStationary = false;
                    m_stoppedEventEmitted = false;
                    if (m_stoppedEventActive)
                    {
                        m_stoppedEventFinishPending = true;
                        m_stoppedEventActive = false;
                    }
                }
            }
            else
            {
                m_moveDebounceCount = 0;
                if (timestampUs - m_anchorTimestampUs >= stationaryDurationUs)
                {
                    m_isStationary = true;
                    if (!m_stoppedEventEmitted)
                    {
                        m_stoppedEventPending = true;
                        m_stoppedEventActive = true;
                        m_stoppedEventEmitted = true;
                    }
                }
            }

            // Hold bounding box pinned to anchor while stationary across both inferred and coasted frames.
            if (m_isStationary && m_hasAnchor)
                detection->boundingBox = m_anchorBox;
        }
        detection->isStationary = m_isStationary;

        if (!detection->isLowConfidence)
        {
            const float candidateScore = detection->bestShotScore > 0.0F
                ? detection->bestShotScore
                : detection->confidence;
            if (m_bestShotScore < 0.0F || candidateScore > m_bestShotScore * 1.10F)
            {
                m_bestShotScore = candidateScore;
                m_bestShot = std::make_shared<BestShot>(BestShot{
                    rawBoundingBox,
                    detection->confidence,
                    detection->timestampUs,
                    m_id,
                });
                m_bestShotDirty = true;
            }
        }
    }

    detections.push_back(detection);
}

BestShotPtr Track::consumeBestShot()
{
    if (!m_bestShotDirty || !m_bestShot)
        return nullptr;
    m_bestShotDirty = false;
    return m_bestShot;
}

bool Track::consumeStoppedEvent()
{
    if (!m_stoppedEventPending)
        return false;
    m_stoppedEventPending = false;
    return true;
}

bool Track::consumeStoppedFinishEvent()
{
    if (!m_stoppedEventFinishPending)
        return false;
    m_stoppedEventFinishPending = false;
    return true;
}

void Track::activate()
{
    m_status = Status::active;
}

void Track::finish()
{
    m_status = Status::finished;
    if (m_stoppedEventActive)
    {
        m_stoppedEventFinishPending = true;
        m_stoppedEventActive = false;
    }

    if (!m_confirmed || m_bestShot || detections.empty())
        return;

    DetectionPtr& bestShotDetection = detections[0];
    for (DetectionPtr& detection: detections)
    {
        if (detection->bestShotScore > bestShotDetection->bestShotScore ||
            (detection->bestShotScore == bestShotDetection->bestShotScore &&
             detection->confidence > bestShotDetection->confidence))
        {
            bestShotDetection = detection;
        }
    }
    m_bestShot = std::make_shared<BestShot>(BestShot({
        bestShotDetection->boundingBox,
        bestShotDetection->confidence,
        bestShotDetection->timestampUs,
        /*trackId*/ m_id,
    }));
    m_bestShotDirty = true;
}

} // namespace nx::vms_server_plugins::analytics::nx_litert_plugin
