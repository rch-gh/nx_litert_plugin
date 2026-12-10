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
    detection->domR = trackedDetection.dom_r;
    detection->domG = trackedDetection.dom_g;
    detection->domB = trackedDetection.dom_b;
    detection->hasDominantColor = trackedDetection.has_dom_color;
    detection->isLowConfidence = trackedDetection.is_low_conf;
    detection->isPredicted = trackedDetection.is_predicted;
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
        TrackedObject obj(
            /*rect*/ tbmRect,
            /*confidence*/ detection->confidence,
            /*frame_idx*/ (int) frame.index,
            /*object_id*/ -1, //< Placeholder, to be filled in PersonTracker::process().
            /*class_id*/ detection->classId);
        obj.is_low_conf = detection->isLowConfidence;

        if (!detection->isLowConfidence &&
            frame.uData && frame.vData && frame.uStride > 0 && frame.vStride > 0 &&
            tbmRect.width > 1 && tbmRect.height > 1)
        {
            const int cw = (frame.width + 1) / 2;
            const int ch = (frame.height + 1) / 2;
            const int ux1 = std::clamp(tbmRect.x / 2, 0, cw - 1);
            const int uy1 = std::clamp(tbmRect.y / 2, 0, ch - 1);
            const int ux2 = std::clamp((tbmRect.x + tbmRect.width + 1) / 2, ux1 + 1, cw);
            const int uy2 = std::clamp((tbmRect.y + tbmRect.height + 1) / 2, uy1 + 1, ch);
            const int stepX = std::max(1, (ux2 - ux1) / 8);
            const int stepY = std::max(1, (uy2 - uy1) / 8);

            uint32_t bins[16] = {};
            uint32_t samples = 0;
            for (int y = uy1; y < uy2; y += stepY)
            {
                const uint8_t* uRow = frame.uData + static_cast<size_t>(y) * frame.uStride;
                const uint8_t* vRow = frame.vData + static_cast<size_t>(y) * frame.vStride;
                for (int x = ux1; x < ux2; x += stepX)
                {
                    ++bins[uRow[x] >> 5];
                    ++bins[8 + (vRow[x] >> 5)];
                    ++samples;
                }
            }
            if (samples > 0)
            {
                for (size_t b = 0; b < 16; ++b)
                    obj.chroma_hist[b] = static_cast<uint8_t>((bins[b] * 255U) / samples);
                obj.has_chroma = true;
            }

            if (frame.yData && frame.yStride > 0)
            {
                const int padX = tbmRect.width / 5;
                const int padY = tbmRect.height / 5;
                const int cx1 = std::clamp(tbmRect.x + padX, 0, frame.width - 1);
                const int cy1 = std::clamp(tbmRect.y + padY, 0, frame.height - 1);
                const int cx2 = std::clamp(tbmRect.x + tbmRect.width - padX, cx1 + 1, frame.width);
                const int cy2 = std::clamp(tbmRect.y + tbmRect.height - padY, cy1 + 1, frame.height);
                const int cStepX = std::max(1, (cx2 - cx1) / 8);
                const int cStepY = std::max(1, (cy2 - cy1) / 8);

                uint64_t binScore[64] = {};
                uint64_t binSumR[64] = {};
                uint64_t binSumG[64] = {};
                uint64_t binSumB[64] = {};
                uint64_t binCount[64] = {};

                for (int y = cy1; y < cy2; y += cStepY)
                {
                    const uint8_t* yRow = frame.yData + static_cast<size_t>(y) * frame.yStride;
                    const uint8_t* uRow = frame.uData + static_cast<size_t>(y >> 1) * frame.uStride;
                    const uint8_t* vRow = frame.vData + static_cast<size_t>(y >> 1) * frame.vStride;
                    for (int x = cx1; x < cx2; x += cStepX)
                    {
                        const int Y = static_cast<int>(yRow[x]) - 16;
                        const int U = static_cast<int>(uRow[x >> 1]) - 128;
                        const int V = static_cast<int>(vRow[x >> 1]) - 128;
                        const int c = std::max(0, Y);
                        const int r = std::clamp((298 * c + 409 * V + 128) >> 8, 0, 255);
                        const int g = std::clamp((298 * c - 100 * U - 208 * V + 128) >> 8, 0, 255);
                        const int b = std::clamp((298 * c + 516 * U + 128) >> 8, 0, 255);

                        const int maxCh = std::max({r, g, b});
                        const int minCh = std::min({r, g, b});
                        const uint64_t weight = (maxCh - minCh > 28) ? 3ULL : 1ULL;

                        const size_t bin = ((static_cast<size_t>(r) >> 6) << 4) |
                                           ((static_cast<size_t>(g) >> 6) << 2) |
                                           (static_cast<size_t>(b) >> 6);
                        binScore[bin] += weight;
                        binSumR[bin] += static_cast<uint64_t>(r);
                        binSumG[bin] += static_cast<uint64_t>(g);
                        binSumB[bin] += static_cast<uint64_t>(b);
                        ++binCount[bin];
                    }
                }

                size_t bestBin = 0;
                uint64_t bestScore = 0;
                for (size_t b = 0; b < 64; ++b)
                {
                    if (binScore[b] > bestScore)
                    {
                        bestScore = binScore[b];
                        bestBin = b;
                    }
                }

                if (bestScore > 0 && binCount[bestBin] > 0)
                {
                    int avgR = static_cast<int>(binSumR[bestBin] / binCount[bestBin]);
                    int avgG = static_cast<int>(binSumG[bestBin] / binCount[bestBin]);
                    int avgB = static_cast<int>(binSumB[bestBin] / binCount[bestBin]);
                    const int minRgb = std::min({avgR, avgG, avgB});
                    const int maxRgb = std::max({avgR, avgG, avgB});
                    if (maxRgb - minRgb > 15)
                    {
                        const int lift = minRgb / 2;
                        avgR -= lift;
                        avgG -= lift;
                        avgB -= lift;
                    }
                    const int boostedMax = std::max({avgR, avgG, avgB});
                    constexpr int kTargetBrightness = 250;
                    if (boostedMax <= 0)
                    {
                        avgR = avgG = avgB = kTargetBrightness;
                    }
                    else
                    {
                        avgR = std::clamp((avgR * kTargetBrightness) / boostedMax, 0, 255);
                        avgG = std::clamp((avgG * kTargetBrightness) / boostedMax, 0, 255);
                        avgB = std::clamp((avgB * kTargetBrightness) / boostedMax, 0, 255);
                    }
                    obj.dom_r = static_cast<uint8_t>(avgR);
                    obj.dom_g = static_cast<uint8_t>(avgG);
                    obj.dom_b = static_cast<uint8_t>(avgB);
                    obj.has_dom_color = true;
                }
            }
        }

        result.push_back(std::move(obj));
    }

    return result;
}

DetectionList extractDetectionList(const DetectionInternalList& detectionsInternal)
{
    DetectionList result;
    result.reserve(detectionsInternal.size());
    for (const std::shared_ptr<DetectionInternal>& detection: detectionsInternal)
        result.push_back(detection->detection);
    return result;
}

} // namespace nx::vms_server_plugins::analytics::nx_litert_plugin
