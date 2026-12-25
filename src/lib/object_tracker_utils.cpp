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
    detection->hasLocalMotion = trackedDetection.has_local_motion;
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
        obj.has_local_motion = detection->hasLocalMotion;
        if (!detection->reidEmbedding.empty())
            obj.reid_embedding = detection->reidEmbedding;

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

            if (frame.yData && frame.uData && frame.vData && frame.yStride > 0 && frame.uStride > 0 && frame.vStride > 0)
            {
                auto yuvToRgb = [](int yVal, int uVal, int vVal, int& r, int& g, int& b) {
                    const int c = std::max(0, yVal - 16);
                    const int u = uVal - 128;
                    const int v = vVal - 128;
                    r = std::clamp((298 * c + 409 * v + 128) >> 8, 0, 255);
                    g = std::clamp((298 * c - 100 * u - 208 * v + 128) >> 8, 0, 255);
                    b = std::clamp((298 * c + 516 * u + 128) >> 8, 0, 255);
                };

                // 1) Sample surrounding border ring immediately outside tbmRect to model background.
                uint32_t bgCount[64] = {};
                uint32_t bgTotal = 0;
                const int bgPadX = std::max(4, tbmRect.width / 5);
                const int bgPadY = std::max(4, tbmRect.height / 5);
                const int ox1 = std::clamp(tbmRect.x - bgPadX, 0, frame.width - 1);
                const int oy1 = std::clamp(tbmRect.y - bgPadY, 0, frame.height - 1);
                const int ox2 = std::clamp(tbmRect.x + tbmRect.width + bgPadX, ox1 + 1, frame.width);
                const int oy2 = std::clamp(tbmRect.y + tbmRect.height + bgPadY, oy1 + 1, frame.height);
                const int oStepX = std::max(1, (ox2 - ox1) / 12);
                const int oStepY = std::max(1, (oy2 - oy1) / 12);
                const int bx1 = tbmRect.x;
                const int by1 = tbmRect.y;
                const int bx2 = tbmRect.x + tbmRect.width;
                const int by2 = tbmRect.y + tbmRect.height;

                for (int y = oy1; y < oy2; y += oStepY)
                {
                    const uint8_t* yRow = frame.yData + static_cast<size_t>(y) * frame.yStride;
                    const uint8_t* uRow = frame.uData + static_cast<size_t>(y >> 1) * frame.uStride;
                    const uint8_t* vRow = frame.vData + static_cast<size_t>(y >> 1) * frame.vStride;
                    const bool inBoxY = (y >= by1 && y < by2);
                    for (int x = ox1; x < ox2; x += oStepX)
                    {
                        if (inBoxY && x >= bx1 && x < bx2)
                            continue;
                        int r = 0, g = 0, b = 0;
                        yuvToRgb(yRow[x], uRow[x >> 1], vRow[x >> 1], r, g, b);
                        const size_t bin = ((static_cast<size_t>(r) >> 6) << 4) |
                                           ((static_cast<size_t>(g) >> 6) << 2) |
                                           (static_cast<size_t>(b) >> 6);
                        ++bgCount[bin];
                        ++bgTotal;
                    }
                }

                // 2) Sample inner 60% of the box with center tent weighting (no saturation bias).
                const int padX = tbmRect.width / 5;
                const int padY = tbmRect.height / 5;
                const int cx1 = std::clamp(tbmRect.x + padX, 0, frame.width - 1);
                const int cy1 = std::clamp(tbmRect.y + padY, 0, frame.height - 1);
                const int cx2 = std::clamp(tbmRect.x + tbmRect.width - padX, cx1 + 1, frame.width);
                const int cy2 = std::clamp(tbmRect.y + tbmRect.height - padY, cy1 + 1, frame.height);
                const int cStepX = std::max(1, (cx2 - cx1) / 8);
                const int cStepY = std::max(1, (cy2 - cy1) / 8);
                const float midX = 0.5F * static_cast<float>(cx1 + cx2);
                const float midY = 0.5F * static_cast<float>(cy1 + cy2);
                const float halfW = std::max(1.0F, 0.5F * static_cast<float>(cx2 - cx1));
                const float halfH = std::max(1.0F, 0.5F * static_cast<float>(cy2 - cy1));

                float binScore[64] = {};
                uint64_t binSumR[64] = {};
                uint64_t binSumG[64] = {};
                uint64_t binSumB[64] = {};
                uint64_t binCount[64] = {};

                for (int y = cy1; y < cy2; y += cStepY)
                {
                    const uint8_t* yRow = frame.yData + static_cast<size_t>(y) * frame.yStride;
                    const uint8_t* uRow = frame.uData + static_cast<size_t>(y >> 1) * frame.uStride;
                    const uint8_t* vRow = frame.vData + static_cast<size_t>(y >> 1) * frame.vStride;
                    const float wy = std::max(0.15F, 1.0F - std::abs(static_cast<float>(y) - midY) / halfH);
                    for (int x = cx1; x < cx2; x += cStepX)
                    {
                        int r = 0, g = 0, b = 0;
                        yuvToRgb(yRow[x], uRow[x >> 1], vRow[x >> 1], r, g, b);
                        const float wx = std::max(0.15F, 1.0F - std::abs(static_cast<float>(x) - midX) / halfW);
                        const float weight = wx * wy;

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

                // 3) Down-weight bins heavily present in the surrounding background ring.
                size_t bestBin = 0;
                float bestScore = 0.0F;
                size_t fallbackBin = 0;
                float fallbackScore = 0.0F;
                const float invBgTotal = bgTotal > 0 ? (1.0F / static_cast<float>(bgTotal)) : 0.0F;
                for (size_t b = 0; b < 64; ++b)
                {
                    if (binScore[b] <= 0.0F)
                        continue;
                    if (binScore[b] > fallbackScore)
                    {
                        fallbackScore = binScore[b];
                        fallbackBin = b;
                    }
                    const float bgFrac = static_cast<float>(bgCount[b]) * invBgTotal;
                    const float fgScore = binScore[b] * std::max(0.0F, 1.0F - 1.5F * bgFrac);
                    if (fgScore > bestScore)
                    {
                        bestScore = fgScore;
                        bestBin = b;
                    }
                }

                if (bestScore <= 0.0F && fallbackScore > 0.0F)
                {
                    bestBin = fallbackBin;
                    bestScore = fallbackScore;
                }

                if (bestScore > 0.0F && binCount[bestBin] > 0)
                {
                    // Preserve true RGB so dark, brown, gray, and white objects classify accurately.
                    const int avgR = std::clamp(static_cast<int>(binSumR[bestBin] / binCount[bestBin]), 0, 255);
                    const int avgG = std::clamp(static_cast<int>(binSumG[bestBin] / binCount[bestBin]), 0, 255);
                    const int avgB = std::clamp(static_cast<int>(binSumB[bestBin] / binCount[bestBin]), 0, 255);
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
