// Copyright 2019-present Network Optix, Inc. Licensed under MPL 2.0: www.mozilla.org/MPL/2.0/

#pragma once

#include <cstdint>
#include <utility>

#include <nx/sdk/analytics/i_uncompressed_video_frame.h>
#include <tbm/tbm_types.hpp>

namespace nx::vms_server_plugins::analytics::nx_litert_plugin {

struct NormalizedCropRoi
{
    float xMin = 0.0F;
    float yMin = 0.0F;
    float xMax = 1.0F;
    float yMax = 1.0F;

    bool isFullFrame() const
    {
        return xMin <= 0.0F && yMin <= 0.0F && xMax >= 1.0F && yMax >= 1.0F;
    }
};

/**
 * Non-owning view of a YUV420 (I420) video frame.
 * `mat` wraps the Y (luma) plane for lightweight grayscale tracking in tbm.
 */
struct Frame
{
    const int width;
    const int height;
    const int64_t timestampUs;
    const int64_t index;
    const tbm::Mat mat;
    const uint8_t* const yData;
    const int yStride;
    const uint8_t* const uData;
    const int uStride;
    const uint8_t* const vData;
    const int vStride;
    NormalizedCropRoi motionRoi;

public:
    Frame(
        int width,
        int height,
        int64_t timestampUs,
        int64_t index,
        const uint8_t* yData,
        int yStride,
        const uint8_t* uData,
        int uStride,
        const uint8_t* vData,
        int vStride):
        width(width),
        height(height),
        timestampUs(timestampUs),
        index(index),
        mat(
            /*rows*/ height,
            /*cols*/ width,
            /*dtype*/ tbm::DataType::U8,
            /*channels*/ 1,
            /*ext_data*/ (void*) yData,
            /*ext_step*/ (size_t) yStride),
        yData(yData),
        yStride(yStride),
        uData(uData),
        uStride(uStride),
        vData(vData),
        vStride(vStride)
    {
    }

    Frame(const nx::sdk::analytics::IUncompressedVideoFrame* frame, int64_t index):
        width(frame->width()),
        height(frame->height()),
        timestampUs(frame->timestampUs()),
        index(index),
        mat(
            /*rows*/ height,
            /*cols*/ width,
            /*dtype*/ tbm::DataType::U8,
            /*channels*/ 1, //< Y (luma) plane from YUV420
            /*ext_data*/ (void*) frame->data(0),
            /*ext_step*/ (size_t) frame->lineSize(0)),
        yData(reinterpret_cast<const uint8_t*>(frame->data(0))),
        yStride(frame->lineSize(0)),
        uData(reinterpret_cast<const uint8_t*>(frame->data(1))),
        uStride(frame->lineSize(1)),
        vData(reinterpret_cast<const uint8_t*>(frame->data(2))),
        vStride(frame->lineSize(2))
    {
    }
};

} // namespace nx::vms_server_plugins::analytics::nx_litert_plugin
