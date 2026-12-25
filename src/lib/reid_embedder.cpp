// Copyright 2019-present Network Optix, Inc. Licensed under MPL 2.0: www.mozilla.org/MPL/2.0/

#include "reid_embedder.h"

#include <algorithm>
#include <cmath>

#include <libyuv.h>

#ifdef NX_HAS_EMBEDDED_OSNET
#include "tflite/interpreter.h"
#include "tflite/interpreter_builder.h"
#include "tflite/kernels/register.h"
#include "tflite/model.h"
#endif

namespace nx::vms_server_plugins::analytics::nx_litert_plugin {

#ifdef NX_HAS_EMBEDDED_OSNET
extern const std::uint8_t kOsnetModelData[];
extern const std::size_t kOsnetModelSize;
#endif

ReidEmbedder::ReidEmbedder() noexcept = default;
ReidEmbedder::~ReidEmbedder() noexcept = default;

bool ReidEmbedder::isAvailable() noexcept
{
#ifdef NX_HAS_EMBEDDED_OSNET
    return kOsnetModelSize > 0;
#else
    return false;
#endif
}

ReidEmbedder& ReidEmbedder::sharedInstance() noexcept
{
    static ReidEmbedder instance;
    return instance;
}

float ReidEmbedder::cosineSimilarity(
    const std::vector<float>& a,
    const std::vector<float>& b) noexcept
{
    if (a.empty() || a.size() != b.size())
        return 0.0F;
    float dot = 0.0F;
    float na = 0.0F;
    float nb = 0.0F;
    for (size_t i = 0; i < a.size(); ++i)
    {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    const float denom = std::sqrt(na * nb);
    return denom > 1e-6F ? std::clamp(dot / denom, -1.0F, 1.0F) : 0.0F;
}

bool ReidEmbedder::ensureInitialized() noexcept
{
#ifdef NX_HAS_EMBEDDED_OSNET
    if (m_initAttempted)
        return m_ready;
    m_initAttempted = true;

    try
    {
        m_model = tflite::FlatBufferModel::BuildFromBuffer(
            reinterpret_cast<const char*>(kOsnetModelData),
            kOsnetModelSize);
        if (!m_model)
            return false;

        tflite::ops::builtin::BuiltinOpResolver resolver;
        tflite::InterpreterBuilder builder(*m_model, resolver);
        if (builder(&m_interpreter) != kTfLiteOk || !m_interpreter)
            return false;

        // Keep CPU thread usage light so Re-ID never starves detector preprocessing.
        m_interpreter->SetNumThreads(2);
        if (m_interpreter->AllocateTensors() != kTfLiteOk)
            return false;

        const TfLiteTensor* input = m_interpreter->input_tensor(0);
        const TfLiteTensor* output = m_interpreter->output_tensor(0);
        if (!input || !output || !input->dims || input->dims->size != 4)
            return false;

        // Support both NHWC ([1, H, W, 3]) and NCHW ([1, 3, H, W]).
        if (input->dims->data[1] == 3 && input->dims->data[3] > 3)
        {
            m_inputIsNchw = true;
            m_inputChannels = input->dims->data[1];
            m_inputH = input->dims->data[2];
            m_inputW = input->dims->data[3];
        }
        else
        {
            m_inputIsNchw = false;
            m_inputH = input->dims->data[1];
            m_inputW = input->dims->data[2];
            m_inputChannels = input->dims->data[3];
        }
        if (m_inputW <= 0 || m_inputH <= 0 || m_inputChannels != 3)
            return false;

        m_inputType = static_cast<int>(input->type);
        m_outputType = static_cast<int>(output->type);
        m_ready = true;
    }
    catch (...)
    {
        m_ready = false;
    }
    return m_ready;
#else
    return false;
#endif
}

bool ReidEmbedder::extractEmbedding(
    const Frame& frame,
    const Rect& normalizedBox,
    std::vector<float>& outEmbedding) noexcept
{
    outEmbedding.clear();
#ifdef NX_HAS_EMBEDDED_OSNET
    std::lock_guard<std::mutex> lock(m_mutex);
    if (!ensureInitialized())
        return false;

    if (!frame.yData || !frame.uData || !frame.vData || frame.width < 4 || frame.height < 4)
        return false;

    const float x1 = std::clamp(normalizedBox.min_corner().x(), 0.0F, 1.0F);
    const float y1 = std::clamp(normalizedBox.min_corner().y(), 0.0F, 1.0F);
    const float x2 = std::clamp(normalizedBox.max_corner().x(), x1, 1.0F);
    const float y2 = std::clamp(normalizedBox.max_corner().y(), y1, 1.0F);

    int sx = static_cast<int>(std::floor(x1 * frame.width)) & ~1;
    int sy = static_cast<int>(std::floor(y1 * frame.height)) & ~1;
    int ex = static_cast<int>(std::ceil(x2 * frame.width)) & ~1;
    int ey = static_cast<int>(std::ceil(y2 * frame.height)) & ~1;
    sx = std::clamp(sx, 0, frame.width - 2);
    sy = std::clamp(sy, 0, frame.height - 2);
    ex = std::clamp(ex, sx + 2, frame.width & ~1);
    ey = std::clamp(ey, sy + 2, frame.height & ~1);
    const int cropW = ex - sx;
    const int cropH = ey - sy;
    if (cropW < 4 || cropH < 4)
        return false;

    const uint8_t* srcY = frame.yData + static_cast<size_t>(sy) * frame.yStride + sx;
    const uint8_t* srcU = frame.uData + static_cast<size_t>(sy / 2) * frame.uStride + (sx / 2);
    const uint8_t* srcV = frame.vData + static_cast<size_t>(sy / 2) * frame.vStride + (sx / 2);

    const int dstW = m_inputW;
    const int dstH = m_inputH;
    const int dstChromaW = (dstW + 1) / 2;
    const int dstChromaH = (dstH + 1) / 2;
    m_workY.assign(static_cast<size_t>(dstW) * dstH, 114);
    m_workU.assign(static_cast<size_t>(dstChromaW) * dstChromaH, 128);
    m_workV.assign(static_cast<size_t>(dstChromaW) * dstChromaH, 128);

    // Aspect-preserving letterbox in I420 space so human proportions aren't squashed.
    const float scale = std::min(
        static_cast<float>(dstW) / static_cast<float>(cropW),
        static_cast<float>(dstH) / static_cast<float>(cropH));
    const int scaledW = std::clamp(static_cast<int>(std::lround(cropW * scale)) & ~1, 2, dstW);
    const int scaledH = std::clamp(static_cast<int>(std::lround(cropH * scale)) & ~1, 2, dstH);
    const int padX = ((dstW - scaledW) / 2) & ~1;
    const int padY = ((dstH - scaledH) / 2) & ~1;

    uint8_t* dstY = m_workY.data() + static_cast<size_t>(padY) * dstW + padX;
    uint8_t* dstU = m_workU.data() + static_cast<size_t>(padY / 2) * dstChromaW + (padX / 2);
    uint8_t* dstV = m_workV.data() + static_cast<size_t>(padY / 2) * dstChromaW + (padX / 2);

    if (libyuv::I420Scale(
            srcY, frame.yStride,
            srcU, frame.uStride,
            srcV, frame.vStride,
            cropW, cropH,
            dstY, dstW,
            dstU, dstChromaW,
            dstV, dstChromaW,
            scaledW, scaledH,
            libyuv::kFilterLinear) != 0)
    {
        return false;
    }

    TfLiteTensor* input = m_interpreter->input_tensor(0);
    if (!input)
        return false;

    // Fast path: write RGB24 directly into uint8 NHWC input tensor (skips m_resizedRgb).
    if (input->type == kTfLiteUInt8 && !m_inputIsNchw)
    {
        if (libyuv::I420ToRAW(
                m_workY.data(), dstW,
                m_workU.data(), dstChromaW,
                m_workV.data(), dstChromaW,
                input->data.uint8, dstW * 3,
                dstW, dstH) != 0)
        {
            return false;
        }
    }
    else
    {
        const size_t pixelCount = static_cast<size_t>(dstW) * dstH;
        m_resizedRgb.resize(pixelCount * 3U);
        if (libyuv::I420ToRAW(
                m_workY.data(), dstW,
                m_workU.data(), dstChromaW,
                m_workV.data(), dstChromaW,
                m_resizedRgb.data(), dstW * 3,
                dstW, dstH) != 0)
        {
            return false;
        }

        if (input->type == kTfLiteFloat32)
        {
            // Standard ImageNet normalization used by OSNet (torchreid).
            static constexpr float kMean[3] = {0.485F, 0.456F, 0.406F};
            static constexpr float kStd[3] = {0.229F, 0.224F, 0.225F};
            float* dst = input->data.f;
            if (m_inputIsNchw)
            {
                for (int c = 0; c < 3; ++c)
                {
                    const float mean = kMean[c];
                    const float invStd = 1.0F / kStd[c];
                    for (size_t i = 0; i < pixelCount; ++i)
                        dst[static_cast<size_t>(c) * pixelCount + i] =
                            (static_cast<float>(m_resizedRgb[i * 3U + static_cast<size_t>(c)]) / 255.0F - mean) * invStd;
                }
            }
            else
            {
                for (size_t i = 0; i < pixelCount; ++i)
                {
                    dst[i * 3U + 0U] = (static_cast<float>(m_resizedRgb[i * 3U + 0U]) / 255.0F - kMean[0]) / kStd[0];
                    dst[i * 3U + 1U] = (static_cast<float>(m_resizedRgb[i * 3U + 1U]) / 255.0F - kMean[1]) / kStd[1];
                    dst[i * 3U + 2U] = (static_cast<float>(m_resizedRgb[i * 3U + 2U]) / 255.0F - kMean[2]) / kStd[2];
                }
            }
        }
        else if (input->type == kTfLiteInt8 && !m_inputIsNchw)
        {
            const float scale = input->params.scale > 0.0F ? input->params.scale : (1.0F / 255.0F);
            const int32_t zp = input->params.zero_point;
            for (size_t i = 0; i < pixelCount * 3U; ++i)
            {
                const int q = static_cast<int>(std::lround((static_cast<float>(m_resizedRgb[i]) / 255.0F) / scale)) + zp;
                input->data.int8[i] = static_cast<int8_t>(std::clamp(q, -128, 127));
            }
        }
        else
        {
            return false;
        }
    }

    if (m_interpreter->Invoke() != kTfLiteOk)
        return false;

    const TfLiteTensor* output = m_interpreter->output_tensor(0);
    if (!output || !output->dims)
        return false;

    size_t elemCount = 1;
    for (int i = 0; i < output->dims->size; ++i)
        elemCount *= static_cast<size_t>(std::max(1, output->dims->data[i]));
    if (elemCount == 0 || elemCount > 2048)
        return false;

    outEmbedding.resize(elemCount);
    float normSq = 0.0F;
    if (output->type == kTfLiteFloat32)
    {
        for (size_t i = 0; i < elemCount; ++i)
        {
            outEmbedding[i] = output->data.f[i];
            normSq += outEmbedding[i] * outEmbedding[i];
        }
    }
    else if (output->type == kTfLiteInt8)
    {
        const float scale = output->params.scale;
        const int32_t zp = output->params.zero_point;
        for (size_t i = 0; i < elemCount; ++i)
        {
            const float v = static_cast<float>(static_cast<int>(output->data.int8[i]) - zp) * scale;
            outEmbedding[i] = v;
            normSq += v * v;
        }
    }
    else if (output->type == kTfLiteUInt8)
    {
        const float scale = output->params.scale;
        const int32_t zp = output->params.zero_point;
        for (size_t i = 0; i < elemCount; ++i)
        {
            const float v = static_cast<float>(static_cast<int>(output->data.uint8[i]) - zp) * scale;
            outEmbedding[i] = v;
            normSq += v * v;
        }
    }
    else
    {
        outEmbedding.clear();
        return false;
    }

    const float norm = std::sqrt(normSq);
    if (norm <= 1e-6F)
    {
        outEmbedding.clear();
        return false;
    }
    const float invNorm = 1.0F / norm;
    for (float& v : outEmbedding)
        v *= invNorm;

    return true;
#else
    (void) frame;
    (void) normalizedBox;
    return false;
#endif
}

} // namespace nx::vms_server_plugins::analytics::nx_litert_plugin
