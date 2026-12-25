// Copyright 2019-present Network Optix, Inc. Licensed under MPL 2.0: www.mozilla.org/MPL/2.0/

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

#include "frame.h"
#include "geometry.h"
#include "tflite/interpreter.h"
#include "tflite/model.h"

namespace nx::vms_server_plugins::analytics::nx_litert_plugin {

/**
 * Optional CPU-only LiteRT person Re-ID embedder (OSNet-x0.25) backed by
 * model weights embedded directly into the plugin binary when present at build time.
 * Gracefully reports isAvailable() == false when built without embedded weights.
 */
class ReidEmbedder
{
public:
    ReidEmbedder() noexcept;
    ~ReidEmbedder() noexcept;

    ReidEmbedder(const ReidEmbedder&) = delete;
    ReidEmbedder& operator=(const ReidEmbedder&) = delete;

    static bool isAvailable() noexcept;
    static ReidEmbedder& sharedInstance() noexcept;

    /**
     * Extracts an L2-normalized embedding vector for a normalized [0..1] crop in `frame`.
     * Returns false if unavailable, invalid crop, or inference fails.
     */
    bool extractEmbedding(
        const Frame& frame,
        const Rect& normalizedBox,
        std::vector<float>& outEmbedding) noexcept;

    static float cosineSimilarity(
        const std::vector<float>& a,
        const std::vector<float>& b) noexcept;

private:
    bool ensureInitialized() noexcept;

    bool m_initAttempted = false;
    bool m_ready = false;
    int m_inputW = 0;
    int m_inputH = 0;
    int m_inputChannels = 3;
    bool m_inputIsNchw = false;
    int m_inputType = 0;
    int m_outputType = 0;
    std::mutex m_mutex;
    std::unique_ptr<tflite::FlatBufferModel> m_model;
    std::unique_ptr<tflite::Interpreter> m_interpreter;
    std::vector<uint8_t> m_workY;
    std::vector<uint8_t> m_workU;
    std::vector<uint8_t> m_workV;
    std::vector<uint8_t> m_resizedRgb;
};

} // namespace nx::vms_server_plugins::analytics::nx_litert_plugin
