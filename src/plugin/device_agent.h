// Copyright 2019-present Network Optix, Inc. Licensed under MPL 2.0: www.mozilla.org/MPL/2.0/

#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#define NX_PRINT_PREFIX (this->logUtils.printPrefix)
#include <nx/kit/debug.h>
#include <nx/kit/utils.h>
#include <nx/sdk/analytics/i_metadata_packet.h>
#include <nx/sdk/analytics/i_motion_metadata_packet.h>
#include <nx/sdk/analytics/helpers/consuming_device_agent.h>
#include <nx/sdk/analytics/helpers/event_metadata.h>
#include <nx/sdk/analytics/helpers/event_metadata_packet.h>
#include <nx/sdk/analytics/helpers/object_track_best_shot_packet.h>
#include <nx/sdk/analytics/helpers/object_metadata.h>
#include <nx/sdk/analytics/helpers/object_metadata_packet.h>
#include <nx/sdk/helpers/media_stream_statistics.h>

#include "engine.h"
#include "lib/config.h"
#include "lib/object_detection_processor.h"
#include "lib/nx_litert_plugin_ini.h"
#include "lib/utils.h"

namespace nx::vms_server_plugins::analytics::nx_litert_plugin {
    
using MetadataPacketList = std::vector<nx::sdk::Ptr<nx::sdk::analytics::IMetadataPacket>>;

class DeviceAgent: public nx::sdk::analytics::ConsumingDeviceAgent
{
public:
    struct TrackColorAssigner
    {
        struct UuidHash
        {
            size_t operator()(const nx::sdk::Uuid& id) const noexcept
            {
                size_t h = 0;
                for (uint8_t b : id)
                    h = (h * 1315423911ULL) ^ b;
                return h;
            }
        };

        struct TrackVisualInfo
        {
            uint64_t id = 0;
            std::string idStr;
            std::string color = "Green";
            std::string colorName = "Green";
            std::string objectTypeId;
            Rect lastBox = {{0.0F, 0.0F}, {0.0F, 0.0F}};
            uint8_t domR = 0;
            uint8_t domG = 0;
            uint8_t domB = 0;
            uint8_t reportedR = 0;
            uint8_t reportedG = 0;
            uint8_t reportedB = 0;
            int colorSamples = 0;
            bool hasDomColor = false;
            int confidencePct = -1;
            std::string confidenceStr;
        };

        struct RetiredTrackEntry
        {
            uint64_t id = 0;
            int64_t retiredAtUs = 0;
            std::string objectTypeId;
            Rect lastBox = {{0.0F, 0.0F}, {0.0F, 0.0F}};
            uint8_t domR = 0;
            uint8_t domG = 0;
            uint8_t domB = 0;
            bool hasDomColor = false;
        };

        std::unordered_map<nx::sdk::Uuid, TrackVisualInfo, UuidHash> infoByTrack;
        std::deque<nx::sdk::Uuid> trackOrder;
        std::unordered_map<std::string, size_t> nextIndexByType;
        std::unordered_map<std::string, std::unordered_set<uint64_t>> activeIdsByType;
        std::deque<RetiredTrackEntry> retiredIds;

        void reset() noexcept
        {
            infoByTrack.clear();
            trackOrder.clear();
            nextIndexByType.clear();
            activeIdsByType.clear();
            retiredIds.clear();
        }

        void releaseExpiredRetired(int64_t nowUs) noexcept
        {
            constexpr int64_t kSpatialReacquireWindowUs = 30000000LL; // 30 s
            while (!retiredIds.empty() && (nowUs - retiredIds.front().retiredAtUs) >= kSpatialReacquireWindowUs)
            {
                retiredIds.pop_front();
            }
        }

        template <typename IsActivePred>
        void pruneInactive(int64_t nowUs, IsActivePred&& isActive) noexcept
        {
            releaseExpiredRetired(nowUs);
            for (auto it = trackOrder.begin(); it != trackOrder.end(); )
            {
                if (!isActive(*it))
                {
                    if (const auto infoIt = infoByTrack.find(*it); infoIt != infoByTrack.end())
                    {
                        if (infoIt->second.id > 0)
                        {
                            activeIdsByType[infoIt->second.objectTypeId].erase(infoIt->second.id);
                            retiredIds.push_back(RetiredTrackEntry{
                                infoIt->second.id,
                                nowUs,
                                infoIt->second.objectTypeId,
                                infoIt->second.lastBox,
                                infoIt->second.domR,
                                infoIt->second.domG,
                                infoIt->second.domB,
                                infoIt->second.hasDomColor,
                            });
                        }
                        infoByTrack.erase(infoIt);
                    }
                    it = trackOrder.erase(it);
                }
                else
                {
                    ++it;
                }
            }
        }

        TrackVisualInfo infoFor(const Detection& detection, int64_t nowUs) noexcept;
    };

    DeviceAgent(Engine* engine, const nx::sdk::IDeviceInfo* deviceInfo) noexcept;
    virtual ~DeviceAgent() noexcept override;

    virtual void finalize() override;

protected:
    virtual std::string manifestString() const noexcept override;
    virtual nx::sdk::Result<const nx::sdk::ISettingsResponse*> settingsReceived() override;
    virtual void doPushDataPacket(
        nx::sdk::Result<void>* outResult,
        nx::sdk::analytics::IDataPacket* dataPacket) override;
    virtual bool pushUncompressedVideoFrame(
        nx::sdk::Ptr<const nx::sdk::analytics::IUncompressedVideoFrame> videoFrame) noexcept override;
    virtual void doSetNeededMetadataTypes(
        nx::sdk::Result<void>* outValue,
        const nx::sdk::analytics::IMetadataTypes* neededMetadataTypes) override;
    virtual void doGetSettingsOnActiveSettingChange(
        nx::sdk::Result<const nx::sdk::IActiveSettingChangedResponse*>* outResult,
        const nx::sdk::IActiveSettingChangedAction* activeSettingChangedAction) override;

private:
    enum class SkipReason
    {
        none,
        fpsCap,
        backoff,
        noLumaMotion,
        identicalMask,
    };

    struct TelemetryStats
    {
        int64_t framesOffered = 0;
        int64_t framesReceived = 0;
        int64_t framesPreprocessed = 0;
        int64_t inferencesRun = 0;
        int64_t inferredFull = 0;
        int64_t inferredCropped = 0;
        int64_t framesPostprocessed = 0;
        int64_t totalPreprocessUs = 0;
        int64_t maxPreprocessUs = 0;
        int64_t totalInferenceUs = 0;
        int64_t maxInferenceUs = 0;
        int64_t totalPostprocessUs = 0;
        int64_t maxPostprocessUs = 0;
        int64_t totalLagUs = 0;
        int64_t maxLagUs = 0;
        size_t lastQueueDepth = 0;
        int64_t skippedIdleCopy = 0;
        int64_t droppedQueueStale = 0;
        int64_t skippedFpsCap = 0;
        int64_t skippedBackoff = 0;
        int64_t skippedNoLumaMotion = 0;
        int64_t skippedIdenticalMask = 0;
        int64_t skippedBackpressure = 0;
        int64_t droppedNvrOrphans = 0;
        std::chrono::steady_clock::time_point lastReportTime{};

        void reset(std::chrono::steady_clock::time_point now = {}) noexcept
        {
            framesOffered = 0;
            framesReceived = 0;
            framesPreprocessed = 0;
            inferencesRun = 0;
            inferredFull = 0;
            inferredCropped = 0;
            framesPostprocessed = 0;
            totalPreprocessUs = 0;
            maxPreprocessUs = 0;
            totalInferenceUs = 0;
            maxInferenceUs = 0;
            totalPostprocessUs = 0;
            maxPostprocessUs = 0;
            totalLagUs = 0;
            maxLagUs = 0;
            lastQueueDepth = 0;
            skippedIdleCopy = 0;
            droppedQueueStale = 0;
            skippedFpsCap = 0;
            skippedBackoff = 0;
            skippedNoLumaMotion = 0;
            skippedIdenticalMask = 0;
            skippedBackpressure = 0;
            droppedNvrOrphans = 0;
            lastReportTime = now;
        }
    };

    static constexpr int kLumaGridW = 64;
    static constexpr int kLumaGridH = 36;
    using LumaGrid = std::array<uint8_t, kLumaGridW * kLumaGridH>;

    bool needToDetectObjects(
        int64_t frameTimestampUs,
        const Frame& frame,
        const LumaGrid* precomputedLuma = nullptr,
        std::vector<uint8_t>* outMotionMask = nullptr,
        std::optional<NormalizedCropRoi>* outMotionBounds = nullptr,
        bool* outResetMotionHistory = nullptr,
        SkipReason* outSkipReason = nullptr) noexcept;

    float computeLumaMotion(
        const Frame& frame,
        const std::optional<NormalizedCropRoi>& roiFilter,
        const std::vector<NormalizedCropRoi>& ignoreBoxes,
        const LumaGrid* precomputedLuma = nullptr,
        std::vector<uint8_t>* outMask = nullptr,
        std::optional<NormalizedCropRoi>* outBounds = nullptr) noexcept;

    void reportTelemetryIfDue() noexcept;
    void reportCriticalError(const std::string& caption, const std::string& description) noexcept;

    void pushMetadataPackets(const MetadataPacketList& metadataPackets);
    void updateConfigOnFpsChange(const Frame &frame);
    void parseSettings() noexcept;
    RoiLineList parseLinesSettings();
    RoiAreaList parseAreasSettings();

private:
    struct BufferedYuvFrame
    {
        nx::sdk::Ptr<const sdk::analytics::IUncompressedVideoFrame> nxFrame;
        int width = 0;
        int height = 0;
        int64_t timestampUs = 0;
        int64_t frameIndex = 0;
        bool hasLumaSample = false;
        LumaGrid lumaSample{};
        std::chrono::steady_clock::time_point enqueuedAt{};
    };

    void bufferFrameLocked(
        nx::sdk::Ptr<const sdk::analytics::IUncompressedVideoFrame> nxFrame,
        int64_t frameIndex,
        const LumaGrid* peekedLuma = nullptr) noexcept;
    void processBufferedFrame(BufferedYuvFrame& buffered) noexcept;
    void applyPendingConfig(
        const std::shared_ptr<const Config>& newConfig,
        const std::optional<NormalizedCropRoi>& newRoiBounds,
        uint64_t engineSettingsGen,
        std::string edgeTpuInfo) noexcept;
    void workerLoop() noexcept;
    void stopWorker() noexcept;

    struct NvrMotionGrid
    {
        int64_t timestampUs = 0;
        int64_t endTimestampUs = 0;
        int rows = 0;
        int cols = 0;
        int minCol = 0;
        int maxCol = -1;
        int minRow = 0;
        int maxRow = -1;
        std::vector<uint8_t> bits;

        void computeBounds() noexcept
        {
            minCol = cols;
            maxCol = -1;
            minRow = rows;
            maxRow = -1;
            for (int col = 0; col < cols; ++col)
            {
                for (int row = 0; row < rows; ++row)
                {
                    if (isMotionAt(col, row))
                    {
                        minCol = std::min(minCol, col);
                        maxCol = std::max(maxCol, col);
                        minRow = std::min(minRow, row);
                        maxRow = std::max(maxRow, row);
                    }
                }
            }
        }

        bool isMotionAt(int col, int row) const noexcept
        {
            if (col < 0 || col >= cols || row < 0 || row >= rows || bits.empty())
                return false;
            const int bitIdx = rows * col + row;
            const size_t byteIdx = static_cast<size_t>(bitIdx / 8);
            if (byteIdx >= bits.size())
                return false;
            return (bits[byteIdx] & static_cast<uint8_t>(1u << (bitIdx % 8))) != 0;
        }

        bool overlapsBox(const Rect& box) const noexcept;
    };

    struct PendingDetectionEntry
    {
        struct TrackedItem
        {
            nx::sdk::Uuid trackId;
            Rect boundingBox;
            nx::sdk::Ptr<const nx::sdk::analytics::IObjectMetadata> metadata;
        };
        struct AuxPacket
        {
            nx::sdk::Uuid trackId;
            nx::sdk::Ptr<nx::sdk::analytics::IMetadataPacket> packet;
        };

        struct PendingBestShot
        {
            BestShotPtr bestShot;
            std::string title;
        };

        int64_t timestampUs = 0;
        int64_t durationUs = 0;
        std::vector<TrackedItem> objects;
        std::vector<PendingBestShot> bestShots;
        MetadataPacketList eventPackets;
    };

    void handleNvrMotionPacket(const nx::sdk::analytics::IMotionMetadataPacket* motionPacket) noexcept;
    MetadataPacketList collectConfirmedOutputsLocked(int64_t nowTsUs) noexcept;
    void queueAndFlushOutput(PendingDetectionEntry entry, int64_t nowTsUs) noexcept;

    Engine* const m_engine = nullptr;
    std::mutex m_processingMutex;
    std::mutex m_queueMutex;
    std::mutex m_motionOutputMutex;
    std::condition_variable m_queueCv;
    std::deque<NvrMotionGrid> m_nvrMotionHistory;
    std::deque<PendingDetectionEntry> m_pendingOutputs;
    std::unordered_map<nx::sdk::Uuid, int64_t, TrackColorAssigner::UuidHash> m_confirmedNvrTracks;
    int64_t m_nvrDroppedOrphans = 0;
    bool m_stopWorker = false;
    bool m_hasPendingConfig = false;
    std::shared_ptr<const Config> m_pendingConfig;
    std::optional<NormalizedCropRoi> m_pendingRoiBounds;
    uint64_t m_pendingEngineSettingsGen = 0;
    std::string m_pendingEdgeTpuDeviceInfo;

    std::unique_ptr<ObjectDetectionProcessor> m_objectDetectionProcessor;
    std::unique_ptr<nx::sdk::MediaStreamStatistics> m_mediaStreamStatistics =
        std::make_unique<nx::sdk::MediaStreamStatistics>();
    std::shared_ptr<const Config> m_config;
    std::atomic<bool> m_terminated{false};
    std::atomic<bool> m_activeForProcessing{false};
    std::atomic<bool> m_hasActiveTracks{false};
    std::atomic<bool> m_backoffActive{false};
    std::atomic<bool> m_motionIdle{false};
    std::atomic<float> m_minMotionPctAtomic{0.5F};
    std::atomic<float> m_maxMotionPctAtomic{80.0F};
    std::atomic<int64_t> m_nextInferenceTsAtomic{0};
    int64_t m_lastEnqueuedTimestampUs = 0;
    std::atomic<int> m_activeModelType{-1};
    std::atomic<bool> m_activeIsEdgeTpu{false};
    int64_t m_frameIndex = -1;
    std::atomic<bool> m_terminatedPrevious{false};
    std::atomic<bool> m_loggedFirstFrame{false};
    std::atomic<bool> m_loggedFirstActiveFrame{false};
    int64_t m_newestFrameTimestampUs = 0;
    int64_t m_nextEnqueueFrameIndex = 0;
    std::deque<BufferedYuvFrame> m_frameBuffer;
    std::vector<NormalizedCropRoi> m_stationaryBoxes;
    float m_fps = 30.0F;
    int m_detectionFrequencyFps = 5;
    int64_t m_nextInferenceTimestampUs = 0;
    int64_t m_lastInferenceTimestampUs = 0;
    int m_emptyDetectionStreak = 0;
    std::vector<uint8_t> m_currentMotionMask;
    std::vector<uint8_t> m_previousMotionMask;
    int64_t m_previousMotionMaskTsUs = 0;
    LumaGrid m_prevLumaSample{};
    LumaGrid m_curLumaSample{};
    LumaGrid m_peekPrevLumaSample{};
    std::array<uint8_t, (kLumaGridW * kLumaGridH + 7) / 8> m_peekSuppressedMask{};
    bool m_suppressedMaskDirty = true;
    size_t m_lastSuppressedStationaryCount = 0;
    bool m_hasPeekLumaSample = false;
    int m_peekLumaFrameW = 0;
    int m_peekLumaFrameH = 0;
    std::array<float, kLumaGridW * kLumaGridH> m_cellNoiseEma{};
    bool m_wasMotionIdle = false;
    bool m_hasPrevLumaSample = false;
    int m_prevLumaFrameW = 0;
    int m_prevLumaFrameH = 0;
    std::optional<NormalizedCropRoi> m_configuredRoiBounds;
    std::optional<int64_t> m_lastFrameTimestampUs;
    int64_t m_fpsChangeTimestampUs = 0;
    uint64_t m_cameraPhaseHash = 0;
    uint64_t m_engineSettingsGeneration = 0;
    std::string m_edgeTpuDeviceInfo;
    int64_t m_queueFramesOffered = 0;
    int64_t m_queueSkippedIdleCopy = 0;
    int64_t m_queueDroppedStale = 0;
    TelemetryStats m_telemetry;
    TrackColorAssigner m_trackColorAssigner;
    std::thread m_workerThread;
};

} // namespace nx::vms_server_plugins::analytics::nx_litert_plugin
