// Copyright 2019-present Network Optix, Inc. Licensed under MPL 2.0: www.mozilla.org/MPL/2.0/

#pragma once

#include <chrono>
#include <mutex>
#include <string>
#include <vector>

#define NX_PRINT_PREFIX (this->logUtils.printPrefix)
#include <nx/kit/debug.h>
#include <nx/kit/utils.h>
#include <nx/sdk/analytics/i_metadata_packet.h>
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
    DeviceAgent(Engine* engine, const nx::sdk::IDeviceInfo* deviceInfo) noexcept;
    virtual ~DeviceAgent() noexcept override = default;

protected:
    virtual std::string manifestString() const noexcept override;
    virtual nx::sdk::Result<const nx::sdk::ISettingsResponse*> settingsReceived() override;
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
        noMotion,
        identicalMask,
    };

    struct TelemetryStats
    {
        int64_t framesReceived = 0;
        int64_t inferencesRun = 0;
        int64_t totalInferenceUs = 0;
        int64_t maxInferenceUs = 0;
        int64_t skippedFpsCap = 0;
        int64_t skippedBackoff = 0;
        int64_t skippedNoMotion = 0;
        int64_t skippedIdenticalMask = 0;
        int64_t skippedBackpressure = 0;
        std::chrono::steady_clock::time_point lastReportTime{};

        void reset(std::chrono::steady_clock::time_point now = {}) noexcept
        {
            framesReceived = 0;
            inferencesRun = 0;
            totalInferenceUs = 0;
            maxInferenceUs = 0;
            skippedFpsCap = 0;
            skippedBackoff = 0;
            skippedNoMotion = 0;
            skippedIdenticalMask = 0;
            skippedBackpressure = 0;
            lastReportTime = now;
        }
    };

    bool needToDetectObjects(
        const sdk::analytics::IUncompressedVideoFrame *nxFrame,
        NormalizedCropRoi* outMotionRoi = nullptr,
        std::vector<uint8_t>* outMotionMask = nullptr,
        bool* outResetMotionHistory = nullptr,
        SkipReason* outSkipReason = nullptr) const noexcept;

    void reportTelemetryIfDue() noexcept;
    void reportCriticalError(const std::string& caption, const std::string& description) noexcept;

    void pushMetadataPackets(const MetadataPacketList& metadataPackets);
    void updateConfigOnFpsChange(const Frame &frame);
    void processFrame(nx::sdk::Ptr<const nx::sdk::analytics::IUncompressedVideoFrame> nxFrame) noexcept;
    void parseSettings() noexcept;
    RoiLineList parseLinesSettings();
    RoiAreaList parseAreasSettings();

private:
    Engine* const m_engine = nullptr;
    std::mutex m_processingMutex;

    std::unique_ptr<ObjectDetectionProcessor> m_objectDetectionProcessor;
    std::unique_ptr<nx::sdk::MediaStreamStatistics> m_mediaStreamStatistics =
        std::make_unique<nx::sdk::MediaStreamStatistics>();
    std::shared_ptr<const Config> m_config;
    bool m_terminated = false;
    int64_t m_frameIndex = -1;
    bool m_terminatedPrevious = false;
    float m_fps = 30.0F;
    int m_detectionFrequencyFps = 5;
    int64_t m_nextInferenceTimestampUs = 0;
    int m_emptyDetectionStreak = 0;
    std::vector<uint8_t> m_currentMotionMask;
    std::vector<uint8_t> m_previousMotionMask;
    std::optional<NormalizedCropRoi> m_configuredRoiBounds;
    std::optional<int64_t> m_lastFrameTimestampUs;
    int64_t m_fpsChangeTimestampUs = 0;
    uint64_t m_cameraPhaseHash = 0;
    uint64_t m_engineSettingsGeneration = 0;
    std::string m_edgeTpuDeviceInfo;
    TelemetryStats m_telemetry;
};

} // namespace nx::vms_server_plugins::analytics::nx_litert_plugin
