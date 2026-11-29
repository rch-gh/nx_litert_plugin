// Copyright 2019-present Network Optix, Inc. Licensed under MPL 2.0: www.mozilla.org/MPL/2.0/

#pragma once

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

private:
    bool needToDetectObjects(
        const sdk::analytics::IUncompressedVideoFrame *nxFrame,
        NormalizedCropRoi* outMotionRoi = nullptr,
        std::vector<uint8_t>* outMotionMask = nullptr,
        bool* outResetMotionHistory = nullptr) const noexcept;

    void pushMetadataPackets(const MetadataPacketList& metadataPackets);
    void updateConfigOnFpsChange(const Frame &frame);
    void processFrame(nx::sdk::Ptr<const nx::sdk::analytics::IUncompressedVideoFrame> nxFrame) noexcept;
    void parseSettings() noexcept;
    RoiLineList parseLinesSettings();
    RoiAreaList parseAreasSettings();

private:
    Engine* const m_engine = nullptr;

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
};

} // namespace nx::vms_server_plugins::analytics::nx_litert_plugin
