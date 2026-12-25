// Copyright 2019-present Network Optix, Inc. Licensed under MPL 2.0: www.mozilla.org/MPL/2.0/

#pragma once

#include <atomic>
#include <filesystem>
#include <mutex>
#include <string>

#include <nx/kit/json.h>
#include <nx/sdk/analytics/helpers/engine.h>
#include <nx/sdk/analytics/helpers/integration.h>
#include <nx/sdk/analytics/i_device_agent.h>
#include <nx/sdk/i_device_info.h>
#include <nx/sdk/analytics/i_uncompressed_video_frame.h>
#include <nx/sdk/uuid.h>

namespace nx::vms_server_plugins::analytics::nx_litert_plugin {

class Engine: public nx::sdk::analytics::Engine
{
public:
    Engine(nx::sdk::analytics::Integration* integration) noexcept;
    virtual ~Engine() noexcept override;

    std::filesystem::path pluginHomeDir() const noexcept { return m_pluginHomeDir; }
    nx::kit::Json deviceAgentSettingsModelJson(bool showEdgeTpuPerformance) const noexcept;
    std::string deviceAgentSettingsModelString(bool showEdgeTpuPerformance) const noexcept;
    bool isGlobalProcessingEnabled() const noexcept
    {
        return m_globalEnabled.load(std::memory_order_relaxed);
    }
    bool isDiagnosticEventsEnabled() const noexcept
    {
        return m_diagnosticEventsEnabled.load(std::memory_order_relaxed);
    }
    int threadCount() const noexcept
    {
        return m_threadCount.load(std::memory_order_relaxed);
    }
    int telemetryIntervalSec() const noexcept
    {
        return m_telemetryIntervalSec.load(std::memory_order_relaxed);
    }
    std::string edgetpuPerformance() const
    {
        std::lock_guard<std::mutex> lock(m_settingsMutex);
        return m_edgetpuPerformance;
    }
    uint64_t settingsGeneration() const noexcept
    {
        return m_settingsGeneration.load(std::memory_order_relaxed);
    }

protected:
    virtual std::string manifestString() const noexcept override;
    virtual nx::sdk::Result<const nx::sdk::ISettingsResponse*> settingsReceived() override;
    virtual void doObtainDeviceAgent(
        nx::sdk::Result<nx::sdk::analytics::IDeviceAgent*>* outResult,
        const nx::sdk::IDeviceInfo* deviceInfo) override;

private:
    void obtainPluginHomeDir() noexcept;

private:
    std::filesystem::path m_pluginHomeDir; /**< Can be empty. */
    nx::sdk::analytics::Integration* const m_integration;
    std::atomic<bool> m_globalEnabled{true};
    std::atomic<bool> m_diagnosticEventsEnabled{true};
    std::atomic<int> m_threadCount{0};
    std::atomic<int> m_telemetryIntervalSec{60};
    mutable std::mutex m_settingsMutex;
    std::string m_edgetpuPerformance{"Max"};
    std::atomic<uint64_t> m_settingsGeneration{0};
};

} // namespace nx::vms_server_plugins::analytics::nx_litert_plugin
