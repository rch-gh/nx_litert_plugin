// Copyright 2019-present Network Optix, Inc. Licensed under MPL 2.0: www.mozilla.org/MPL/2.0/

#pragma once

#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "tflite/interpreter.h"
#include "tflite/model.h"

#include <nx/sdk/helpers/log_utils.h>

#include "config.h"

namespace nx::vms_server_plugins::analytics::nx_litert_plugin {

/**
 * Returns true if libedgetpu.so.1 is loadable and at least one USB Coral Edge TPU device is present.
 */
bool isUsbEdgeTpuAvailable() noexcept;

/**
 * Returns comma-separated USB Coral Edge TPU device paths (e.g. "usb:/sys/...") or empty if none.
 */
std::string getUsbEdgeTpuDeviceInfo() noexcept;

/**
 * Shared inference pipeline for a specific (modelPath, accelerator, performance/threads)
 * combination. Maintains a pool of idle interpreters and shares the underlying
 * FlatBufferModel and EdgeTPU delegate across all DeviceAgent instances using it.
 */
class SharedPipeline
{
public:
    class Lease
    {
    public:
        Lease(SharedPipeline* pipeline, std::unique_ptr<tflite::Interpreter> interpreter) noexcept;
        ~Lease();
        Lease(const Lease&) = delete;
        Lease& operator=(const Lease&) = delete;
        Lease(Lease&& other) noexcept;
        Lease& operator=(Lease&& other) noexcept;

        tflite::Interpreter* get() const noexcept { return m_interpreter.get(); }
        tflite::Interpreter* operator->() const noexcept { return m_interpreter.get(); }

    private:
        SharedPipeline* m_pipeline = nullptr;
        std::unique_ptr<tflite::Interpreter> m_interpreter;
    };

    SharedPipeline(
        std::filesystem::path modelPath,
        std::shared_ptr<const tflite::FlatBufferModel> model,
        std::shared_ptr<const void> delegateHolder,
        TfLiteDelegate* delegateRaw,
        int threads);

    Lease checkout();

private:
    friend class Lease;
    void checkin(std::unique_ptr<tflite::Interpreter> interpreter) noexcept;
    std::unique_ptr<tflite::Interpreter> createInterpreter() const;

    std::filesystem::path m_modelPath;
    std::shared_ptr<const tflite::FlatBufferModel> m_model;
    // Declared before m_idleInterpreters so delegate/model outlive all interpreters.
    std::shared_ptr<const void> m_delegateHolder;
    TfLiteDelegate* m_delegateRaw = nullptr;
    int m_threads = 1;
    std::mutex m_mutex;
    std::vector<std::unique_ptr<tflite::Interpreter>> m_idleInterpreters;
};

class Network
{
public:
    Network(
        std::filesystem::path modelDir,
        nx::sdk::LogUtils logUtils,
        const std::shared_ptr<const Config>& config);
    virtual ~Network() = default;

    virtual void setConfig(const std::shared_ptr<const Config>& config);

    virtual std::string modelName() const = 0;
    virtual std::string purpose() const = 0;

protected:
    /**
     * Should be called from derived class constructors because of the usage of virtual methods.
     */
    void init(const std::shared_ptr<const Config>& config);

    virtual std::filesystem::path resolveModelPath() const;
    virtual void onModelLoaded() {}

protected:
    nx::sdk::LogUtils logUtils;
    std::filesystem::path m_modelDir;
    std::shared_ptr<const Config> m_config;

    std::shared_ptr<SharedPipeline> m_pipeline;

    std::filesystem::path m_loadedModelPath;
    int m_loadedThreadCount = -1;
    Accelerator m_loadedAccelerator = Accelerator::cpu;
    std::string m_loadedEdgeTpuPerformance;
};

} // namespace nx::vms_server_plugins::analytics::nx_litert_plugin
