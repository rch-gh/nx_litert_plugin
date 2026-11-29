// Copyright 2019-present Network Optix, Inc. Licensed under MPL 2.0: www.mozilla.org/MPL/2.0/

#pragma once

#include <filesystem>
#include <memory>
#include <string>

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

    std::shared_ptr<const tflite::FlatBufferModel> m_model;
    tflite::Interpreter::TfLiteDelegatePtr m_delegate{nullptr, [](TfLiteDelegate*) {}};
    std::unique_ptr<tflite::Interpreter> m_interpreter;

    std::filesystem::path m_loadedModelPath;
    int m_loadedThreadCount = -1;
    Accelerator m_loadedAccelerator = Accelerator::cpu;
    std::string m_loadedEdgeTpuPerformance;
};

} // namespace nx::vms_server_plugins::analytics::nx_litert_plugin
