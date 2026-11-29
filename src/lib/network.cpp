// Copyright 2019-present Network Optix, Inc. Licensed under MPL 2.0: www.mozilla.org/MPL/2.0/

#include "network.h"

#include <algorithm>
#include <mutex>
#include <thread>
#include <unordered_map>

#if defined(__linux__)
    #include <dlfcn.h>
#endif

#include "tflite/delegates/external/external_delegate.h"
#include "tflite/kernels/register.h"

#define NX_PRINT_PREFIX (this->logUtils.printPrefix)
#include <nx/kit/debug.h>
#include <nx/sdk/helpers/log_utils.h>

#include "exceptions.h"

namespace nx::vms_server_plugins::analytics::nx_litert_plugin {

using namespace nx::sdk;

std::string getUsbEdgeTpuDeviceInfo() noexcept
{
#if defined(__linux__)
    void* handle = dlopen("libedgetpu.so.1", RTLD_LAZY);
    if (!handle)
        return {};

    // Standard libedgetpu C API: edgetpu_list_devices / edgetpu_free_devices.
    // enum edgetpu_device_type { EDGETPU_APEX_PCI = 0, EDGETPU_APEX_USB = 1 };
    struct EdgeTpuDevice
    {
        int type;
        const char* path;
    };
    using ListDevicesFn = EdgeTpuDevice* (*)(size_t* num_devices);
    using FreeDevicesFn = void (*)(EdgeTpuDevice* dev);

    auto listDevices = reinterpret_cast<ListDevicesFn>(dlsym(handle, "edgetpu_list_devices"));
    auto freeDevices = reinterpret_cast<FreeDevicesFn>(dlsym(handle, "edgetpu_free_devices"));

    std::string info;
    if (listDevices && freeDevices)
    {
        size_t numDevices = 0;
        EdgeTpuDevice* devices = listDevices(&numDevices);
        if (devices)
        {
            for (size_t i = 0; i < numDevices; ++i)
            {
                if (devices[i].type == 1) // EDGETPU_APEX_USB
                {
                    if (!info.empty())
                        info += ", ";
                    info += "usb:";
                    info += (devices[i].path && devices[i].path[0] != '\0')
                        ? devices[i].path
                        : "detected";
                }
            }
            freeDevices(devices);
        }
    }

    dlclose(handle);
    return info;
#else
    return {};
#endif
}

bool isUsbEdgeTpuAvailable() noexcept
{
    return !getUsbEdgeTpuDeviceInfo().empty();
}

Network::Network(
    std::filesystem::path modelDir,
    LogUtils logUtils,
    const std::shared_ptr<const Config>& /*config*/)
    :
    logUtils(std::move(logUtils)),
    m_modelDir(std::move(modelDir))
{
}

void Network::init(const std::shared_ptr<const Config>& config)
{
    setConfig(config);
}

namespace {

std::shared_ptr<const tflite::FlatBufferModel> getOrLoadSharedModel(const std::filesystem::path& path)
{
    static std::mutex s_cacheMutex;
    static std::unordered_map<std::string, std::weak_ptr<const tflite::FlatBufferModel>> s_cache;

    std::error_code ec;
    const std::string key = std::filesystem::weakly_canonical(path, ec).string();
    const std::string lookupKey = key.empty() ? path.string() : key;

    std::lock_guard<std::mutex> lock(s_cacheMutex);
    auto it = s_cache.find(lookupKey);
    if (it != s_cache.end())
    {
        if (auto existing = it->second.lock())
            return existing;
    }

    auto loaded = std::shared_ptr<const tflite::FlatBufferModel>(
        tflite::FlatBufferModel::BuildFromFile(path.string().c_str()).release());
    if (!loaded)
        return nullptr;

    s_cache[lookupKey] = loaded;
    return loaded;
}

} // namespace

void Network::setConfig(const std::shared_ptr<const Config>& config)
{
    m_config = config;

    const std::filesystem::path modelPath = resolveModelPath();
    const int threads = (m_config && m_config->threadCount > 0)
        ? m_config->threadCount
        : std::max(1, (int) std::thread::hardware_concurrency());
    const Accelerator accel = m_config ? m_config->accelerator : Config::Default::kAccelerator;
    const std::string perf = (m_config && !m_config->edgetpuPerformance.empty())
        ? m_config->edgetpuPerformance
        : std::string(Config::Default::kEdgeTpuPerformance);

    if (m_interpreter &&
        modelPath == m_loadedModelPath &&
        threads == m_loadedThreadCount &&
        accel == m_loadedAccelerator &&
        (accel != Accelerator::edgetpu || perf == m_loadedEdgeTpuPerformance))
    {
        return;
    }

    m_interpreter.reset();
    m_delegate.reset();
    m_model.reset();
    m_loadedModelPath.clear();

    NX_OUTPUT << "Loading " << purpose() << " LiteRT model from: " << modelPath.string();

    m_model = getOrLoadSharedModel(modelPath);
    if (!m_model)
        throw ModelLoadingError("Failed to load LiteRT model: " + modelPath.string());

    tflite::ops::builtin::BuiltinOpResolver resolver;
    tflite::InterpreterBuilder builder(*m_model, resolver);
    if (builder(&m_interpreter) != kTfLiteOk || !m_interpreter)
        throw ModelLoadingError("Failed to build LiteRT interpreter for: " + modelPath.string());

    m_interpreter->SetNumThreads(threads);

    if (accel == Accelerator::edgetpu)
    {
        if (!isUsbEdgeTpuAvailable())
            throw ModelLoadingError("USB Coral EdgeTPU is not available.");

        TfLiteExternalDelegateOptions options =
            TfLiteExternalDelegateOptionsDefault("libedgetpu.so.1");
        options.insert(&options, "device", "usb");
        options.insert(&options, "performance", perf.c_str());

        tflite::Interpreter::TfLiteDelegatePtr edgetpuDelegate(
            TfLiteExternalDelegateCreate(&options),
            [](TfLiteDelegate* delegate) { TfLiteExternalDelegateDelete(delegate); });

        if (!edgetpuDelegate)
            throw ModelLoadingError("Failed to create USB Coral EdgeTPU delegate (libedgetpu.so.1).");

        if (m_interpreter->ModifyGraphWithDelegate(edgetpuDelegate.get()) != kTfLiteOk)
            throw ModelLoadingError("Failed to apply USB Coral EdgeTPU delegate to model.");

        m_delegate = std::move(edgetpuDelegate);
        NX_OUTPUT << "    Using USB Coral EdgeTPU delegate (performance=" << perf << ").";
    }
    else
    {
        NX_OUTPUT << "    Using LiteRT CPU (built-in XNNPACK/RUY) with " << threads << " thread(s).";
    }

    if (m_interpreter->AllocateTensors() != kTfLiteOk)
        throw ModelLoadingError("Failed to allocate LiteRT tensors for: " + modelPath.string());

    m_loadedModelPath = modelPath;
    m_loadedThreadCount = threads;
    m_loadedAccelerator = accel;
    m_loadedEdgeTpuPerformance = perf;

    onModelLoaded();
}

std::filesystem::path Network::resolveModelPath() const
{
    return m_modelDir / (modelName() + ".tflite");
}

} // namespace nx::vms_server_plugins::analytics::nx_litert_plugin
