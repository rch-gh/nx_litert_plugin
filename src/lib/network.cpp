// Copyright 2019-present Network Optix, Inc. Licensed under MPL 2.0: www.mozilla.org/MPL/2.0/

#include "network.h"

#include <algorithm>
#include <chrono>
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
#include "nx_litert_plugin_ini.h"

namespace nx::vms_server_plugins::analytics::nx_litert_plugin {

using namespace nx::sdk;

std::string getUsbEdgeTpuDeviceInfo() noexcept
{
#if defined(__linux__)
    static void* handle = dlopen("libedgetpu.so.1", RTLD_LAZY | RTLD_NODELETE);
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

    return info;
#else
    return {};
#endif
}

bool isUsbEdgeTpuAvailable() noexcept
{
    static bool s_detected = false;
    if (s_detected)
        return true;
    if (!getUsbEdgeTpuDeviceInfo().empty())
    {
        s_detected = true;
        return true;
    }
    return false;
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

struct SharedEdgeTpuDelegate
{
    tflite::Interpreter::TfLiteDelegatePtr delegate{nullptr, [](TfLiteDelegate*) {}};
};

std::string canonicalModelKey(const std::filesystem::path& path)
{
    std::error_code ec;
    const std::string key = std::filesystem::weakly_canonical(path, ec).string();
    return key.empty() ? path.string() : key;
}

std::shared_ptr<const tflite::FlatBufferModel> getOrLoadSharedModel(const std::filesystem::path& path)
{
    static std::mutex s_cacheMutex;
    static std::unordered_map<std::string, std::weak_ptr<const tflite::FlatBufferModel>> s_cache;

    const std::string lookupKey = canonicalModelKey(path);

    std::lock_guard<std::mutex> lock(s_cacheMutex);
    if (auto it = s_cache.find(lookupKey); it != s_cache.end())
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

std::shared_ptr<SharedEdgeTpuDelegate> getOrCreateSharedEdgeTpuDelegate(const std::string& perf)
{
    static std::mutex s_delMutex;
    static std::unordered_map<std::string, std::weak_ptr<SharedEdgeTpuDelegate>> s_delCache;

    std::lock_guard<std::mutex> lock(s_delMutex);
    if (auto it = s_delCache.find(perf); it != s_delCache.end())
    {
        if (auto existing = it->second.lock())
            return existing;
    }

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
    {
        // Coral USB Accelerator in bootloader mode (1a6e:089a) re-enumerates to 18d1:9302
        // on first firmware upload; retry once after a short settle delay.
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
        if (isUsbEdgeTpuAvailable())
        {
            edgetpuDelegate.reset(TfLiteExternalDelegateCreate(&options));
        }
    }

    if (!edgetpuDelegate)
        throw ModelLoadingError("Failed to create USB Coral EdgeTPU delegate (libedgetpu.so.1).");

    auto holder = std::make_shared<SharedEdgeTpuDelegate>();
    holder->delegate = std::move(edgetpuDelegate);
    s_delCache[perf] = holder;
    return holder;
}

std::shared_ptr<SharedPipeline> getOrCreateSharedPipeline(
    const std::filesystem::path& modelPath,
    Accelerator accel,
    const std::string& perf,
    int threads)
{
    static std::mutex s_pipeMutex;
    static std::unordered_map<std::string, std::weak_ptr<SharedPipeline>> s_pipeCache;

    const std::string key = (accel == Accelerator::edgetpu)
        ? ("edgetpu|" + canonicalModelKey(modelPath) + "|" + perf)
        : ("cpu|" + canonicalModelKey(modelPath) + "|" + std::to_string(threads));

    std::lock_guard<std::mutex> lock(s_pipeMutex);
    if (auto it = s_pipeCache.find(key); it != s_pipeCache.end())
    {
        if (auto existing = it->second.lock())
            return existing;
    }

    auto model = getOrLoadSharedModel(modelPath);
    if (!model)
        throw ModelLoadingError("Failed to load LiteRT model: " + modelPath.string());

    std::shared_ptr<const void> delegateHolder;
    TfLiteDelegate* delegateRaw = nullptr;
    if (accel == Accelerator::edgetpu)
    {
        auto del = getOrCreateSharedEdgeTpuDelegate(perf);
        delegateRaw = del->delegate.get();
        delegateHolder = std::move(del);
    }

    auto pipeline = std::make_shared<SharedPipeline>(
        modelPath,
        std::move(model),
        std::move(delegateHolder),
        delegateRaw,
        threads);
    // Warm up one interpreter immediately so invalid models/delegates fail fast on config load.
    auto initialLease = pipeline->checkout();
    s_pipeCache[key] = pipeline;
    return pipeline;
}

} // namespace

SharedPipeline::Lease::Lease(
    SharedPipeline* pipeline,
    std::unique_ptr<tflite::Interpreter> interpreter) noexcept
    : m_pipeline(pipeline)
    , m_interpreter(std::move(interpreter))
{
}

SharedPipeline::Lease::~Lease()
{
    if (m_pipeline && m_interpreter)
        m_pipeline->checkin(std::move(m_interpreter));
}

SharedPipeline::Lease::Lease(Lease&& other) noexcept
    : m_pipeline(other.m_pipeline)
    , m_interpreter(std::move(other.m_interpreter))
{
    other.m_pipeline = nullptr;
}

SharedPipeline::Lease& SharedPipeline::Lease::operator=(Lease&& other) noexcept
{
    if (this != &other)
    {
        if (m_pipeline && m_interpreter)
            m_pipeline->checkin(std::move(m_interpreter));
        m_pipeline = other.m_pipeline;
        m_interpreter = std::move(other.m_interpreter);
        other.m_pipeline = nullptr;
    }
    return *this;
}

SharedPipeline::SharedPipeline(
    std::filesystem::path modelPath,
    std::shared_ptr<const tflite::FlatBufferModel> model,
    std::shared_ptr<const void> delegateHolder,
    TfLiteDelegate* delegateRaw,
    int threads)
    : m_modelPath(std::move(modelPath))
    , m_model(std::move(model))
    , m_delegateHolder(std::move(delegateHolder))
    , m_delegateRaw(delegateRaw)
    , m_threads(threads)
{
}

std::unique_ptr<tflite::Interpreter> SharedPipeline::createInterpreter() const
{
    std::unique_ptr<tflite::Interpreter> interp;
    tflite::ops::builtin::BuiltinOpResolver resolver;
    tflite::InterpreterBuilder builder(*m_model, resolver);
    if (builder(&interp) != kTfLiteOk || !interp)
        throw ModelLoadingError("Failed to build LiteRT interpreter for: " + m_modelPath.string());

    interp->SetNumThreads(m_threads);

    if (m_delegateRaw)
    {
        if (interp->ModifyGraphWithDelegate(m_delegateRaw) != kTfLiteOk)
            throw ModelLoadingError("Failed to apply USB Coral EdgeTPU delegate to model.");
    }

    if (interp->AllocateTensors() != kTfLiteOk)
        throw ModelLoadingError("Failed to allocate LiteRT tensors for: " + m_modelPath.string());

    return interp;
}

SharedPipeline::Lease SharedPipeline::checkout()
{
    std::unique_ptr<tflite::Interpreter> interp;
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        if (!m_idleInterpreters.empty())
        {
            interp = std::move(m_idleInterpreters.back());
            m_idleInterpreters.pop_back();
        }
    }
    if (!interp)
        interp = createInterpreter();
    return Lease(this, std::move(interp));
}

void SharedPipeline::checkin(std::unique_ptr<tflite::Interpreter> interpreter) noexcept
{
    if (!interpreter)
        return;
    std::lock_guard<std::mutex> lock(m_mutex);
    m_idleInterpreters.push_back(std::move(interpreter));
}

void Network::setConfig(const std::shared_ptr<const Config>& config)
{
    m_config = config;

    if (!m_config || m_config->modelType == ModelType::none)
    {
        m_pipeline.reset();
        m_loadedModelPath.clear();
        return;
    }

    const std::filesystem::path modelPath = resolveModelPath();
    const int threads = (m_config && m_config->threadCount > 0)
        ? m_config->threadCount
        : std::max(1, (int) std::thread::hardware_concurrency());
    const Accelerator accel = m_config ? m_config->accelerator : Config::Default::kAccelerator;
    const std::string perf = (m_config && !m_config->edgetpuPerformance.empty())
        ? m_config->edgetpuPerformance
        : std::string(Config::Default::kEdgeTpuPerformance);

    if (m_pipeline &&
        modelPath == m_loadedModelPath &&
        threads == m_loadedThreadCount &&
        accel == m_loadedAccelerator &&
        (accel != Accelerator::edgetpu || perf == m_loadedEdgeTpuPerformance))
    {
        return;
    }

    m_pipeline.reset();
    m_loadedModelPath.clear();

    NX_OUTPUT << "Loading " << purpose() << " LiteRT pipeline from: " << modelPath.string();

    m_pipeline = getOrCreateSharedPipeline(modelPath, accel, perf, threads);
    if (accel == Accelerator::edgetpu)
        NX_OUTPUT << "    Using shared USB Coral EdgeTPU pipeline (performance=" << perf << ").";
    else
        NX_OUTPUT << "    Using shared LiteRT CPU pipeline (XNNPACK/RUY, threads=" << threads << ").";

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
