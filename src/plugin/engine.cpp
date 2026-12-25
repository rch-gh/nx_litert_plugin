// Copyright 2019-present Network Optix, Inc. Licensed under MPL 2.0: www.mozilla.org/MPL/2.0/

#include "engine.h"

#include <algorithm>
#include <set>
#include <thread>
#include <vector>

#define NX_PRINT_PREFIX (this->logUtils.printPrefix)
#include <nx/kit/debug.h>
#include <nx/kit/json.h>
#include <nx/sdk/analytics/helpers/engine.h>
#include <nx/sdk/analytics/helpers/integration.h>
#include <nx/sdk/analytics/i_device_agent.h>
#include <nx/sdk/i_device_info.h>
#include <nx/sdk/analytics/i_uncompressed_video_frame.h>
#include <nx/sdk/uuid.h>

#include "device_agent.h"
#include "lib/network.h"
#include "lib/nx_litert_plugin_ini.h"

namespace nx::vms_server_plugins::analytics::nx_litert_plugin {

using namespace nx::sdk;
using namespace nx::sdk::analytics;

Engine::Engine(Integration* integration) noexcept:
    nx::sdk::analytics::Engine(NX_DEBUG_ENABLE_OUTPUT),
    m_integration(integration)
{
    NX_PRINT << "LiteRT Object Detection Engine initialized.";
    obtainPluginHomeDir();
}

Engine::~Engine() noexcept
{
}

void Engine::doObtainDeviceAgent(Result<IDeviceAgent*>* outResult, const IDeviceInfo* deviceInfo)
{
    *outResult = new DeviceAgent(this, deviceInfo);
}

Result<const ISettingsResponse*> Engine::settingsReceived()
{
    const std::string val = settingValue("globalEnabled");
    const bool enabled = val.empty() ? true : toBool(val);
    m_globalEnabled.store(enabled, std::memory_order_relaxed);

    const std::string diagVal = settingValue("diagnosticEventsEnabled");
    const bool diagEnabled = diagVal.empty() ? true : toBool(diagVal);
    m_diagnosticEventsEnabled.store(diagEnabled, std::memory_order_relaxed);

    auto parseIntOrDefault = [](const std::string& s, int fallback) noexcept {
        if (s.empty())
            return fallback;
        try { return std::stoi(s); }
        catch (...) { return fallback; }
    };

    const int threads = std::max(0, parseIntOrDefault(settingValue("threadCount"), 0));
    m_threadCount.store(threads, std::memory_order_relaxed);

    const int telemetrySec = std::clamp(
        parseIntOrDefault(settingValue("telemetryIntervalSec"), Config::Default::kTelemetryIntervalSec),
        0, 86400);
    m_telemetryIntervalSec.store(telemetrySec, std::memory_order_relaxed);

    const std::string perf = settingValue("edgetpuPerformance");
    {
        std::lock_guard<std::mutex> lock(m_settingsMutex);
        m_edgetpuPerformance = perf.empty()
            ? std::string(Config::Default::kEdgeTpuPerformance)
            : perf;
    }

    m_settingsGeneration.fetch_add(1, std::memory_order_relaxed);
    NX_PRINT << "Global settings updated: enabled=" << (enabled ? "true" : "false")
             << ", diagnosticEvents=" << (diagEnabled ? "true" : "false")
             << ", threads=" << threads
             << ", edgetpuPerf=" << edgetpuPerformance()
             << ", telemetrySec=" << telemetrySec;
    return nullptr;
}

void Engine::obtainPluginHomeDir() noexcept
{
    const auto utilityProvider = m_integration->utilityProvider();
    NX_KIT_ASSERT(utilityProvider);

    m_pluginHomeDir = std::filesystem::path(utilityProvider->homeDir());

    if (m_pluginHomeDir.empty())
        NX_PRINT << "Plugin home dir: absent";
    else
        NX_PRINT << "Plugin home dir: " << nx::kit::utils::toString(m_pluginHomeDir.string());
}

nx::kit::Json Engine::deviceAgentSettingsModelJson(bool showEdgeTpuPerformance) const noexcept
{
    constexpr int kSecondsPerDay = 86400;
    const int coreCount = (int) std::thread::hardware_concurrency();
    using nx::kit::Json;
    using D = Config::Default;

    Json linesGroupBox = Json::object {
        { "type", "GroupBox" },
        { "caption", "Lines" },
        { "items", Json::array {
            Json::object {
                { "type", "Repeater" },
                { "count", RoiLine::kMaxCount },
                { "startIndex", 1 },
                { "template", Json::object {
                    { "type", "GroupBox" },
                    { "caption", "Line #" },
                    { "filledCheckItems", Json::array { "line#Polyline" } },
                    { "items", Json::array {
                        Json::object {
                            { "type", "LineFigure" },
                            { "name", "line#Polyline" },
                            { "caption", "Line #" },
                            { "description", "Draw a line or polyline; select crossing direction on the overlay." },
                            { "useLabelField", true },
                            { "useDisplayOnCamera", true },
                            { "minPoints", 2 },
                            { "maxPoints", RoiLine::kMaxPoints },
                            { "allowedDirections", "any" },
                        },
                    } },
                } },
            },
        } },
    };

    using namespace settings::roi_area;
    const Json areaMonitoringRepeater = Json::object {
        { "type", "GroupBox" },
        { "caption", "Areas" },
        { "items", Json::array {
            Json::object {
                { "type", "Repeater" },
                { "count", RoiArea::kMaxCount },
                { "startIndex", 1 },
                { "template", Json::object {
                    { "type", "GroupBox" },
                    { "caption", "Area #" },
                    { "filledCheckItems", Json::array { "area#Polygon" } },
                    { "items", Json::array {
                        Json::object {
                            { "type", "PolygonFigure" },
                            { "name", "area#Polygon" },
                            { "caption", "Area #" },
                            { "useLabelField", true },
                            { "useDisplayOnCamera", true },
                            { "minPoints", 3 },
                            { "maxPoints", RoiArea::kMaxPoints },
                        },
                        Json::object {
                            { "type", "CheckBoxGroup" },
                            { "name", "area#DetectionsEnabled" },
                            { "caption", "Detections" },
                            { "description", "Choose which events you want to capture with the plugin.<br>"
                              "Define event response rules in Event Rules window." },
                            { "defaultValue", Json::array {
                                "EntranceDetectionEnabled",
                                "ExitDetectionEnabled",
                                "AppearanceDetectionEnabled",
                                "DisappearanceDetectionEnabled",
                                "LoiteringDetectionEnabled",
                                "CrossingEnabled",
                            }},
                            { "range", Json::array {
                                "EntranceDetectionEnabled",
                                "ExitDetectionEnabled",
                                "AppearanceDetectionEnabled",
                                "DisappearanceDetectionEnabled",
                                "LoiteringDetectionEnabled",
                                "CrossingEnabled",
                            }},
                            { "itemCaptions", Json::object {
                                { "EntranceDetectionEnabled", "Entrance" },
                                { "ExitDetectionEnabled", "Exit" },
                                { "AppearanceDetectionEnabled", "Appearance" },
                                { "DisappearanceDetectionEnabled", "Disappearance" },
                                { "LoiteringDetectionEnabled", "Loitering" },
                                { "CrossingEnabled", "Crossing" },
                            }},
                        },
                        Json::object {
                            { "type", "SpinBox" },
                            { "name", "area#DetectionSensitivity" },
                            { "caption", "Detection Sensitivity (%)" },
                            { "description", "Sensitivity of object intersection with area." },
                            { "defaultValue", (int) (detection_sensitivity::kDefault * 100) },
                            { "minValue", 1 },
                            { "maxValue", 100 },
                        },
                        Json::object {
                            { "type", "SpinBox" },
                            { "name", "area#LoiteringDetectionDuration" },
                            { "caption", "Loitering Duration (s)" },
                            { "description", "Total time the object was in the area for triggering the event." },
                            { "defaultValue", (int) loitering_detection_duration::kDefault.count() },
                            { "minValue", 1 },
                            { "maxValue", kSecondsPerDay },
                        },
                    } },
                } },
            },
        } },
    };

    const bool edgeTpuAvailable = isUsbEdgeTpuAvailable();
    Json::array acceleratorRange = { "cpu" };
    Json::object acceleratorCaptions = {
        { "cpu", "LiteRT" },
    };
    if (edgeTpuAvailable)
    {
        acceleratorRange.push_back("edgetpu");
        acceleratorCaptions["edgetpu"] = "EdgeTPU";
    }

    struct KnownModelChoice
    {
        const char* id;
        const char* caption;
        ModelType type;
    };
    static constexpr KnownModelChoice kModelChoices[] = {
        { "ssdlite_mobiledet", "SSDLite MobileDet", ModelType::ssdliteMobiledet },
        { "ssd_mobilenet_v2", "SSD MobileNet v2", ModelType::ssdMobilenetV2 },
        { "yolov8", "YOLOv8", ModelType::yolov8 },
        { "yolov9", "YOLOv9", ModelType::yolov9 },
        { "yolo26", "YOLO26", ModelType::yolo26 },
    };

    Json::array modelTypeRange = { "none" };
    Json::object modelTypeCaptions = {
        { "none", "None (Disabled)" },
    };
    for (const auto& choice : kModelChoices)
    {
        const bool hasCpu = findMatchingModelFilename(m_pluginHomeDir, choice.type, Accelerator::cpu).has_value();
        const bool hasTpu = edgeTpuAvailable &&
            findMatchingModelFilename(m_pluginHomeDir, choice.type, Accelerator::edgetpu).has_value();
        if (hasCpu || hasTpu)
        {
            modelTypeRange.push_back(choice.id);
            modelTypeCaptions[choice.id] = choice.caption;
        }
    }

    Json::array modelAndAcceleratorItems = {
        Json::object {
            { "type", "ComboBox" },
            { "name", "modelType" },
            { "caption", "Model Architecture" },
            { "description", "LiteRT (.tflite) object detection model architecture (None disables processing)." },
            { "defaultValue", "none" },
            { "range", modelTypeRange },
            { "itemCaptions", modelTypeCaptions },
        },
        Json::object {
            { "type", "ComboBox" },
            { "name", "accelerator" },
            { "caption", "Engine" },
            { "description", edgeTpuAvailable
                ? "Inference engine: LiteRT (default) or EdgeTPU."
                : "Inference engine: LiteRT (default). No EdgeTPU detected." },
            { "defaultValue", "cpu" },
            { "range", acceleratorRange },
            { "itemCaptions", acceleratorCaptions },
        },
    };

    const auto modelAndAccelerator = Json::object {
        { "type", "GroupBox" },
        { "caption", "Model & Engine" },
        { "items", modelAndAcceleratorItems },
    };

    const auto inferenceRate = Json::object {
        { "type", "GroupBox" },
        { "caption", "Inference Rate" },
        { "items", Json::array {
            Json::object {
                { "type", "ComboBox" },
                { "caption", "FPS Cap Mode" },
                { "description",
                  "Fixed enforces Max Inference FPS as a hard cap. Adaptive dynamically scales "
                  "the rate between 2 fps (stationary/empty) and Max Inference FPS (multiple moving tracks), "
                  "with contention fallback." },
                { "name", "fpsCapMode" },
                { "defaultValue", "adaptive" },
                { "range", Json::array { "fixed", "adaptive" } },
                { "itemCaptions", Json::object {
                    { "fixed", "Fixed Hard Cap" },
                    { "adaptive", "Adaptive" },
                } },
            },
            Json::object {
                { "type", "SpinBox" },
                { "caption", "Max Inference FPS" },
                { "description",
                  "Maximum inference rate per camera (fps). Used as the hard cap in Fixed mode, "
                  "or as the upper ceiling in Adaptive mode." },
                { "name", "detectionFrequencyFps" },
                { "defaultValue", D::kDetectionFrequencyFps },
                { "minValue", 1 },
                { "maxValue", 100 },
            },
        } },
    };

    const auto motionGating = Json::object {
        { "type", "GroupBox" },
        { "caption", "Motion Gating" },
        { "items", Json::array {
            Json::object {
                { "type", "DoubleSpinBox" },
                { "caption", "Min Motion Threshold (%)" },
                { "description",
                  "Minimum percentage of luma motion grid cells required to trigger inference. "
                  "Set to 0 to disable motion gating, or use values like 0.2–0.5% for distant/small objects."},
                { "name", "minMotionPercentage" },
                { "defaultValue", (double) D::kMinMotionPercentage },
                { "minValue", 0.0 },
                { "maxValue", 100.0 },
                { "decimals", 1 },
                { "step", 0.1 },
            },
            Json::object {
                { "type", "DoubleSpinBox" },
                { "caption", "Max Motion Threshold (%)" },
                { "description",
                  "Maximum percentage of luma motion grid cells allowed to trigger inference. "
                  "Helps ignore scene-wide motion such as rain, snow, or lighting shifts."},
                { "name", "maxMotionPercentage" },
                { "defaultValue", (double) D::kMaxMotionPercentage },
                { "minValue", 0.1 },
                { "maxValue", 100.0 },
                { "decimals", 1 },
                { "step", 0.1 },
            },
            Json::object {
                { "type", "CheckBox" },
                { "caption", "Detect Only Inside Configured ROIs" },
                { "description",
                  "When enabled and at least one Line or Area ROI is configured, "
                  "ignore motion outside the configured ROI bounds."},
                { "name", "detectOnlyInRois" },
                { "defaultValue", false },
            },
        } },
    };

    const auto classFilters = Json::object {
        { "type", "GroupBox" },
        { "caption", "Class Toggles & Confidence" },
        { "items", Json::array {
            Json::object {
                { "type", "SpinBox" },
                { "caption", "Default Detection Confidence (%)" },
                { "description",
                  "Fallback confidence threshold used when per-class values are unset."},
                { "name", "minDetectionConfidence" },
                { "defaultValue",
                  (int) round((double) D::kMinDetectionConfidence * 100) },
                { "minValue", 1 },
                { "maxValue", 100 },
            },
            Json::object {
                { "type", "CheckBox" },
                { "caption", "Detect People" },
                { "name", "detectPerson" },
                { "defaultValue", D::kDetectPerson },
            },
            Json::object {
                { "type", "SpinBox" },
                { "caption", "Person Confidence (%)" },
                { "name", "minPersonConfidence" },
                { "defaultValue", (int) round((double) D::kMinDetectionConfidence * 100) },
                { "minValue", 1 },
                { "maxValue", 100 },
            },
            Json::object {
                { "type", "CheckBox" },
                { "caption", "Detect Vehicles" },
                { "name", "detectVehicle" },
                { "defaultValue", D::kDetectVehicle },
            },
            Json::object {
                { "type", "SpinBox" },
                { "caption", "Vehicle Confidence (%)" },
                { "name", "minVehicleConfidence" },
                { "defaultValue", (int) round((double) D::kMinDetectionConfidence * 100) },
                { "minValue", 1 },
                { "maxValue", 100 },
            },
            Json::object {
                { "type", "CheckBox" },
                { "caption", "Detect Animals" },
                { "name", "detectAnimal" },
                { "defaultValue", D::kDetectAnimal },
            },
            Json::object {
                { "type", "SpinBox" },
                { "caption", "Animal Confidence (%)" },
                { "name", "minAnimalConfidence" },
                { "defaultValue", (int) round((double) D::kMinAnimalConfidence * 100) },
                { "minValue", 1 },
                { "maxValue", 100 },
            },
            Json::object {
                { "type", "CheckBox" },
                { "caption", "Detect Objects (Bags, Furniture, Items)" },
                { "name", "detectObject" },
                { "defaultValue", D::kDetectObject },
            },
            Json::object {
                { "type", "SpinBox" },
                { "caption", "Object Confidence (%)" },
                { "name", "minObjectConfidence" },
                { "defaultValue", (int) round((double) D::kMinDetectionConfidence * 100) },
                { "minValue", 1 },
                { "maxValue", 100 },
            },
        } },
    };

    const auto sizeBounds = Json::object {
        { "type", "GroupBox" },
        { "caption", "Object Size Bounds" },
        { "items", Json::array {
            Json::object {
                { "type", "ObjectSizeConstraints" },
                { "name", "objectSizeConstraints" },
                { "caption", "Object Size Constraints" },
                { "description", "Draw minimum and maximum object bounding-box sizes directly on the video frame." },
                { "defaultValue", Json::object {
                    { "minimum", Json::array { D::kMinObjectWidth, D::kMinObjectHeight } },
                    { "maximum", Json::array { D::kMaxObjectWidth, D::kMaxObjectHeight } },
                } },
            },
        } },
    };

    const auto trackLifecycle = Json::object {
        { "type", "GroupBox" },
        { "caption", "Track Lifecycle & Smoothing" },
        { "items", Json::array {
            Json::object {
                { "type", "SpinBox" },
                { "caption", "Track Reset Timeout (s)" },
                { "description",
                  "Tracks are considered different if detections of the same "
                  "object are separated by more than this value." },
                { "name", "minIntervalBetweenTracks" },
                { "defaultValue", (int) D::kMinIntervalBetweenTracks.count() },
                { "minValue", 1 },
                { "maxValue", kSecondsPerDay },
            },
            Json::object {
                { "type", "SpinBox" },
                { "caption", "Box Smoothing (%)" },
                { "description", "Exponential moving average smoothing on tracked bounding boxes (0 disables)." },
                { "name", "boxSmoothingPct" },
                { "defaultValue", (int) round((double) D::kBoxSmoothingFactor * 100) },
                { "minValue", 0 },
                { "maxValue", 90 },
            },
            Json::object {
                { "type", "CheckBox" },
                { "caption", "Include Inline Best-Shot Thumbnails" },
                { "description",
                  "Attach uncompressed PNG crops directly to Best-Shot packets. When disabled, "
                  "Nx VMS extracts thumbnails from the archive stream instead (reduces DB/network load)." },
                { "name", "inlineThumbnails" },
                { "defaultValue", D::kInlineThumbnails },
            },
        } },
    };

    const auto stationaryObjects = Json::object {
        { "type", "GroupBox" },
        { "caption", "Stationary Objects" },
        { "items", Json::array {
            Json::object {
                { "type", "CheckBox" },
                { "caption", "Ignore Stationary Objects" },
                { "description", "Suppress object metadata overlays for objects classified as stationary." },
                { "name", "ignoreStationaryObjects" },
                { "defaultValue", D::kIgnoreStationaryObjects },
            },
            Json::object {
                { "type", "SpinBox" },
                { "caption", "Stationary Duration (s)" },
                { "description", "Seconds an object must remain still before being classified as stationary." },
                { "name", "stationaryDurationSec" },
                { "defaultValue", (int) D::kStationaryDuration.count() },
                { "minValue", 1 },
                { "maxValue", 3600 },
            },
        } },
    };

    const Json settingsModel = Json::object {
        { "type", "Settings" },
        { "items", Json::array {} },
        { "sections", Json::array {
            Json::object {
                { "type", "Section" },
                { "name", "generalSection" },
                { "caption", "General" },
                { "items", Json::array {
                    modelAndAccelerator,
                    inferenceRate,
                } },
            },
            Json::object {
                { "type", "Section" },
                { "name", "detectionSection" },
                { "caption", "Detection & Filters" },
                { "items", Json::array {
                    motionGating,
                    classFilters,
                    sizeBounds,
                } },
            },
            Json::object {
                { "type", "Section" },
                { "name", "trackingSection" },
                { "caption", "Tracking" },
                { "items", Json::array {
                    trackLifecycle,
                    stationaryObjects,
                } },
            },
            Json::object {
                { "type", "Section" },
                { "name", "lineCrossingSection" },
                { "caption", "Line Crossing" },
                { "items", Json::array { linesGroupBox } },
            },
            Json::object {
                { "type", "Section" },
                { "name", "areaMonitoringSection" },
                { "caption", "Area Monitoring" },
                { "items", Json::array { areaMonitoringRepeater } },
            },
        } },
    };
    return settingsModel;
}

std::string Engine::deviceAgentSettingsModelString(bool showEdgeTpuPerformance) const noexcept
{
    return deviceAgentSettingsModelJson(showEdgeTpuPerformance).dump();
}

std::string Engine::manifestString() const noexcept
{
    const nx::kit::Json manifestJson = nx::kit::Json::object {
        { "capabilities", "needUncompressedVideoFrames_yuv420" },
        { "streamTypeFilter", "motion|uncompressedVideo" },
        { "preferredStream", "secondary" },
        { "deviceAgentSettingsModel", deviceAgentSettingsModelJson(/*showEdgeTpuPerformance*/ false) },
    };
    return manifestJson.dump();
}

} // namespace nx::vms_server_plugins::analytics::nx_litert_plugin

namespace {

std::set<std::string> listAvailableTfliteModels(const std::filesystem::path& modelDir)
{
    std::set<std::string> models;
    if (modelDir.empty())
        return models;

    std::error_code ec;
    if (!std::filesystem::exists(modelDir, ec) || !std::filesystem::is_directory(modelDir, ec))
        return models;

    for (const auto& entry : std::filesystem::directory_iterator(modelDir, ec))
    {
        if (ec)
            break;
        if (!entry.is_regular_file(ec))
            continue;
        if (entry.path().extension() == ".tflite")
            models.insert(entry.path().filename().string());
    }
    return models;
}

class LiteRtIntegration : public nx::sdk::analytics::Integration
{
protected:
    nx::sdk::Result<nx::sdk::analytics::IEngine*> doObtainEngine() override
    {
        return new nx::vms_server_plugins::analytics::nx_litert_plugin::Engine(this);
    }

    std::string manifestString() const override
    {
        using nx::kit::Json;

        const auto util = utilityProvider();
        const std::filesystem::path modelDir = util
            ? std::filesystem::path(util->homeDir())
            : std::filesystem::path{};

        const std::set<std::string> models = listAvailableTfliteModels(modelDir);

        Json::array modelInfoItems = {
            Json::object {
                { "type", "Label" },
                { "caption", "Model Folder" },
                { "text", modelDir.empty() ? "(not set)" : modelDir.string() },
            },
        };

        struct KnownModelEntry
        {
            const char* caption;
            nx::vms_server_plugins::analytics::nx_litert_plugin::ModelType type;
        };
        using ModelType = nx::vms_server_plugins::analytics::nx_litert_plugin::ModelType;
        using Accelerator = nx::vms_server_plugins::analytics::nx_litert_plugin::Accelerator;
        static constexpr KnownModelEntry kKnownModels[] = {
            { "SSDLite MobileDet", ModelType::ssdliteMobiledet },
            { "SSD MobileNet v2", ModelType::ssdMobilenetV2 },
            { "YOLOv8", ModelType::yolov8 },
            { "YOLOv9", ModelType::yolov9 },
            { "YOLO26", ModelType::yolo26 },
        };

        std::set<std::string> matchedFiles;
        bool anyKnownFound = false;
        for (const auto& entry : kKnownModels)
        {
            const auto cpuFile = nx::vms_server_plugins::analytics::nx_litert_plugin::
                findMatchingModelFilename(modelDir, entry.type, Accelerator::cpu);
            const auto tpuFile = nx::vms_server_plugins::analytics::nx_litert_plugin::
                findMatchingModelFilename(modelDir, entry.type, Accelerator::edgetpu);
            if (cpuFile)
                matchedFiles.insert(*cpuFile);
            if (tpuFile)
                matchedFiles.insert(*tpuFile);
            if (cpuFile || tpuFile)
                anyKnownFound = true;

            if (cpuFile && tpuFile)
            {
                modelInfoItems.push_back(Json::object {
                    { "type", "Label" },
                    { "caption", entry.caption },
                    { "text", "CPU: " + *cpuFile + " | EdgeTPU: " + *tpuFile },
                });
            }
            else if (cpuFile)
            {
                modelInfoItems.push_back(Json::object {
                    { "type", "Label" },
                    { "caption", entry.caption },
                    { "text", "CPU: " + *cpuFile + " | EdgeTPU: (not found)" },
                });
            }
            else if (tpuFile)
            {
                modelInfoItems.push_back(Json::object {
                    { "type", "Label" },
                    { "caption", entry.caption },
                    { "text", "CPU: (not found) | EdgeTPU: " + *tpuFile },
                });
            }
            else
            {
                modelInfoItems.push_back(Json::object {
                    { "type", "Banner" },
                    { "icon", "warning" },
                    { "text", std::string(entry.caption) +
                        ": No matching .tflite file found (excluded from camera settings)." },
                });
            }
        }

        std::string customText;
        for (const auto& file : models)
        {
            if (matchedFiles.count(file) > 0)
                continue;
            if (!customText.empty())
                customText += ", ";
            customText += file;
        }
        if (!customText.empty())
        {
            modelInfoItems.push_back(Json::object {
                { "type", "Label" },
                { "caption", "Other Custom Models" },
                { "text", customText },
            });
        }

        if (!anyKnownFound && customText.empty())
        {
            modelInfoItems.push_back(Json::object {
                { "type", "Banner" },
                { "icon", "warning" },
                { "text", "No .tflite model files found in the model folder." },
            });
        }

        const int coreCount = std::max(1, (int) std::thread::hardware_concurrency());
        const bool edgeTpuAvailable =
            nx::vms_server_plugins::analytics::nx_litert_plugin::isUsbEdgeTpuAvailable();

        Json::array perfItems = {
            Json::object {
                { "type", "SpinBox" },
                { "name", "threadCount" },
                { "caption", "CPU Cores" },
                { "description", "Logical CPU cores used per shared CPU inference pipeline." },
                { "defaultValue", coreCount },
                { "minValue", 1 },
                { "maxValue", coreCount },
            },
        };
        if (edgeTpuAvailable)
        {
            perfItems.push_back(Json::object {
                { "type", "ComboBox" },
                { "name", "edgetpuPerformance" },
                { "caption", "EdgeTPU Performance" },
                { "description", "Operating frequency / power level for Coral EdgeTPU (USB)." },
                { "defaultValue", nx::vms_server_plugins::analytics::nx_litert_plugin::Config::Default::kEdgeTpuPerformance },
                { "range", Json::array { "Max", "High", "Medium", "Low" } },
            });
        }
        perfItems.push_back(Json::object {
            { "type", "SpinBox" },
            { "name", "telemetryIntervalSec" },
            { "caption", "Telemetry Event Interval (s)" },
            { "description", "Interval in seconds to emit telemetry Plugin Diagnostic Events "
              "with inference latency, effective FPS, active accelerator, and frame-skip ratios (0 disables)." },
            { "defaultValue", nx::vms_server_plugins::analytics::nx_litert_plugin::Config::Default::kTelemetryIntervalSec },
            { "minValue", 0 },
            { "maxValue", 86400 },
        });

        const Json manifest = Json::object {
            { "id", "nx.nx_litert_plugin" },
            { "name", "LiteRT Object Detection" },
            { "description",
                "This is an open-source plugin demonstrating people, vehicle, and animal detection "
                "and tracking using LiteRT and libyuv." },
            { "version", "1.3.0" },
            { "vendor", "Open Source" },
            { "engineSettingsModel", Json::object {
                { "type", "Settings" },
                { "items", Json::array {
                    Json::object {
                        { "type", "CheckBox" },
                        { "name", "globalEnabled" },
                        { "caption", "Enable Analytics Processing" },
                        { "description",
                            "Master switch to enable or pause inference and tracking across all cameras." },
                        { "defaultValue", true },
                    },
                    Json::object {
                        { "type", "CheckBox" },
                        { "name", "diagnosticEventsEnabled" },
                        { "caption", "Enable Diagnostic Events" },
                        { "description",
                            "Emit telemetry and critical error Plugin Diagnostic Events to the VMS server." },
                        { "defaultValue", true },
                    },
                    Json::object {
                        { "type", "Banner" },
                        { "icon", "info" },
                        { "text",
                            "Note: VMS Motion Detection must be enabled on each camera for object detections "
                            "to be emitted. Detections are queued and matched against NVR motion events to "
                            "prevent orphaned tracks outside recorded time ranges." },
                    },
                    Json::object {
                        { "type", "GroupBox" },
                        { "caption", "Performance & Telemetry" },
                        { "items", perfItems },
                    },
                    Json::object {
                        { "type", "GroupBox" },
                        { "caption", "Models" },
                        { "items", modelInfoItems },
                    },
                } },
            } },
        };
        return manifest.dump();
    }
};

} // namespace

extern "C" NX_PLUGIN_API nx::sdk::IIntegration* createNxPlugin()
{
    return new LiteRtIntegration();
}
