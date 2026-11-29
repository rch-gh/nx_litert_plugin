// Copyright 2019-present Network Optix, Inc. Licensed under MPL 2.0: www.mozilla.org/MPL/2.0/

#include "engine.h"

#include <thread>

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
    obtainPluginHomeDir();
}

Engine::~Engine() noexcept
{
}

void Engine::doObtainDeviceAgent(Result<IDeviceAgent*>* outResult, const IDeviceInfo* deviceInfo)
{
    *outResult = new DeviceAgent(this, deviceInfo);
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

std::string Engine::manifestString() const noexcept
{
    constexpr int kSecondsPerDay = 86400;
    const int coreCount = (int) std::thread::hardware_concurrency();
    using nx::kit::Json;
    std::vector<Json> lineItems;
    for (int i = 1; i <= RoiLine::kMaxCount; ++i)
    {
        using namespace settings::roi_line;

        lineItems.push_back(Json::object {
            { "type", "LineFigure"},
            { "name", polyline::name(i) },
            { "caption", "Line #" + std::to_string(i) },
            { "maxPoints", RoiLine::kMaxPoints },
        });
    }
    Json linesGroupBox = Json::object {
        { "type", "GroupBox" },
        { "caption", "Lines" },
        { "items", Json(lineItems) }
    };

    std::vector<Json> areaMonitoringItems;
    for (int i = 1; i <= RoiArea::kMaxCount; ++i)
    {
        using namespace settings::roi_area;

        std::vector<Json> areaItems{};

        const std::string namePrefix = settingPrefix(i);

        areaItems.push_back(Json::object {
            { "type", "PolygonFigure" },
            { "name", polygon::name(i) },
            { "caption", "Area #" + std::to_string(i) },
            { "maxPoints", RoiArea::kMaxPoints },
        });

        areaItems.push_back(Json::object {
            { "type", "CheckBoxGroup" },
            { "name", namePrefix + "DetectionsEnabled" },
            { "caption", "Detections" },
            { "description", "Choose which events you want to capture with the plugin.<br>"
              "Define event response rules in Event Rules window." },
            { "defaultValue", Json::array {
                entrance_detection_enabled::name(i),
                exit_detection_enabled::name(i),
                appearance_detection_enabled::name(i),
                disappearance_detection_enabled::name(i),
                loitering_detection_enabled::name(i),
                crossing_enabled::name(i),
            }},
            { "range", Json::array {
                entrance_detection_enabled::name(i),
                exit_detection_enabled::name(i),
                appearance_detection_enabled::name(i),
                disappearance_detection_enabled::name(i),
                loitering_detection_enabled::name(i),
                crossing_enabled::name(i),
            }},
            { "itemCaptions", Json::object {
                { entrance_detection_enabled::name(i), "Entrance" },
                { exit_detection_enabled::name(i), "Exit" },
                { appearance_detection_enabled::name(i), "Appearance" },
                { disappearance_detection_enabled::name(i), "Disappearance" },
                { loitering_detection_enabled::name(i), "Loitering" },
                { crossing_enabled::name(i), "Crossing" },
            }},
        });

        areaItems.push_back(Json::object {
            { "type", "SpinBox" },
            { "name", detection_sensitivity::name(i) },
            { "caption", "Detection Sensitivity (%)" },
            { "description", "Sensitivity of object intersection with area." },
            { "defaultValue", (int) (detection_sensitivity::kDefault * 100) },
            { "minValue", 1 },
            { "maxValue", 100 },
        });
        areaItems.push_back(Json::object {
            { "type", "SpinBox" },
            { "name", loitering_detection_duration::name(i) },
            { "caption", "Loitering Duration (s)" },
            { "description", "Total time the object was in the area for triggering the event." },
            { "defaultValue", (int) loitering_detection_duration::kDefault.count() },
            { "minValue", 1 },
            { "maxValue", kSecondsPerDay },
        });

        areaMonitoringItems.push_back(Json::object {
            { "type", "GroupBox" },
            { "caption", "Area" },
            { "items", Json(areaItems) }
        });
    }
    using D = Config::Default;

    const auto performance = Json::object {
        { "type", "GroupBox" },
        { "caption", "Performance" },
        { "items", Json::array {
            Json::object {
                { "type", "SpinBox" },
                { "caption", "CPU Cores" },
                { "description", "Max number of logical CPU cores used for "
                  "object detection and tracking."},
                { "name", "threadCount" },
                { "defaultValue", coreCount },
                { "minValue", 1 },
                { "maxValue", coreCount },
            },
        } },
    };

    const bool edgeTpuAvailable = isUsbEdgeTpuAvailable();
    Json::array acceleratorRange = { "cpu" };
    Json::object acceleratorCaptions = {
        { "cpu", "CPU" },
    };
    if (edgeTpuAvailable)
    {
        acceleratorRange.push_back("edgetpu");
        acceleratorCaptions["edgetpu"] = "USB Coral EdgeTPU";
    }

    const auto objectDetection = Json::object {
        { "type", "GroupBox" },
        { "caption", "Object Detection" },
        { "items", Json::array {
            Json::object {
                { "type", "ComboBox" },
                { "name", "modelType" },
                { "caption", "Model Architecture" },
                { "description", "LiteRT (.tflite) object detection model architecture." },
                { "defaultValue", "ssd_mobiledet" },
                { "range", Json::array { "ssd_mobiledet", "yolov8", "yolo26n" } },
                { "itemCaptions", Json::object {
                    { "ssd_mobiledet", "SSD MobileDet (COCO)" },
                    { "yolov8", "YOLOv8-ReLU6" },
                    { "yolo26n", "YOLO26n" },
                } },
            },
            Json::object {
                { "type", "ComboBox" },
                { "name", "accelerator" },
                { "caption", "Accelerator" },
                { "description", edgeTpuAvailable
                    ? "Inference backend: CPU (default) or USB Coral EdgeTPU."
                    : "Inference backend: CPU (default). No USB Coral EdgeTPU detected." },
                { "defaultValue", "cpu" },
                { "range", acceleratorRange },
                { "itemCaptions", acceleratorCaptions },
            },
            edgeTpuAvailable ? Json::object {
                { "type", "ComboBox" },
                { "name", "edgetpuPerformance" },
                { "caption", "EdgeTPU Performance" },
                { "description", "Operating frequency / power level for USB Coral EdgeTPU." },
                { "defaultValue", D::kEdgeTpuPerformance },
                { "range", Json::array { "Max", "High", "Medium", "Low" } },
            } : Json::object {
                { "type", "TextField" },
                { "name", "edgetpuPerformance" },
                { "caption", "EdgeTPU Performance" },
                { "description", "Unused when USB Coral EdgeTPU is not present." },
                { "defaultValue", D::kEdgeTpuPerformance },
            },
            Json::object {
                { "type", "TextField" },
                { "name", "modelFile" },
                { "caption", "Custom Model File (optional)" },
                { "description", "Optional .tflite filename (relative to plugin dir) or absolute path." },
                { "defaultValue", "" },
            },
            Json::object {
                { "type", "SpinBox" },
                { "caption", "Detection Confidence (%)" },
                { "description",
                  "With this or greater percentage of confidence, an object "
                  "(person, vehicle, or animal) is detected."},
                { "name", "minDetectionConfidence" },
                { "defaultValue",
                  (int) round((double) D::kMinDetectionConfidence * 100) },
                { "minValue", 1 },
                { "maxValue", 100 },
            },
            Json::object {
                { "type", "SpinBox" },
                { "caption", "Max Inference FPS" },
                { "description",
                  "Maximum inference rate per camera (fps). When lower than the stream FPS, "
                  "frames are evenly interleaved and tracked between detections." },
                { "name", "detectionFrequencyFps" },
                { "defaultValue", D::kDetectionFrequencyFps },
                { "minValue", 1 },
                { "maxValue", 100 },
            },
            Json::object {
                { "type", "SpinBox" },
                { "caption", "Min Motion Threshold (%)" },
                { "description",
                  "Minimum percentage of motion grid cells required to trigger inference. "
                  "Helps ignore minor background noise."},
                { "name", "minMotionPercentage" },
                { "defaultValue", (int) D::kMinMotionPercentage },
                { "minValue", 0 },
                { "maxValue", 100 },
            },
            Json::object {
                { "type", "SpinBox" },
                { "caption", "Max Motion Threshold (%)" },
                { "description",
                  "Maximum percentage of motion grid cells allowed to trigger inference. "
                  "Helps ignore scene-wide motion such as rain, snow, or lighting shifts."},
                { "name", "maxMotionPercentage" },
                { "defaultValue", (int) D::kMaxMotionPercentage },
                { "minValue", 1 },
                { "maxValue", 100 },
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

    const auto objectTracking = Json::object {
        { "type", "GroupBox" },
        { "caption", "Object Tracking" },
        { "items", Json::array {
            Json::object {
                { "type", "SpinBox" },
                { "caption", "Track Reset Timeout (s)" },
                { "description",
                  "Tracks are considered different if detections of the same "
                  "person are separated by more than this value." },
                { "name", "minIntervalBetweenTracks" },
                { "defaultValue", (int) D::kMinIntervalBetweenTracks.count() },
                { "minValue", 1 },
                { "maxValue", kSecondsPerDay },
            },
        } },
    };

    const Json manifestJson = Json::object {
        { "capabilities", "needUncompressedVideoFrames_yuv420" },
        { "streamTypeFilter", "motion|uncompressedVideo" },
        { "preferredStream", "secondary" },
        { "deviceAgentSettingsModel", Json::object {
            { "type", "Settings" },
            { "sections", Json::array {
                Json::object {
                    { "type", "Section" },
                    { "caption", "General" },
                    { "items", Json::array {
                        performance,
                        objectDetection,
                        objectTracking,
                    } },
                },
                Json::object {
                    { "type", "Section" },
                    { "caption", "Line Crossing" },
                    { "items", Json::array { linesGroupBox } },
                },
                Json::object {
                    { "type", "Section" },
                    { "caption", "Area Monitoring" },
                    { "items", Json(areaMonitoringItems) },
                },
            } },
        } },
    };
    return manifestJson.dump();
}

} // namespace nx::vms_server_plugins::analytics::nx_litert_plugin

namespace {

static const std::string kPluginManifest = R"json(
{
    "id": "nx.nx_litert_plugin",
    "name": "LiteRT Object Detection",
    "description": ")json"
        "This is an open-source plugin demonstrating people, vehicle, and animal detection "
        "and tracking using LiteRT and libyuv."
        R"json(",
    "version": "1.0.0"
})json";

} // namespace

extern "C" NX_PLUGIN_API nx::sdk::IIntegration* createNxPlugin()
{
    return new nx::sdk::analytics::Integration(
        kPluginManifest,
        [](nx::sdk::analytics::Integration* integration)
        {
            return new nx::vms_server_plugins::analytics::nx_litert_plugin::Engine(integration);
        });
}
