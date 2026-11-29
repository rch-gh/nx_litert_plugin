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
    Json linesGroupBox = Json::object {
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
    };

    using namespace settings::roi_area;
    const Json areaMonitoringRepeater = Json::object {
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
                        "area#EntranceDetectionEnabled",
                        "area#ExitDetectionEnabled",
                        "area#AppearanceDetectionEnabled",
                        "area#DisappearanceDetectionEnabled",
                        "area#LoiteringDetectionEnabled",
                        "area#CrossingEnabled",
                    }},
                    { "range", Json::array {
                        "area#EntranceDetectionEnabled",
                        "area#ExitDetectionEnabled",
                        "area#AppearanceDetectionEnabled",
                        "area#DisappearanceDetectionEnabled",
                        "area#LoiteringDetectionEnabled",
                        "area#CrossingEnabled",
                    }},
                    { "itemCaptions", Json::object {
                        { "area#EntranceDetectionEnabled", "Entrance" },
                        { "area#ExitDetectionEnabled", "Exit" },
                        { "area#AppearanceDetectionEnabled", "Appearance" },
                        { "area#DisappearanceDetectionEnabled", "Disappearance" },
                        { "area#LoiteringDetectionEnabled", "Loitering" },
                        { "area#CrossingEnabled", "Crossing" },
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
    };
    using D = Config::Default;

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

    const auto modelAndAccelerator = Json::object {
        { "type", "GroupBox" },
        { "caption", "Model & Accelerator" },
        { "items", Json::array {
            Json::object {
                { "type", "ComboBox" },
                { "name", "modelType" },
                { "caption", "Model Architecture" },
                { "description", "LiteRT (.tflite) object detection model architecture (None disables processing)." },
                { "defaultValue", "none" },
                { "range", Json::array { "none", "ssd_mobiledet", "yolov8", "yolo26n" } },
                { "itemCaptions", Json::object {
                    { "none", "None (Disabled)" },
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
        } },
    };

    const auto performanceAndTelemetry = Json::object {
        { "type", "GroupBox" },
        { "caption", "Performance & Telemetry" },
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
                { "caption", "Telemetry Log Interval (s)" },
                { "description", "Interval in seconds to log inference latency, effective FPS, "
                  "active accelerator, and frame-skip ratios (0 disables)." },
                { "name", "telemetryIntervalSec" },
                { "defaultValue", D::kTelemetryIntervalSec },
                { "minValue", 0 },
                { "maxValue", kSecondsPerDay },
            },
        } },
    };

    const auto motionGating = Json::object {
        { "type", "GroupBox" },
        { "caption", "Motion Gating" },
        { "items", Json::array {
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
                        modelAndAccelerator,
                        performanceAndTelemetry,
                    } },
                },
                Json::object {
                    { "type", "Section" },
                    { "caption", "Detection & Filters" },
                    { "items", Json::array {
                        motionGating,
                        classFilters,
                        sizeBounds,
                    } },
                },
                Json::object {
                    { "type", "Section" },
                    { "caption", "Tracking" },
                    { "items", Json::array {
                        trackLifecycle,
                        stationaryObjects,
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
                    { "items", Json::array { areaMonitoringRepeater } },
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
