# LiteRT Object Detection Analytics Plugin

Derived from the `openvino_object_detection_analytics_plugin` example in [networkoptix/nx_open_integrations](https://github.com/networkoptix/nx_open_integrations). Licensed under MPL 2.0: https://www.mozilla.org/MPL/2.0/.

This is an open-source analytics plugin for Nx Meta / Network Optix VMS demonstrating people, vehicle, and animal detection and tracking using **LiteRT** (formerly TensorFlow Lite) and **libyuv**. It replaces the original OpenVINO inference engine and OpenCV image processing dependencies with:

- **LiteRT (`v2.4.0`)** for neural network inference, supporting:
  - **Object classes** (within COCO model capabilities):
    - `nx.base.Person`
    - `nx.base.Vehicle` with `Type` attribute (`Bicycle`, `Car`, `Motorcycle`, `Airplane`, `Bus`, `Train`, `Truck`, `Boat`)
    - `nx.base.Animal` with `Type` attribute (`Bird`, `Cat`, `Dog`, `Horse`, `Sheep`, `Cow`, `Elephant`, `Bear`, `Zebra`, `Giraffe`)
  - **Quantized model architectures** (`uint8`/`int8` only; FP32 disabled, selectable in plugin configuration):
    - `none` (default): Disables inference and frame processing for that device
    - `ssd_mobiledet`: SSD MobileDet COCO (`ssdlite_mobiledet_coco_qat_postprocess*.tflite`)
    - `yolov8`: YOLOv8-ReLU6 INT8 (`yolov8n_int8.tflite`)
    - `yolo26n`: YOLO26n INT8 (`yolo26n_int8.tflite`)
    - Optional custom quantized `.tflite` model file path (`modelFile`)
  - **Accelerators** (selectable in plugin configuration):
    - `cpu` (default): LiteRT CPU execution (built-in XNNPACK/RUY enabled by default, no delegate)
    - `edgetpu` (optional): USB Coral EdgeTPU via `TfLiteExternalDelegate` (`libedgetpu.so.1`), exposed in the UI only when a USB EdgeTPU device is detected at runtime
  - **Per-camera FPS limiter, motion gating & stream resilience**:
    - Configurable `Max Inference FPS` (`detectionFrequencyFps`, default `5` fps) evenly interleaves frames via timestamp pacing when lower than the stream FPS.
    - `minMotionPercentage` (default `1%`) / `maxMotionPercentage` (default `80%`) evaluate active cells in Nx motion metadata to skip inference on minor noise, no-motion frames, unchanged consecutive motion areas, or scene-wide motion (e.g. rain/snow), with optional `detectOnlyInRois` gating.
    - Handles dropped frames and stream discontinuities (backwards timestamp jumps or prolonged outages) by advancing lost-track age or flushing stale tracks and resetting pacing/motion state.
  - **Shared global inference scheduler**: Coordinates bounded CPU worker slots across all cameras (`max(1, cores / threadCount)`) and serializes USB Coral EdgeTPU `Invoke()` calls in fair FIFO order.
  - **Tracking, smoothing, stationary classification & Best Shots**:
    - Configurable EMA bounding-box smoothing (`boxSmoothingPct`, default `40%`).
    - Stationary vs. moving classification (`Movement`: `"Moving"` / `"Stationary"` attribute, optional `ignoreStationaryObjects` suppression, and `Stopped / Abandoned Object` events after `stationaryDurationSec`).
    - Y-plane sharpness, size, margin, and confidence-weighted Best-Shot selection.
  - **Runtime telemetry & error logging**: Logs active accelerator (`CPU/XNNPACK` or `EdgeTPU` with USB device path and performance level), avg/max inference latency, effective inference FPS, and frame-skip ratios every `telemetryIntervalSec` (default `60s`), and logs critical errors via `NX_PRINT` in addition to Nx diagnostic events.
- **libyuv + YUV420**: Requests `needUncompressedVideoFrames_yuv420` directly from Nx Server, downscales in I420 space (`libyuv::I420Scale` with `kFilterBox`), and converts directly to RGB24 (`libyuv::I420ToRAW`), completely eliminating OpenCV and full-frame BGR conversions.
- **Pure C++ Tracking-by-Matching (`src/tbm/`)**: Derived from OpenCV's `tbm` tracker, using `libyuv::ScalePlane` (`kFilterLinear`) on the Y (luma) plane for fast descriptors, normalized cross-correlation, and Kuhn-Munkres assignment without OpenCV or a separate ReID network.
- **Removed `src/app`**: The standalone OpenCV HighGUI/VideoIO test application has been removed.

## Camera Configuration & UI

Per-camera settings in Nx Meta (**Camera Settings → Plugins → LiteRT Object Detection**) are organized into five sections using native Nx SDK UI controls:

- **General**:
  - **Model & Accelerator**: `modelType` (`none` [default], `ssd_mobiledet`, `yolov8`, `yolo26n`), `accelerator` (`cpu`, or `edgetpu` when a USB Coral EdgeTPU is detected), `edgetpuPerformance` (`Max`/`High`/`Medium`/`Low`), and optional custom `modelFile`.
  - **Performance & Telemetry**: `threadCount` (CPU cores), `detectionFrequencyFps` (Max Inference FPS), and `telemetryIntervalSec`.
- **Detection & Filters**:
  - **Motion Gating**: `minMotionPercentage`, `maxMotionPercentage`, and `detectOnlyInRois`.
  - **Class Toggles & Confidence**: Independent enable checkboxes and confidence thresholds for `Person`, `Vehicle`, and `Animal` (with `minDetectionConfidence` fallback).
  - **Object Size Bounds**: Native `ObjectSizeConstraints` (`objectSizeConstraints`) widget for drawing minimum and maximum object bounding-box sizes directly on the video preview.
- **Tracking**:
  - **Track Lifecycle & Smoothing**: `minIntervalBetweenTracks` and `boxSmoothingPct` (EMA box smoothing).
  - **Stationary Objects**: `ignoreStationaryObjects` and `stationaryDurationSec`.
- **Line Crossing**: Dynamic `Repeater` of `LineFigure` items (`line1Polyline`–`line10Polyline`) with interactive direction selection (`allowedDirections: "any"`), labels, and camera overlay toggles.
- **Area Monitoring**: Dynamic `Repeater` of `PolygonFigure` items (`area1Polygon`–`area10Polygon`) with per-area event toggles (`Entrance`, `Exit`, `Appearance`, `Disappearance`, `Loitering`, `Crossing`), sensitivity, and loitering duration.

For general information about building and installing Plugins for Nx Server, see `readme.md` in the Nx Server Plugin SDK (called Metadata SDK before 6.1).

## License

This software is licensed under Mozilla Public License Version 2.0, and uses third-party libraries that are distributed under their own terms; see [notice.md](notice.md).

## Building

### Prerequisites

- CMake 4.0+ and a C++20 compiler (GCC 13+ recommended)
- `libyuv-dev` (for `libyuv.h` and `libyuv`)
- LiteRT (`2.4.0` by default) and Nx Server Plugin SDK (`6.1.3` by default) are fetched automatically into `build/_deps` via CMake `FetchContent`.

Install `libyuv-dev` on Ubuntu/Debian:
```bash
sudo apt-get update
sudo apt-get install -y libyuv-dev
```

### Build steps

If `-DnxSdkDir=<unpacked_sdk_dir>` is omitted, `CMakeLists.txt` downloads and unpacks Nx Server Plugin SDK (`NX_SDK_VERSION`, default `6.1.3`) into `build/_deps` during configuration. You can override versions with `-DLITERT_VERSION=<ver>` and `-DNX_SDK_VERSION=<ver>` (plus `-DNX_SDK_BUILD=<build>` for non-default SDK versions).

```bash
cmake -B build -S . -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j
```

On success, the built plugin and distribution archive appear at:
- `build/libnx_litert_plugin.so`
- `build/nx_litert_plugin.zip`

To install the plugin, unpack `nx_litert_plugin.zip` (or copy `libnx_litert_plugin.so` along with your `.tflite` model files) into:
`<nx_server_installation_dir>/bin/plugins/nx_litert_plugin/`
