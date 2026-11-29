# LiteRT Object Detection Analytics Plugin

Derived from the `openvino_object_detection_analytics_plugin` example in [networkoptix/nx_open_integrations](https://github.com/networkoptix/nx_open_integrations). Licensed under MPL 2.0: https://www.mozilla.org/MPL/2.0/.

This is an open-source analytics plugin for Nx Meta / Network Optix VMS demonstrating people, vehicle, and animal detection and tracking using **LiteRT** (formerly TensorFlow Lite) and **libyuv**. It replaces the original OpenVINO inference engine and OpenCV image processing dependencies with:

- **LiteRT (`v2.4.0`)** for neural network inference, supporting:
  - **Object classes** (within COCO model capabilities):
    - `nx.base.Person`
    - `nx.base.Vehicle` with `Type` attribute (`Bicycle`, `Car`, `Motorcycle`, `Airplane`, `Bus`, `Train`, `Truck`, `Boat`)
    - `nx.base.Animal` with `Type` attribute (`Bird`, `Cat`, `Dog`, `Horse`, `Sheep`, `Cow`, `Elephant`, `Bear`, `Zebra`, `Giraffe`)
  - **Quantized model architectures** (`uint8`/`int8` only; FP32 disabled, selectable in plugin configuration):
    - `ssd_mobiledet`: SSD MobileDet COCO (`ssdlite_mobiledet_coco_qat_postprocess*.tflite`)
    - `yolov8`: YOLOv8-ReLU6 INT8 (`yolov8n_int8.tflite`)
    - `yolo26n`: YOLO26n INT8 (`yolo26n_int8.tflite`)
    - Optional custom quantized `.tflite` model file path (`modelFile`)
  - **Accelerators** (selectable in plugin configuration):
    - `cpu` (default): LiteRT CPU execution (built-in XNNPACK/RUY enabled by default, no delegate)
    - `edgetpu` (optional): USB Coral EdgeTPU via `TfLiteExternalDelegate` (`libedgetpu.so.1`), exposed in the UI only when a USB EdgeTPU device is detected at runtime
  - **Per-camera FPS limiter & motion gating**: Configurable `Max Inference FPS` (`detectionFrequencyFps`, default `5` fps) evenly interleaves frames via timestamp pacing when lower than the stream FPS, and `minMotionPercentage` (default `1%`) / `maxMotionPercentage` (default `80%`) evaluate the percentage of active cells in Nx motion metadata to skip inference on minor noise, no-motion frames, unchanged consecutive motion areas, or scene-wide motion (e.g. rain/snow).
- **libyuv + YUV420**: Requests `needUncompressedVideoFrames_yuv420` directly from Nx Server, downscales in I420 space (`libyuv::I420Scale` with `kFilterBox`), and converts directly to RGB24 (`libyuv::I420ToRAW`), completely eliminating OpenCV and full-frame BGR conversions.
- **Pure C++ Tracking-by-Matching (`src/tbm/`)**: Derived from OpenCV's `tbm` tracker, using `libyuv::ScalePlane` (`kFilterLinear`) on the Y (luma) plane for fast descriptors, normalized cross-correlation, and Kuhn-Munkres assignment without OpenCV or a separate ReID network.
- **Removed `src/app`**: The standalone OpenCV HighGUI/VideoIO test application has been removed.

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
