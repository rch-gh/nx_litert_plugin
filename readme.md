# LiteRT Object Detection Analytics Plugin

Derived from the `openvino_object_detection_analytics_plugin` example in [networkoptix/nx_open_integrations](https://github.com/networkoptix/nx_open_integrations). Licensed under MPL 2.0: https://www.mozilla.org/MPL/2.0/.

This is an open-source analytics plugin for Nx Meta / Network Optix VMS demonstrating people, vehicle, and animal detection and tracking using **LiteRT** (formerly TensorFlow Lite) and **libyuv**. It replaces the original OpenVINO inference engine and OpenCV image processing dependencies with:

- **LiteRT (`v2.4.0`)** for neural network inference, supporting:
  - **Object classes** (within COCO model capabilities):
    - `nx.base.Person`
    - `nx.base.Vehicle` with `Type` attribute (`Bicycle`, `Car`, `Motorcycle`, `Airplane`, `Bus`, `Train`, `Truck`, `Boat`)
    - `nx.base.Animal` with `Type` attribute (`Bird`, `Cat`, `Dog`, `Horse`, `Sheep`, `Cow`, `Elephant`, `Bear`, `Zebra`, `Giraffe`)
    - `nx.litert.Object` with `Type` attribute (`Backpack`, `Umbrella`, `Handbag`, `Suitcase`, `Bottle`, `Chair`, `Couch`, `Potted Plant`, `Dining Table`, `Book`) — enabled for both SSD and YOLO models
  - **Quantized model architectures** (`uint8`/`int8` only; FP32 disabled, selectable in plugin configuration; `_edgetpu.tflite` suffix used automatically when EdgeTPU is selected):
    - `none` (default): Disables inference and frame processing for that device
    - `ssdlite_mobiledet`: SSDLite MobileDet (`ssdlite_mobiledet*.tflite` / `ssdlite_mobiledet*_edgetpu.tflite`)
    - `ssd_mobilenet_v2`: SSD MobileNet v2 (`ssd_mobilenet_v2*.tflite` / `ssd_mobilenet_v2*_edgetpu.tflite`)
    - `yolov8`: YOLOv8 INT8 (`yolov8*.tflite` / `yolov8*_edgetpu.tflite`)
    - `yolov9`: YOLOv9 INT8 (`yolov9*.tflite` / `yolov9*_edgetpu.tflite`)
    - `yolo26`: YOLO26 INT8 (`yolo26*.tflite` / `yolo26*_edgetpu.tflite`)
    - Optional custom quantized `.tflite` model file path (`modelFile`)
  - **Accelerators** (selectable in plugin configuration):
    - `cpu` (default): LiteRT CPU execution (built-in XNNPACK/RUY enabled by default, no delegate)
    - `edgetpu` (optional): USB Coral EdgeTPU via `TfLiteExternalDelegate` (`libedgetpu.so.1`), exposed in the UI only when a USB EdgeTPU device is detected at runtime
  - **Per-camera FPS limiter, self-contained luma motion gating & async pipeline**:
    - Configurable `FPS Cap Mode` (`fpsCapMode`: `adaptive` [default] or `fixed` hard cap) and `Max Inference FPS` (`detectionFrequencyFps`, default `5` fps). In **Adaptive** mode, target FPS scales dynamically from `2 fps` (stationary tracks) / `3 fps` (empty motion) up to `maxFps` (2+ moving tracks), with contention fallback when queue depth > 0 or inference exceeds `60 ms`.
    - Self-contained `64×36` Y-plane luma motion detector (2×2 pixel-averaged cell sampling, packed bitmask + bounding box) works identically on every camera regardless of whether Nx Motion Detection is enabled, with zero motion-metadata lag/sync buffering. `minMotionPercentage` (default `0.5%`, `0.1%` step) / `maxMotionPercentage` (default `80.0%`) skip inference on minor noise, IoU-similar motion masks (`similarMask`, IoU `>= 0.75`, retained across quiet gaps up to `3 s`), or scene-wide motion (e.g. rain/snow), with optional `detectOnlyInRois` gating.
    - Additional motion-filtering optimizations: min-object-size motion gate (skips tiny blobs below `0.8×` configured `minObjectWidth`/`minObjectHeight` when no tracks are active), adaptive per-cell static-noise EMA masking (suppresses repeatedly false-triggering cells such as swaying trees/glare at `>= 0.70` and decays cells overlapping real detections), and stationary-track motion suppression (ignores motion cells inside confirmed stationary track boxes between heartbeat checks).
    - Non-blocking per-camera worker thread: `pushUncompressedVideoFrame()` skips YUV420 copying before enqueue when there are no active tracks and frames are before the next scheduled inference (unless backoff is active), always drains the newest ready frame immediately to avoid trailing latency, and releases recycled frame buffers when idle or reset.
    - Handles dropped frames and stream discontinuities (backwards timestamp jumps or prolonged outages) by advancing lost-track age or flushing stale tracks and resetting pacing/motion state, and updates `forget_delay` in place when stream FPS changes without dropping active tracks.
  - **Shared global inference scheduler**: Coordinates bounded CPU worker slots across all cameras (`max(1, cores / threadCount)`) and serializes USB Coral EdgeTPU `Invoke()` calls with **priority scheduling** (moving multi-track cameras ahead of single-track and motion-only cameras) and anti-starvation aging. CPU preprocessing (`crop`/`resize`/`I420→RGB`) runs **before** slot acquisition so concurrent cameras overlap preprocessing with in-flight EdgeTPU inference.
  - **Bounding boxes, tracking, stationary classification, Best Shots & prolonged events**:
    - Dominant object color (`nx.sys.color` in `#RRGGBB` plus searchable `"Color"` attribute, sampled from the inner 60% of each box via a 64-bin weighted YUV420->RGB histogram and EMA-smoothed per track, with a cycling palette fallback), registered `"Confidence"` percentage attribute (`NN%`), and sequential reusable `"ID"` attributes (freed on track eviction, always picking the lowest unused ID `>= 1`, with RGB color distance check on spatial re-acquisition).
    - Velocity-adaptive EMA bounding-box smoothing (`boxSmoothingPct`, default `15%`), 2-hit (or single `>= 0.70` confidence) track confirmation before firing events/fallback best shots, confidence-weighted class/`subType` stabilization, and bounded `std::deque` detection history (`120` entries per track).
    - Stationary vs. moving classification (`Movement`: `"Moving"` / `"Stationary"` attribute, optional `ignoreStationaryObjects` suppression, track-aware idle-track refresh backoff — `0.5–1.0s` moving, `2.0–3.0s` when all tracks are stationary, emitting cached boxes for stationary tracks on skipped frames — and prolonged `stateDependent` `Stopped / Abandoned Object` events with start/finish `isActive`, `key`, and `trackId` after `stationaryDurationSec`).
    - Y-plane sharpness, size, margin, and confidence-weighted Best-Shot selection with **inline PNG thumbnails** (downscaled to `<= 160×160` via `libyuv` and encoded with a zero-dependency uncompressed PNG writer) plus `ObjectTrackTitlePacket` track labels (e.g., `"Person #3 (89%)"`).
  - **Telemetry & diagnostics**: Emits `Info`-level **Plugin Diagnostic Events** (gated by `diagnosticEventsEnabled`, suppressed when no frames/inferences occurred) every `telemetryIntervalSec` (default `60s`) containing active accelerator (`CPU/XNNPACK` or `EdgeTPU` with USB device path and performance level), motion mode (`motion=luma`/`off`), frame funnel with inline per-stage latency (`preprocessed {avg, max}`, `inferred {full, crop, avg, max}`, `postprocessed {avg, max}`), separate `fps=`, overall and per-technique inference reduction percentages (`idleCopy`, `staleDrop`, `fpsCap`, `backoff`, `noLumaMotion`, `similarMask`, `backpressure`), queue depth, and buffering lag. Per-inference duration logging is gated behind the `verboseDetectionLog` ini flag (default `0`). Critical errors are logged via `NX_PRINT` and (when enabled) emitted as `Error` diagnostic events.
- **libyuv + YUV420**: Requests `needUncompressedVideoFrames_yuv420` directly from Nx Server with `streamTypeFilter: "uncompressedVideo"`, applies optional even-aligned I420 motion/ROI cropping (unioned with active track bounds, aspect-ratio clamped to `[0.5, 2.0]`, applied when area `< 85%`), downscales in I420 space (`libyuv::I420Scale` with `kFilterLinear`) with aspect-ratio-preserving letterboxing (border-only `Y=114, U=128, V=128` fill in a unified `m_workY/U/V` buffer triple), and converts directly to RGB24 (`libyuv::I420ToRAW`), completely eliminating OpenCV and full-frame BGR conversions. YOLO post-processing uses reusable scratch buffers, hoisted `int8`/`uint8` row pointers, and cross-class NMS (`IoU > 0.75`) within the same object category.
- **Pure C++ ByteTrack + BoT-SORT-lite Tracker (`src/tbm/`)**: Replaces OpenCV's legacy TBM motion/affinity heuristic with a self-contained, `dt`-aware 8-state Kalman filter (`[cx, cy, w, h, vx, vy, vw, vh]`, with scaled measurement noise on crowded, low-conf, and recovery matches to protect velocity estimates), two-stage **ByteTrack** association (Stage 1 matches high-confidence detections via **BoT-SORT-lite** IoU + `libyuv::ScalePlane` Y-plane zero-mean NCC (ZNCC) with cached descriptor stats + EMA-smoothed 16-bin U/V chroma similarity, spatial/class pre-gating with soft mammal compatibility, crowded appearance weighting (`0.38` IoU weight) and aligned `0.05` IoU same-class overlap appearance freezing, cached `MatchTemplateDistance*`, and Kuhn-Munkres assignment; Stage 2 recovers occluded/blurred tracks against low-confidence detections down to `0.35` via IoU while skipping ambiguous multi-track overlaps and gating mismatched chroma, without polluting appearance templates, extracting chroma/color features, or spawning false-positive/duplicate tracks; Stage 3 uses ambiguity-aware occlusion recovery—strict luma+chroma gating when another compatible track is nearby, relaxed proximity+shape+chroma recovery when unambiguous), EMA confidence tracking, full-box out-of-frame checks, reusable dissimilarity and descriptor scratch matrices, smooth Kalman coasting across skipped inference frames and brief detector misses, O(1) per-track state with in-place track pruning, and wall-clock (`forget_delay_us`) / scale-invariant matching for consistent tracking across arbitrary stream frame rates (including VFR) and resolutions.
- **Removed `src/app`**: The standalone OpenCV HighGUI/VideoIO test application has been removed.

## Camera Configuration & UI

Plugin-wide settings (**System Administration → Plugins → LiteRT Object Detection**) provide:
- **Enable Analytics Processing** (`globalEnabled`): Global master on/off switch to pause or resume inference and tracking across all cameras.
- **Enable Diagnostic Events** (`diagnosticEventsEnabled`): Toggle telemetry and critical-error Plugin Diagnostic Events emitted to the VMS server.
- **Performance & Telemetry**: Shared `threadCount` (CPU cores per pipeline), `edgetpuPerformance` (`Max`/`High`/`Medium`/`Low` when Coral EdgeTPU (USB) is detected), and `telemetryIntervalSec` (Telemetry Event Interval).
- **Models**: Displays the resolved **Model Folder** (`homeDir`) and pairs each supported model architecture (`SSDLite MobileDet`, `SSD MobileNet v2`, `YOLOv8`, `YOLOv9`, `YOLO26`) with its matched CPU (`.tflite`) and EdgeTPU (`_edgetpu.tflite`) files on disk, plus any extra custom `.tflite` files.

Per-camera settings in Nx Meta (**Camera Settings → Plugins → LiteRT Object Detection**) are organized into five sections using native Nx SDK UI controls:

- **General**:
  - **Model & Engine**: `modelType` (`none` [default], `ssdlite_mobiledet`, `ssd_mobilenet_v2`, `yolov8`, `yolov9`, `yolo26`) and `accelerator` (`LiteRT` [default], or `EdgeTPU` when a Coral EdgeTPU (USB) is detected).
  - **Inference Rate**: `fpsCapMode` (`Adaptive` [default] or `Fixed Hard Cap`) and `detectionFrequencyFps` (Max Inference FPS / adaptive ceiling).
- **Detection & Filters**:
  - **Motion Gating**: `minMotionPercentage`, `maxMotionPercentage`, and `detectOnlyInRois`.
  - **Class Toggles & Confidence**: Independent enable checkboxes and confidence thresholds for `Person`, `Vehicle`, `Animal`, and `Object` (default `60%`, with `minDetectionConfidence` fallback).
  - **Object Size Bounds**: Native `ObjectSizeConstraints` (`objectSizeConstraints`) widget for drawing minimum and maximum object bounding-box sizes directly on the video preview.
- **Tracking**:
  - **Track Lifecycle & Smoothing**: `minIntervalBetweenTracks` and `boxSmoothingPct` (EMA box smoothing).
  - **Stationary Objects**: `ignoreStationaryObjects` and `stationaryDurationSec`.
- **Line Crossing**: Dynamic `Repeater` of `LineFigure` items (`line1Polyline`–`line3Polyline`) with interactive direction selection (`allowedDirections: "any"`), labels, and camera overlay toggles.
- **Area Monitoring**: Dynamic `Repeater` of `PolygonFigure` items (`area1Polygon`–`area3Polygon`) with per-area event toggles (`Entrance`, `Exit`, `Appearance`, `Disappearance`, `Loitering`, `Crossing`), sensitivity, and loitering duration.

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
- `build/libnx_litert_plugin.so` (Linux builds apply target-scoped visibility/RPATH, `-ffunction-sections -fdata-sections` with `--gc-sections`, optional LTO, and a linker version script exporting only `createNxPlugin`, `nxLibContext`, `nxSdkVersion`, and `nxSetUnitTestOptions`)
- `build/nx_litert_plugin.zip`

To install the plugin, unpack `nx_litert_plugin.zip` (or copy `libnx_litert_plugin.so` along with your `.tflite` model files) into:
`<nx_server_installation_dir>/bin/plugins/nx_litert_plugin/`

## Obtaining Models

Only **quantized (`uint8` / `int8`)** `.tflite` models are supported (FP32 models are disabled). Place model files in the plugin directory (next to `libnx_litert_plugin.so`), using the expected filename prefixes (`ssdlite_mobiledet*`, `ssd_mobilenet_v2*`, `yolov8*`, `yolov9*`, `yolo26*` / `yolov26*`) with an `_edgetpu.tflite` suffix for Coral EdgeTPU models.

### 1. Coral Edge TPU Pre-Compiled Models (`ssdlite_mobiledet`, `ssd_mobilenet_v2`)

Pre-quantized CPU and EdgeTPU COCO models can be downloaded from the Coral model archive:
- **Coral Object Detection Models:** https://coral.ai/models/object-detection/
- **Coral Test Data Repository (direct `.tflite` / `_edgetpu.tflite` files):** https://github.com/google-coral/test_data

Recommended files:
- **SSDLite MobileDet:** `ssdlite_mobiledet_coco_qat_postprocess.tflite` (CPU) and `ssdlite_mobiledet_coco_qat_postprocess_edgetpu.tflite` (EdgeTPU)
- **SSD MobileNet v2:** `ssd_mobilenet_v2_coco_quant_postprocess.tflite` (CPU) and `ssd_mobilenet_v2_coco_quant_postprocess_edgetpu.tflite` (EdgeTPU)

### 2. Ultralytics YOLO Export (`yolov8`, `yolov9`, `yolo26`)

Quantized INT8 `.tflite` and EdgeTPU models can be exported directly using Ultralytics:
- **Ultralytics TFLite Integration:** https://docs.ultralytics.com/integrations/tflite/
- **Ultralytics Coral Edge TPU Integration:** https://docs.ultralytics.com/integrations/coral-edge-tpu/

Example exports (`imgsz=320` for faster inference or `imgsz=640` for higher small-object recall):
```bash
# Quantized INT8 TFLite (CPU)
yolo export model=yolov8n.pt format=tflite int8=True imgsz=320

# Quantized INT8 + EdgeTPU compiled (_edgetpu.tflite)
yolo export model=yolov8n.pt format=edgetpu imgsz=320
```
Rename or copy the resulting `*int8.tflite` / `*_edgetpu.tflite` files into the plugin folder (for example, `yolov8n_int8.tflite`, `yolov8n_int8_edgetpu.tflite`, `yolo26n_full_integer_quant.tflite`, `yolo26n_full_integer_quant_edgetpu.tflite`).

### 3. Embedded OSNet-x0.25 Re-ID Weights (Optional, CPU)

The plugin supports embedding **OSNet-x0.25** person re-identification weights directly into `libnx_litert_plugin.so` at build time (run on CPU/XNNPACK only for crowded/multi-person frames or active-track recovery, with automatic fallback when absent).

Pre-converted INT8 TFLite / LiteRT weights can be obtained from:
- **OSNet-x0.25 INT8 TFLite / LiteRT:** https://github.com/LMLK-seal/OSNet-x0.25-INT8-TFLite-LiteRT

Alternatively, export from `torchreid` (`KaiyangZhou/deep-person-reid`, MIT License — see [notice.md](notice.md)) to ONNX and convert with `onnx2tf`:

```bash
# Export osnet_x0_25 to ONNX from deep-person-reid / torchreid, then:
onnx2tf -i osnet_x0_25.onnx -o osnet_tf --oiqt
cp osnet_tf/osnet_x0_25_full_integer_quant.tflite models/osnet_x0_25.tflite
```

CMake automatically detects `models/osnet_x0_25.tflite` (or `-DNX_OSNET_MODEL_PATH=<path>`) and embeds it via `cmake/embed_binary.cmake`. Pass `-DNX_EMBED_OSNET_REID=OFF` to disable embedding.
