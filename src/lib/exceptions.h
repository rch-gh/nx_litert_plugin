// Copyright 2019-present Network Optix, Inc. Licensed under MPL 2.0: www.mozilla.org/MPL/2.0/

#pragma once

#include <stdexcept>
#include <string>

namespace nx::vms_server_plugins::analytics::nx_litert_plugin {

using namespace std::string_literals;

class Error: public std::runtime_error { using std::runtime_error::runtime_error; };

class PluginLoadingError: public Error { using Error::Error; };

class ModelLoadingError: public PluginLoadingError
    { using PluginLoadingError::PluginLoadingError; };

class InferenceError: public Error { using Error::Error; };

class ObjectDetectorError: public Error { using Error::Error; };

class ObjectDetectionError: public ObjectDetectorError
    { using ObjectDetectorError::ObjectDetectorError; };

class ObjectTrackerError: public Error { using Error::Error; };

class ObjectTrackingError: public ObjectTrackerError
    { using ObjectTrackerError::ObjectTrackerError; };

class RoiError: public Error { using Error::Error; };

class FrameProcessingError: public Error { using Error::Error; };

} // namespace nx::vms_server_plugins::analytics::nx_litert_plugin
