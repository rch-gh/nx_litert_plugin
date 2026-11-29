// Copyright 2019-present Network Optix, Inc. Licensed under MPL 2.0: www.mozilla.org/MPL/2.0/

#pragma once

#include <chrono>
#include <memory>
#include <string>
#include <vector>

#include <nx/sdk/analytics/rect.h>
#include <nx/sdk/uuid.h>

#include "geometry.h"

namespace nx::vms_server_plugins::analytics::nx_litert_plugin {

struct CocoClassInfo
{
    int classId;
    const char* objectTypeId;
    const char* subType;
};

inline const CocoClassInfo* findCocoClassInfo(int classId)
{
    static constexpr CocoClassInfo kSupportedClasses[] = {
        { 0, "nx.base.Person", "" },
        // Vehicles
        { 1, "nx.base.Vehicle", "Bicycle" },
        { 2, "nx.base.Vehicle", "Car" },
        { 3, "nx.base.Vehicle", "Motorcycle" },
        { 4, "nx.base.Vehicle", "Airplane" },
        { 5, "nx.base.Vehicle", "Bus" },
        { 6, "nx.base.Vehicle", "Train" },
        { 7, "nx.base.Vehicle", "Truck" },
        { 8, "nx.base.Vehicle", "Boat" },
        // Animals
        { 14, "nx.base.Animal", "Bird" },
        { 15, "nx.base.Animal", "Cat" },
        { 16, "nx.base.Animal", "Dog" },
        { 17, "nx.base.Animal", "Horse" },
        { 18, "nx.base.Animal", "Sheep" },
        { 19, "nx.base.Animal", "Cow" },
        { 20, "nx.base.Animal", "Elephant" },
        { 21, "nx.base.Animal", "Bear" },
        { 22, "nx.base.Animal", "Zebra" },
        { 23, "nx.base.Animal", "Giraffe" },
    };
    for (const auto& entry : kSupportedClasses)
    {
        if (entry.classId == classId)
            return &entry;
    }
    return nullptr;
}

struct Detection
{
    Rect boundingBox = {{-1, -1}, {-1, -1}};
    float confidence = 0;
    nx::sdk::Uuid trackId;
    int64_t timestampUs = 0;
    int classId = 0;
    std::string objectTypeId = "nx.base.Person";
    std::string subType;
    bool isStationary = false;
    float bestShotScore = 0.0F;
};

using DetectionConstPtr = std::shared_ptr<const Detection>;
using DetectionPtr = std::shared_ptr<Detection>;
using DetectionList = std::vector<DetectionPtr>;

} // namespace nx::vms_server_plugins::analytics::nx_litert_plugin
