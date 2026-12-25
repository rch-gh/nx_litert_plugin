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
        // Common distinct carried / movable objects
        { 24, "nx.litert.Object", "Backpack" },
        { 25, "nx.litert.Object", "Umbrella" },
        { 26, "nx.litert.Object", "Handbag" },
        { 28, "nx.litert.Object", "Suitcase" },
        { 39, "nx.litert.Object", "Bottle" },
        { 56, "nx.litert.Object", "Chair" },
        { 57, "nx.litert.Object", "Couch" },
        { 58, "nx.litert.Object", "Potted Plant" },
        { 60, "nx.litert.Object", "Dining Table" },
        { 73, "nx.litert.Object", "Book" },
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
    bool isLowConfidence = false;
    bool isPredicted = false;
    bool hasLocalMotion = true;
    float bestShotScore = 0.0F;
    uint8_t domR = 0;
    uint8_t domG = 0;
    uint8_t domB = 0;
    bool hasDominantColor = false;
    std::vector<float> reidEmbedding;
};

using DetectionConstPtr = std::shared_ptr<const Detection>;
using DetectionPtr = std::shared_ptr<Detection>;
using DetectionList = std::vector<DetectionPtr>;

} // namespace nx::vms_server_plugins::analytics::nx_litert_plugin
