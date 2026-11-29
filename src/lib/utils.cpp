// Copyright 2019-present Network Optix, Inc. Licensed under MPL 2.0: www.mozilla.org/MPL/2.0/

#include "utils.h"

#include <algorithm>
#include <cctype>

namespace nx::vms_server_plugins::analytics::nx_litert_plugin {

bool toBool(std::string str)
{
    std::transform(str.begin(), str.end(), str.begin(), ::tolower);
    return str == "true" || str == "1";
}

} // namespace nx::vms_server_plugins::analytics::nx_litert_plugin
