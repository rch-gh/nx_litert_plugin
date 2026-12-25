// Copyright 2019-present Network Optix, Inc. Licensed under MPL 2.0: www.mozilla.org/MPL/2.0/

#pragma once

#include <nx/kit/ini_config.h>

namespace nx::vms_server_plugins::analytics::nx_litert_plugin {

struct Ini: public nx::kit::IniConfig
{
    Ini(): IniConfig("nx_litert_plugin.ini") { reload(); }

    NX_INI_FLAG(1, enableOutput, "");
    NX_INI_FLAG(0, verboseDetectionLog, "");
};

inline Ini& ini()
{
    static Ini ini;
    return ini;
}

} // namespace nx::vms_server_plugins::analytics::nx_litert_plugin
