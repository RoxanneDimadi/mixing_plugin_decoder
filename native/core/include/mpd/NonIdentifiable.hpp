#pragma once

#include "mpd/Types.hpp"

#include <string>
#include <unordered_map>
#include <unordered_set>

namespace mpd {

/** Parameters that cannot be recovered from audio (not scored as failures).
    Keep in sync with NON_IDENTIFIABLE_HINTS in plugins/pedalboard_effects.py. */
inline const std::unordered_map<std::string, std::unordered_set<std::string>>& nonIdentifiableHints()
{
    static const std::unordered_map<std::string, std::unordered_set<std::string>> hints = {
        { "reverb", { "freeze_mode", "freeze" } },
    };
    return hints;
}

inline bool isNonIdentifiable(const std::string& pluginName, const std::string& paramId)
{
    const auto& hints = nonIdentifiableHints();
    const auto it = hints.find(pluginName);
    if (it == hints.end())
        return false;
    return it->second.count(paramId) > 0;
}

inline void annotateNonIdentifiable(SongSession& session)
{
    for (auto& node : session.chain)
    {
        for (auto& param : node.parameters)
            param.nonIdentifiable = isNonIdentifiable(node.name, param.id);
    }
}

} // namespace mpd
