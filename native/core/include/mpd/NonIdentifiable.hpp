#pragma once

#include "mpd/Types.hpp"

#include <string>
#include <unordered_map>
#include <unordered_set>

namespace mpd {

/** Parameters that often cannot be recovered from audio alone (not scored as failures). */
inline const std::unordered_map<std::string, std::unordered_set<std::string>>& nonIdentifiableHints()
{
    static const std::unordered_map<std::string, std::unordered_set<std::string>> hints = {
        { "reverb", { "freeze_mode", "freeze", "width", "damping" } },
        { "delay", { "feedback" } },
        { "compressor", { "attack_ms", "release_ms" } },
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
