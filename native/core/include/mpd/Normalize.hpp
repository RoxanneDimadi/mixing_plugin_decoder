#pragma once

#include "mpd/Types.hpp"

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace mpd {

inline double clamp01(double x)
{
    if (x < 0.0)
        return 0.0;
    if (x > 1.0)
        return 1.0;
    return x;
}

inline double normalize(double native, const ParamRange& range)
{
    if (range.max == range.min)
        return 0.0;
    return clamp01((native - range.min) / (range.max - range.min));
}

inline double denormalize(double unit, const ParamRange& range)
{
    const double x = clamp01(unit);
    return range.min + x * (range.max - range.min);
}

inline std::string parameterKey(std::size_t index, const PluginNode& node, const PluginParameter& param)
{
    return std::to_string(index) + ":" + node.name + ":" + param.id;
}

inline std::vector<double> flattenNormalized(const SongSession& session)
{
    std::vector<double> out;
    for (std::size_t i = 0; i < session.chain.size(); ++i)
    {
        const auto& node = session.chain[i];
        for (const auto& param : node.parameters)
            out.push_back(normalize(param.value, param.range));
    }
    return out;
}

inline void applyNormalized(SongSession& session, const std::vector<double>& unit)
{
    std::size_t idx = 0;
    for (auto& node : session.chain)
    {
        for (auto& param : node.parameters)
        {
            if (idx >= unit.size())
                throw std::invalid_argument("normalized vector shorter than parameter count");
            param.value = denormalize(unit[idx++], param.range);
        }
    }
    if (idx != unit.size())
        throw std::invalid_argument("normalized vector longer than parameter count");
}

inline std::size_t parameterCount(const SongSession& session)
{
    std::size_t n = 0;
    for (const auto& node : session.chain)
        n += node.parameters.size();
    return n;
}

} // namespace mpd
