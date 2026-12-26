#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace mpd {

enum class PluginSource { Pedalboard, Waves, FabFilter, Unknown };

inline const char* toString(PluginSource source)
{
    switch (source)
    {
        case PluginSource::Pedalboard: return "pedalboard";
        case PluginSource::Waves: return "waves";
        case PluginSource::FabFilter: return "fabfilter";
        case PluginSource::Unknown: return "unknown";
    }
    return "unknown";
}

inline PluginSource pluginSourceFromString(const std::string& value)
{
    if (value == "pedalboard")
        return PluginSource::Pedalboard;
    if (value == "waves" || value == "wave")
        return PluginSource::Waves;
    if (value == "fabfilter" || value == "fab")
        return PluginSource::FabFilter;
    return PluginSource::Unknown;
}

struct ParamRange
{
    double min = 0.0;
    double max = 1.0;
};

struct PluginParameter
{
    std::string id;
    std::string displayName;
    ParamRange range;
    double value = 0.0;          // native units
    double estimatedValue = 0.0; // native units after estimation
    bool hasEstimate = false;
    bool nonIdentifiable = false;
};

struct PluginNode
{
    std::string name;
    PluginSource source = PluginSource::Pedalboard;
    std::string vst3Path; // absolute path when source is Waves/FabFilter
    std::vector<PluginParameter> parameters;
};

struct SongSession
{
    std::string songId;
    std::string dryWavPath;
    std::string targetWavPath;
    std::vector<PluginNode> chain;
    int sampleRate = 44100;
};

struct EstimationRequest
{
    SongSession session;
    std::string optimizer = "cmaes"; // cmaes | optuna | random
    int budget = 800;
    std::string embedding = "mel_stats";
};

struct ParameterEstimateRow
{
    std::string parameterKey; // index:name:param
    double trueNorm = 0.0;
    double estimatedNorm = 0.0;
    double absError = 0.0;
    bool nonIdentifiable = false;
    bool hasReference = true; // false when the chain was detected, so no knob exists yet
    std::string label;        // "Compressor: ratio"; empty from older bridges
    std::string display;      // estimate with its unit, "4.0:1"
};

struct EstimationResult
{
    bool ok = false;
    std::string error;
    std::string summary; // which effects were detected; empty for a chosen chain
    double bestLoss = 0.0;
    std::vector<ParameterEstimateRow> rows;
};

} // namespace mpd
