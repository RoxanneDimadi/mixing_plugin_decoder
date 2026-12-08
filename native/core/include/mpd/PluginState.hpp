#pragma once

/**
 * Host-agnostic plugin state blob helpers.
 * The JUCE processor serializes EstimationRequest JSON into getStateInformation;
 * these helpers keep that format testable without a DAW or JUCE.
 */

#include "mpd/JsonProtocol.hpp"
#include "mpd/Types.hpp"

#include <stdexcept>
#include <string>
#include <vector>

namespace mpd {

inline std::string serializePluginState(const EstimationRequest& request)
{
    return estimationRequestToJson(request);
}

inline EstimationRequest deserializePluginState(const std::string& blob)
{
    return estimationRequestFromJson(blob);
}

inline EstimationRequest deserializePluginState(const void* data, int sizeInBytes)
{
    if (data == nullptr || sizeInBytes <= 0)
        throw std::invalid_argument("empty plugin state");
    const auto* bytes = static_cast<const char*>(data);
    return estimationRequestFromJson(std::string(bytes, bytes + sizeInBytes));
}

inline bool pluginStateRoundTrips(const EstimationRequest& request)
{
    const auto blob = serializePluginState(request);
    const auto restored = deserializePluginState(blob);
    return restored.optimizer == request.optimizer
           && restored.budget == request.budget
           && restored.embedding == request.embedding
           && restored.session.songId == request.session.songId
           && restored.session.dryWavPath == request.session.dryWavPath
           && restored.session.targetWavPath == request.session.targetWavPath
           && restored.session.sampleRate == request.session.sampleRate
           && restored.session.chain.size() == request.session.chain.size();
}

} // namespace mpd
