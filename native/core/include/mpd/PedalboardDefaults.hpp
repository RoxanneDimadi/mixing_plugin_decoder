#pragma once

#include "mpd/NonIdentifiable.hpp"
#include "mpd/Types.hpp"

namespace mpd {

inline PluginNode makePedalboardNode(const std::string& name)
{
    PluginNode node;
    node.name = name;
    node.source = PluginSource::Pedalboard;

    auto add = [&](const std::string& id, const std::string& label, double lo, double hi, double value)
    {
        PluginParameter p;
        p.id = id;
        p.displayName = label;
        p.range = { lo, hi };
        p.value = value;
        p.nonIdentifiable = isNonIdentifiable(name, id);
        node.parameters.push_back(p);
    };

    if (name == "gain")
    {
        add("gain_db", "Gain", -24.0, 24.0, 0.0);
    }
    else if (name == "compressor")
    {
        add("threshold_db", "Threshold", -40.0, 0.0, -12.0);
        add("ratio", "Ratio", 1.0, 20.0, 4.0);
        add("attack_ms", "Attack", 0.1, 100.0, 10.0);
        add("release_ms", "Release", 10.0, 500.0, 100.0);
    }
    else if (name == "reverb")
    {
        add("room_size", "Room Size", 0.0, 1.0, 0.5);
        add("damping", "Damping", 0.0, 1.0, 0.5);
        add("wet_level", "Wet", 0.0, 1.0, 0.33);
        add("dry_level", "Dry", 0.0, 1.0, 0.4);
        add("width", "Width", 0.0, 1.0, 1.0);
        add("freeze_mode", "Freeze", 0.0, 1.0, 0.0);
    }
    else if (name == "distortion")
    {
        add("drive_db", "Drive", 0.0, 40.0, 12.0);
    }
    else if (name == "delay")
    {
        add("delay_seconds", "Delay", 0.0, 1.0, 0.25);
        add("feedback", "Feedback", 0.0, 0.95, 0.2);
        add("mix", "Mix", 0.0, 1.0, 0.3);
    }
    else if (name == "peak_eq")
    {
        add("cutoff_frequency_hz", "Freq", 80.0, 12000.0, 1000.0);
        add("gain_db", "Gain", -12.0, 12.0, 0.0);
        add("q", "Q", 0.1, 10.0, 1.0);
    }
    else
    {
        add("amount", "Amount", 0.0, 1.0, 0.5);
    }
    return node;
}

inline SongSession makeDemoSession()
{
    SongSession session;
    session.songId = "demo";
    session.sampleRate = 44100;
    session.chain.push_back(makePedalboardNode("compressor"));
    session.chain.push_back(makePedalboardNode("reverb"));
    annotateNonIdentifiable(session);
    return session;
}

} // namespace mpd
