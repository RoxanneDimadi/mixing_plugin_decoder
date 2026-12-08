#include <catch2/catch_test_macros.hpp>

#include "mpd/Normalize.hpp"
#include "mpd/PedalboardDefaults.hpp"
#include "mpd/PluginState.hpp"

TEST_CASE("plugin state blob round-trips without juce", "[state]")
{
    mpd::EstimationRequest req;
    req.session = mpd::makeDemoSession();
    req.session.dryWavPath = "C:\\Audio\\dry.wav";
    req.session.targetWavPath = "/tmp/target.wav";
    req.optimizer = "cmaes";
    req.budget = 48;
    req.embedding = "mel_stats";

    REQUIRE(mpd::pluginStateRoundTrips(req));

    const auto blob = mpd::serializePluginState(req);
    const auto restored = mpd::deserializePluginState(blob.data(), static_cast<int>(blob.size()));
    REQUIRE(restored.session.chain.size() == req.session.chain.size());
    REQUIRE(restored.session.chain[0].parameters.size() == req.session.chain[0].parameters.size());
    REQUIRE(restored.session.dryWavPath == req.session.dryWavPath);
}

TEST_CASE("deserializePluginState rejects empty buffer", "[state]")
{
    REQUIRE_THROWS_AS(mpd::deserializePluginState(nullptr, 0), std::invalid_argument);
}

TEST_CASE("param count mismatch throws from applyNormalized", "[state]")
{
    auto session = mpd::makeDemoSession();
    const auto n = mpd::parameterCount(session);
    std::vector<double> tooShort(n > 0 ? n - 1 : 0, 0.5);
    std::vector<double> tooLong(n + 2, 0.5);
    if (n > 0)
        REQUIRE_THROWS_AS(mpd::applyNormalized(session, tooShort), std::invalid_argument);
    REQUIRE_THROWS_AS(mpd::applyNormalized(session, tooLong), std::invalid_argument);

    std::vector<double> exact(n, 0.25);
    REQUIRE_NOTHROW(mpd::applyNormalized(session, exact));
}
