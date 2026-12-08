#include <catch2/catch_test_macros.hpp>

#include "mpd/EstimationBridge.hpp"
#include "mpd/PedalboardDefaults.hpp"

TEST_CASE("simulateRandomEstimate returns one row per parameter", "[bridge]")
{
    auto session = mpd::makeDemoSession();
    auto result = mpd::EstimationBridge::simulateRandomEstimate(session);
    REQUIRE(result.ok);
    REQUIRE(result.rows.size() == mpd::parameterCount(session));
    bool sawNonId = false;
    for (const auto& row : result.rows)
    {
        if (row.nonIdentifiable)
            sawNonId = true;
        REQUIRE(row.absError >= 0.0);
    }
    REQUIRE(sawNonId);
}

TEST_CASE("simulateRandomEstimate handles empty chain", "[bridge]")
{
    mpd::SongSession session;
    session.songId = "empty";
    auto result = mpd::EstimationBridge::simulateRandomEstimate(session);
    REQUIRE(result.ok);
    REQUIRE(result.rows.empty());
}
