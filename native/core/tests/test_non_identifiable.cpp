#include <catch2/catch_test_macros.hpp>

#include "mpd/NonIdentifiable.hpp"
#include "mpd/PedalboardDefaults.hpp"

TEST_CASE("reverb freeze_mode is non-identifiable", "[noid]")
{
    REQUIRE(mpd::isNonIdentifiable("reverb", "freeze_mode"));
    REQUIRE_FALSE(mpd::isNonIdentifiable("reverb", "room_size"));
}

TEST_CASE("annotateNonIdentifiable marks pedalboard defaults", "[noid]")
{
    auto node = mpd::makePedalboardNode("reverb");
    mpd::SongSession session;
    session.chain.push_back(node);
    mpd::annotateNonIdentifiable(session);
    bool found = false;
    for (const auto& p : session.chain[0].parameters)
    {
        if (p.id == "freeze_mode")
        {
            REQUIRE(p.nonIdentifiable);
            found = true;
        }
    }
    REQUIRE(found);
}
