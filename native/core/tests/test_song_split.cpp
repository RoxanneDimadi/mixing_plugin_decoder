#include <catch2/catch_test_macros.hpp>

#include "mpd/SongSplit.hpp"

TEST_CASE("song-based split is disjoint", "[split]")
{
    auto split = mpd::songBasedSplit({ "a", "b", "c", "d", "e" }, 0.4, 0);
    mpd::assertNoSongLeakage(split);
    REQUIRE_FALSE(split.trainSongs.empty());
    REQUIRE_FALSE(split.testSongs.empty());
    REQUIRE(split.trainSongs.size() + split.testSongs.size() == 5);
}

TEST_CASE("song-based split rejects single song", "[split]")
{
    REQUIRE_THROWS_AS(mpd::songBasedSplit({ "only" }, 0.2, 0), std::invalid_argument);
}

TEST_CASE("leakage assertion fires on overlap", "[split]")
{
    mpd::SongSplit bad { { "a", "b" }, { "b" } };
    REQUIRE_THROWS_AS(mpd::assertNoSongLeakage(bad), std::runtime_error);
}
