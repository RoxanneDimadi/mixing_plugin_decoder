#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>

#include "mpd/Normalize.hpp"
#include "mpd/PedalboardDefaults.hpp"

using Catch::Approx;

TEST_CASE("normalize/denormalize round-trip", "[normalize]")
{
    mpd::ParamRange range { -24.0, 24.0 };
    const double native = 6.0;
    const double unit = mpd::normalize(native, range);
    REQUIRE(unit == Approx(0.625));
    REQUIRE(mpd::denormalize(unit, range) == Approx(native));
}

TEST_CASE("flatten and apply normalized vectors", "[normalize]")
{
    auto session = mpd::makeDemoSession();
    auto flat = mpd::flattenNormalized(session);
    REQUIRE(flat.size() == mpd::parameterCount(session));
    REQUIRE(flat.size() > 0);

    for (auto& x : flat)
        x = 0.25;
    mpd::applyNormalized(session, flat);
    auto again = mpd::flattenNormalized(session);
    for (double x : again)
        REQUIRE(x == Approx(0.25));
}

TEST_CASE("applyNormalized rejects size mismatch", "[normalize]")
{
    auto session = mpd::makeDemoSession();
    REQUIRE_THROWS_AS(mpd::applyNormalized(session, { 0.1, 0.2 }), std::invalid_argument);
}
