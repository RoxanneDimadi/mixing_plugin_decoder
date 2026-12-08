#include <catch2/catch_test_macros.hpp>

#include "mpd/ShellQuote.hpp"

TEST_CASE("shellQuote wraps paths with spaces", "[shell]")
{
    const auto quoted = mpd::shellQuote("C:\\Program Files\\Mixing Plugin Decoder\\x.exe");
#if defined(_WIN32)
    REQUIRE(quoted.front() == '"');
    REQUIRE(quoted.back() == '"');
    REQUIRE(quoted.find("Program Files") != std::string::npos);
#else
    REQUIRE(quoted.front() == '\'');
    REQUIRE(quoted.back() == '\'');
#endif
}

TEST_CASE("shellQuote escapes embedded quotes", "[shell]")
{
#if defined(_WIN32)
    REQUIRE(mpd::shellQuote("a\"b") == "\"a\"\"b\"");
#else
    REQUIRE(mpd::shellQuote("a'b") == "'a'\\''b'");
#endif
}
