#include <catch2/catch_test_macros.hpp>

#include "mpd/WavHeader.hpp"

#include <filesystem>

TEST_CASE("write and probe silent wav", "[wav]")
{
    const auto path = std::filesystem::temp_directory_path() / "mpd_test_silent.wav";
    mpd::writeSilentWav(path, 44100, 441);
    auto info = mpd::probeWav(path);
    REQUIRE(info.ok);
    REQUIRE(info.sampleRate == 44100);
    REQUIRE(info.channels == 1);
    REQUIRE(info.bitsPerSample == 16);
    REQUIRE(info.dataBytes == 441 * 2);
    std::filesystem::remove(path);
}

TEST_CASE("probe rejects missing file", "[wav]")
{
    auto info = mpd::probeWav("/definitely/missing/mpd_test.wav");
    REQUIRE_FALSE(info.ok);
    REQUIRE_FALSE(info.error.empty());
}
