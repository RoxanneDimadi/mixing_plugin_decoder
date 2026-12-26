#include <catch2/catch_test_macros.hpp>

#include "mpd/EnvPaths.hpp"

#include <cstdlib>
#include <fstream>

#if defined(_WIN32)
#define SETENV(k, v) _putenv_s(k, v)
#define UNSETENV(k) _putenv_s(k, "")
#else
#define SETENV(k, v) setenv(k, v, 1)
#define UNSETENV(k) unsetenv(k)
#endif

TEST_CASE("env var names are stable", "[env]")
{
    REQUIRE(std::string(mpd::kWavesVst3Env) == "WAVES_VST3_PATH");
    REQUIRE(std::string(mpd::kFabFilterVst3Env) == "FABFILTER_VST3_PATH");
    REQUIRE(std::string(mpd::kRepoRootEnv) == "MPD_REPO_ROOT");
}

TEST_CASE("resolveVendorVst3 reads Waves path", "[env]")
{
    const auto path = std::filesystem::temp_directory_path() / "fake_waves.vst3";
    {
        std::ofstream out(path);
        out << "x";
    }
    SETENV(mpd::kWavesVst3Env, path.string().c_str());
    auto resolved = mpd::resolveVendorVst3("waves");
    REQUIRE(resolved.ok);
    REQUIRE(resolved.path == path);
    UNSETENV(mpd::kWavesVst3Env);
    std::filesystem::remove(path);
}

TEST_CASE("resolveVendorVst3 fails when unset", "[env]")
{
    UNSETENV(mpd::kFabFilterVst3Env);
    auto resolved = mpd::resolveVendorVst3("fabfilter");
    REQUIRE_FALSE(resolved.ok);
    REQUIRE(resolved.error.find("FABFILTER_VST3_PATH") != std::string::npos);
}

TEST_CASE("resolveVendorVst3 fails for waves when unset", "[env]")
{
    UNSETENV(mpd::kWavesVst3Env);
    auto resolved = mpd::resolveVendorVst3("waves");
    REQUIRE_FALSE(resolved.ok);
    REQUIRE(resolved.error.find("WAVES_VST3_PATH") != std::string::npos);
}

TEST_CASE("resolveVendorVst3 rejects unknown vendor", "[env]")
{
    auto resolved = mpd::resolveVendorVst3("serum");
    REQUIRE_FALSE(resolved.ok);
    REQUIRE(resolved.error.find("unknown vendor") != std::string::npos);
}

TEST_CASE("resolveVendorVst3 fails when path missing on disk", "[env]")
{
    const auto missing = (std::filesystem::temp_directory_path() / "mpd_missing_fabfilter.vst3").string();
    SETENV(mpd::kFabFilterVst3Env, missing.c_str());
    auto resolved = mpd::resolveVendorVst3("fabfilter");
    REQUIRE_FALSE(resolved.ok);
    REQUIRE(resolved.error.find("does not exist") != std::string::npos);
    UNSETENV(mpd::kFabFilterVst3Env);
}

TEST_CASE("dataRoot and checkpointRoot fall back when unset", "[env]")
{
    UNSETENV(mpd::kDataRootEnv);
    UNSETENV(mpd::kCheckpointRootEnv);
    REQUIRE(mpd::dataRoot() == "data");
    REQUIRE(mpd::checkpointRoot() == "checkpoints");
}
