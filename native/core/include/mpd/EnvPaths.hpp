#pragma once

#include <cstdlib>
#include <filesystem>
#include <optional>
#include <string>

namespace mpd {

inline constexpr const char* kWavesVst3Env = "WAVES_VST3_PATH";
inline constexpr const char* kFabFilterVst3Env = "FABFILTER_VST3_PATH";
inline constexpr const char* kDataRootEnv = "MPD_DATA_ROOT";
inline constexpr const char* kCheckpointRootEnv = "MPD_CHECKPOINT_ROOT";
inline constexpr const char* kRepoRootEnv = "MPD_REPO_ROOT";

inline std::optional<std::filesystem::path> getenvPath(const char* name)
{
#if defined(_MSC_VER)
    char* raw = nullptr;
    size_t len = 0;
    if (_dupenv_s(&raw, &len, name) != 0 || raw == nullptr || raw[0] == '\0')
    {
        std::free(raw);
        return std::nullopt;
    }
    std::filesystem::path path(raw);
    std::free(raw);
    return path;
#else
    const char* raw = std::getenv(name);
    if (raw == nullptr || raw[0] == '\0')
        return std::nullopt;
    return std::filesystem::path(raw);
#endif
}

inline std::optional<std::filesystem::path> wavesVst3Path()
{
    return getenvPath(kWavesVst3Env);
}

inline std::optional<std::filesystem::path> fabFilterVst3Path()
{
    return getenvPath(kFabFilterVst3Env);
}

inline std::filesystem::path dataRoot(const std::filesystem::path& fallback = "data")
{
    if (auto p = getenvPath(kDataRootEnv))
        return *p;
    return fallback;
}

inline std::filesystem::path checkpointRoot(const std::filesystem::path& fallback = "checkpoints")
{
    if (auto p = getenvPath(kCheckpointRootEnv))
        return *p;
    return fallback;
}

/** Absolute path to the checkout that contains scripts/estimate_from_request.py. */
inline std::optional<std::filesystem::path> repoRootFromEnv()
{
    return getenvPath(kRepoRootEnv);
}

struct Vst3Resolution
{
    bool ok = false;
    std::filesystem::path path;
    std::string error;
};

inline Vst3Resolution resolveVendorVst3(const std::string& vendor)
{
    Vst3Resolution out;
    std::optional<std::filesystem::path> maybe;
    std::string envName;
    if (vendor == "waves" || vendor == "wave")
    {
        maybe = wavesVst3Path();
        envName = kWavesVst3Env;
    }
    else if (vendor == "fabfilter" || vendor == "fab")
    {
        maybe = fabFilterVst3Path();
        envName = kFabFilterVst3Env;
    }
    else
    {
        out.error = "unknown vendor; use waves or fabfilter";
        return out;
    }

    if (!maybe)
    {
        out.error = envName + " is not set (create local .env; see docs/SETUP.md)";
        return out;
    }
    if (!std::filesystem::exists(*maybe))
    {
        out.error = "VST3 path does not exist: " + maybe->string();
        return out;
    }
    out.ok = true;
    out.path = *maybe;
    return out;
}

} // namespace mpd
