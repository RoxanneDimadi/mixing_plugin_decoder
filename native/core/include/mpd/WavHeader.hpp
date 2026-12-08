#pragma once

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace mpd {

struct WavInfo
{
    int sampleRate = 0;
    int channels = 0;
    int bitsPerSample = 0;
    std::uint32_t dataBytes = 0;
    bool ok = false;
    std::string error;
};

/** Lightweight PCM WAV header probe (no libsndfile required for unit tests). */
inline WavInfo probeWav(const std::filesystem::path& path)
{
    WavInfo info;
    std::ifstream in(path, std::ios::binary);
    if (!in)
    {
        info.error = "cannot open wav: " + path.string();
        return info;
    }
    char riff[12] {};
    in.read(riff, 12);
    if (in.gcount() != 12 || std::memcmp(riff, "RIFF", 4) != 0 || std::memcmp(riff + 8, "WAVE", 4) != 0)
    {
        info.error = "not a RIFF/WAVE file";
        return info;
    }

    bool gotFmt = false;
    bool gotData = false;
    while (in && !(gotFmt && gotData))
    {
        char chunkId[4] {};
        std::uint32_t chunkSize = 0;
        in.read(chunkId, 4);
        in.read(reinterpret_cast<char*>(&chunkSize), 4);
        if (!in)
            break;
        if (std::memcmp(chunkId, "fmt ", 4) == 0)
        {
            std::vector<char> fmt(chunkSize);
            in.read(fmt.data(), chunkSize);
            if (in.gcount() != static_cast<std::streamsize>(chunkSize) || chunkSize < 16)
            {
                info.error = "bad fmt chunk";
                return info;
            }
            info.channels = *reinterpret_cast<std::uint16_t*>(fmt.data() + 2);
            info.sampleRate = *reinterpret_cast<std::uint32_t*>(fmt.data() + 4);
            info.bitsPerSample = *reinterpret_cast<std::uint16_t*>(fmt.data() + 14);
            gotFmt = true;
            if (chunkSize % 2 == 1)
                in.ignore(1);
        }
        else if (std::memcmp(chunkId, "data", 4) == 0)
        {
            info.dataBytes = chunkSize;
            gotData = true;
            in.ignore(chunkSize + (chunkSize % 2));
        }
        else
        {
            in.ignore(chunkSize + (chunkSize % 2));
        }
    }

    if (!gotFmt || !gotData)
    {
        info.error = "missing fmt/data chunk";
        return info;
    }
    info.ok = true;
    return info;
}

/** Write a tiny mono PCM16 sine-ish WAV for tests. */
inline void writeSilentWav(const std::filesystem::path& path, int sampleRate, int numSamples)
{
    const std::uint16_t channels = 1;
    const std::uint16_t bits = 16;
    const std::uint32_t dataBytes = static_cast<std::uint32_t>(numSamples * channels * (bits / 8));
    const std::uint32_t byteRate = static_cast<std::uint32_t>(sampleRate * channels * (bits / 8));
    const std::uint16_t blockAlign = static_cast<std::uint16_t>(channels * (bits / 8));
    const std::uint32_t riffSize = 36 + dataBytes;

    std::ofstream out(path, std::ios::binary);
    if (!out)
        throw std::runtime_error("cannot write wav");
    out.write("RIFF", 4);
    out.write(reinterpret_cast<const char*>(&riffSize), 4);
    out.write("WAVE", 4);
    out.write("fmt ", 4);
    std::uint32_t fmtSize = 16;
    std::uint16_t audioFormat = 1;
    out.write(reinterpret_cast<const char*>(&fmtSize), 4);
    out.write(reinterpret_cast<const char*>(&audioFormat), 2);
    out.write(reinterpret_cast<const char*>(&channels), 2);
    out.write(reinterpret_cast<const char*>(&sampleRate), 4);
    out.write(reinterpret_cast<const char*>(&byteRate), 4);
    out.write(reinterpret_cast<const char*>(&blockAlign), 2);
    out.write(reinterpret_cast<const char*>(&bits), 2);
    out.write("data", 4);
    out.write(reinterpret_cast<const char*>(&dataBytes), 4);
    std::vector<std::int16_t> zeros(static_cast<std::size_t>(numSamples), 0);
    out.write(reinterpret_cast<const char*>(zeros.data()), dataBytes);
}

} // namespace mpd
