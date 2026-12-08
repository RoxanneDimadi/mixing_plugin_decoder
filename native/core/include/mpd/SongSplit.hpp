#pragma once

#include <algorithm>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace mpd {

struct SongSplit
{
    std::vector<std::string> trainSongs;
    std::vector<std::string> testSongs;
};

/**
 * Split by song id only — never by random row. Guarantees disjoint song sets.
 */
inline SongSplit songBasedSplit(std::vector<std::string> songs, double testSize, std::uint32_t seed)
{
    if (testSize <= 0.0 || testSize >= 1.0)
        throw std::invalid_argument("testSize must be in (0,1)");
    std::sort(songs.begin(), songs.end());
    songs.erase(std::unique(songs.begin(), songs.end()), songs.end());
    if (songs.size() < 2)
        throw std::invalid_argument("need at least two songs for a song-based split");

    std::mt19937 rng(seed);
    std::shuffle(songs.begin(), songs.end(), rng);
    std::size_t nTest = static_cast<std::size_t>(std::round(songs.size() * testSize));
    nTest = std::max<std::size_t>(1, std::min(nTest, songs.size() - 1));

    SongSplit split;
    split.testSongs.assign(songs.begin(), songs.begin() + static_cast<std::ptrdiff_t>(nTest));
    split.trainSongs.assign(songs.begin() + static_cast<std::ptrdiff_t>(nTest), songs.end());
    return split;
}

inline void assertNoSongLeakage(const SongSplit& split)
{
    std::unordered_set<std::string> train(split.trainSongs.begin(), split.trainSongs.end());
    for (const auto& song : split.testSongs)
    {
        if (train.count(song))
            throw std::runtime_error("song leakage detected: " + song);
    }
}

} // namespace mpd
