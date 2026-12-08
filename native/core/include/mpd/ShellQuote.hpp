#pragma once

#include <string>

namespace mpd {

/** Quote a filesystem path for a POSIX / cmd-style shell invocation. */
inline std::string shellQuote(const std::string& path)
{
#if defined(_WIN32)
    // Windows cmd-style double quotes; escape embedded quotes by doubling.
    std::string out = "\"";
    for (char c : path)
    {
        if (c == '"')
            out += "\"\"";
        else
            out.push_back(c);
    }
    out.push_back('"');
    return out;
#else
    std::string out = "'";
    for (char c : path)
    {
        if (c == '\'')
            out += "'\\''";
        else
            out.push_back(c);
    }
    out.push_back('\'');
    return out;
#endif
}

} // namespace mpd
