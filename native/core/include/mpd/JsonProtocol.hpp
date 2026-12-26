#pragma once

#include "mpd/Normalize.hpp"
#include "mpd/NonIdentifiable.hpp"
#include "mpd/Types.hpp"

#include <cctype>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>

namespace mpd {
namespace detail {

inline std::string escapeJson(const std::string& s)
{
    std::ostringstream o;
    for (unsigned char uc : s)
    {
        const char c = static_cast<char>(uc);
        switch (c)
        {
            case '"': o << "\\\""; break;
            case '\\': o << "\\\\"; break;
            case '\n': o << "\\n"; break;
            case '\r': o << "\\r"; break;
            case '\t': o << "\\t"; break;
            default:
                // Keep UTF-8 bytes (incl. Windows unicode paths) intact; escape controls only.
                if (uc < 0x20)
                    o << "\\u" << std::hex << std::setw(4) << std::setfill('0') << static_cast<int>(uc)
                      << std::dec;
                else
                    o << c;
        }
    }
    return o.str();
}

inline void expect(bool cond, const char* msg)
{
    if (!cond)
        throw std::runtime_error(msg);
}

/** Minimal JSON string extractor for flat/nested string values used in our protocol. */
inline std::string extractString(const std::string& json, const std::string& key)
{
    const std::string pattern = "\"" + key + "\"";
    auto pos = json.find(pattern);
    expect(pos != std::string::npos, "missing json string key");
    pos = json.find(':', pos + pattern.size());
    expect(pos != std::string::npos, "malformed json");
    pos = json.find('"', pos + 1);
    expect(pos != std::string::npos, "malformed json string");
    ++pos;
    std::string out;
    while (pos < json.size())
    {
        char c = json[pos++];
        if (c == '\\')
        {
            expect(pos < json.size(), "bad escape");
            char e = json[pos++];
            if (e == 'n')
                out.push_back('\n');
            else if (e == 'r')
                out.push_back('\r');
            else if (e == 't')
                out.push_back('\t');
            else if (e == '"')
                out.push_back('"');
            else if (e == '\\')
                out.push_back('\\');
            else if (e == 'u')
            {
                expect(pos + 4 <= json.size(), "bad unicode escape");
                unsigned code = 0;
                for (int i = 0; i < 4; ++i)
                {
                    char h = json[pos++];
                    code <<= 4;
                    if (h >= '0' && h <= '9')
                        code |= static_cast<unsigned>(h - '0');
                    else if (h >= 'a' && h <= 'f')
                        code |= static_cast<unsigned>(h - 'a' + 10);
                    else if (h >= 'A' && h <= 'F')
                        code |= static_cast<unsigned>(h - 'A' + 10);
                    else
                        expect(false, "bad unicode escape digit");
                }
                if (code < 0x80)
                    out.push_back(static_cast<char>(code));
                else if (code < 0x800)
                {
                    out.push_back(static_cast<char>(0xC0 | (code >> 6)));
                    out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
                }
                else
                {
                    out.push_back(static_cast<char>(0xE0 | (code >> 12)));
                    out.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
                    out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
                }
            }
            else
                out.push_back(e);
        }
        else if (c == '"')
            break;
        else
            out.push_back(c);
    }
    return out;
}

inline double extractNumber(const std::string& json, const std::string& key)
{
    const std::string pattern = "\"" + key + "\"";
    auto pos = json.find(pattern);
    expect(pos != std::string::npos, "missing json number key");
    pos = json.find(':', pos + pattern.size());
    expect(pos != std::string::npos, "malformed json");
    ++pos;
    while (pos < json.size() && (json[pos] == ' ' || json[pos] == '\t'))
        ++pos;
    std::size_t end = pos;
    while (end < json.size() && (std::isdigit(static_cast<unsigned char>(json[end])) || json[end] == '-'
                                 || json[end] == '+' || json[end] == '.' || json[end] == 'e'
                                 || json[end] == 'E'))
        ++end;
    return std::stod(json.substr(pos, end - pos));
}

inline bool extractBool(const std::string& json, const std::string& key, bool defaultValue = false)
{
    const std::string pattern = "\"" + key + "\"";
    auto pos = json.find(pattern);
    if (pos == std::string::npos)
        return defaultValue;
    pos = json.find(':', pos + pattern.size());
    if (pos == std::string::npos)
        return defaultValue;
    auto truePos = json.find("true", pos);
    auto falsePos = json.find("false", pos);
    if (truePos != std::string::npos && (falsePos == std::string::npos || truePos < falsePos))
        return true;
    if (falsePos != std::string::npos)
        return false;
    return defaultValue;
}

} // namespace detail

/** Parse EstimationRequest JSON produced by estimationRequestToJson (plugin state blob). */
inline EstimationRequest estimationRequestFromJson(const std::string& json)
{
    if (json.empty() || json.find('{') == std::string::npos)
        throw std::runtime_error("malformed estimation request json");

    EstimationRequest req;
    try
    {
        if (json.find("\"optimizer\"") != std::string::npos)
            req.optimizer = detail::extractString(json, "optimizer");
        if (json.find("\"embedding\"") != std::string::npos)
            req.embedding = detail::extractString(json, "embedding");
        if (json.find("\"budget\"") != std::string::npos)
            req.budget = static_cast<int>(detail::extractNumber(json, "budget"));
        if (json.find("\"song_id\"") != std::string::npos)
            req.session.songId = detail::extractString(json, "song_id");
        if (json.find("\"dry_wav\"") != std::string::npos)
            req.session.dryWavPath = detail::extractString(json, "dry_wav");
        if (json.find("\"target_wav\"") != std::string::npos)
            req.session.targetWavPath = detail::extractString(json, "target_wav");
        if (json.find("\"sample_rate\"") != std::string::npos)
            req.session.sampleRate = static_cast<int>(detail::extractNumber(json, "sample_rate"));
    }
    catch (const std::exception& ex)
    {
        throw std::runtime_error(std::string("malformed estimation request json: ") + ex.what());
    }

    // Parse chain nodes by scanning name/source objects inside "parameters" siblings.
    std::size_t chainPos = json.find("\"chain\"");
    if (chainPos == std::string::npos)
        return req;
    chainPos = json.find('[', chainPos);
    if (chainPos == std::string::npos)
        throw std::runtime_error("malformed estimation request json: missing chain array");

    std::size_t pos = chainPos + 1;
    while (pos < json.size())
    {
        auto namePos = json.find("\"name\"", pos);
        if (namePos == std::string::npos)
            break;
        auto nodeStart = json.rfind('{', namePos);
        if (nodeStart == std::string::npos || nodeStart < chainPos)
            break;

        // Find matching closing brace for this node (depth count).
        int depth = 0;
        std::size_t nodeEnd = nodeStart;
        for (; nodeEnd < json.size(); ++nodeEnd)
        {
            if (json[nodeEnd] == '{')
                ++depth;
            else if (json[nodeEnd] == '}')
            {
                --depth;
                if (depth == 0)
                    break;
            }
        }
        if (depth != 0)
            throw std::runtime_error("malformed estimation request json: unclosed chain node");

        const std::string nodeJson = json.substr(nodeStart, nodeEnd - nodeStart + 1);
        PluginNode node;
        node.name = detail::extractString(nodeJson, "name");
        if (nodeJson.find("\"source\"") != std::string::npos)
            node.source = pluginSourceFromString(detail::extractString(nodeJson, "source"));
        if (nodeJson.find("\"vst3_path\"") != std::string::npos)
            node.vst3Path = detail::extractString(nodeJson, "vst3_path");

        std::size_t ppos = 0;
        while (true)
        {
            auto idPos = nodeJson.find("\"id\"", ppos);
            if (idPos == std::string::npos)
                break;
            auto pStart = nodeJson.rfind('{', idPos);
            auto pEnd = nodeJson.find('}', idPos);
            if (pStart == std::string::npos || pEnd == std::string::npos)
                break;
            const std::string pObj = nodeJson.substr(pStart, pEnd - pStart + 1);
            // Skip node-level keys accidentally matched; parameter objects have min/max.
            if (pObj.find("\"min\"") == std::string::npos)
            {
                ppos = pEnd + 1;
                continue;
            }
            PluginParameter param;
            param.id = detail::extractString(pObj, "id");
            if (pObj.find("\"display_name\"") != std::string::npos)
                param.displayName = detail::extractString(pObj, "display_name");
            param.range.min = detail::extractNumber(pObj, "min");
            param.range.max = detail::extractNumber(pObj, "max");
            if (pObj.find("\"value\"") != std::string::npos)
                param.value = detail::extractNumber(pObj, "value");
            param.nonIdentifiable = detail::extractBool(pObj, "non_identifiable", false);
            node.parameters.push_back(param);
            ppos = pEnd + 1;
        }

        req.session.chain.push_back(node);
        pos = nodeEnd + 1;
    }

    annotateNonIdentifiable(req.session);
    return req;
}

inline std::string estimationRequestToJson(const EstimationRequest& req)
{
    annotateNonIdentifiable(const_cast<SongSession&>(req.session));
    std::ostringstream o;
    o << std::setprecision(17);
    o << "{";
    o << "\"optimizer\":\"" << detail::escapeJson(req.optimizer) << "\",";
    o << "\"budget\":" << req.budget << ",";
    o << "\"embedding\":\"" << detail::escapeJson(req.embedding) << "\",";
    o << "\"session\":{";
    o << "\"song_id\":\"" << detail::escapeJson(req.session.songId) << "\",";
    o << "\"dry_wav\":\"" << detail::escapeJson(req.session.dryWavPath) << "\",";
    o << "\"target_wav\":\"" << detail::escapeJson(req.session.targetWavPath) << "\",";
    o << "\"sample_rate\":" << req.session.sampleRate << ",";
    o << "\"chain\":[";
    for (std::size_t i = 0; i < req.session.chain.size(); ++i)
    {
        const auto& node = req.session.chain[i];
        if (i)
            o << ",";
        o << "{";
        o << "\"name\":\"" << detail::escapeJson(node.name) << "\",";
        o << "\"source\":\"" << toString(node.source) << "\",";
        o << "\"vst3_path\":\"" << detail::escapeJson(node.vst3Path) << "\",";
        o << "\"parameters\":[";
        for (std::size_t j = 0; j < node.parameters.size(); ++j)
        {
            const auto& p = node.parameters[j];
            if (j)
                o << ",";
            o << "{";
            o << "\"id\":\"" << detail::escapeJson(p.id) << "\",";
            o << "\"display_name\":\"" << detail::escapeJson(p.displayName) << "\",";
            o << "\"min\":" << p.range.min << ",";
            o << "\"max\":" << p.range.max << ",";
            o << "\"value\":" << p.value << ",";
            o << "\"non_identifiable\":" << (p.nonIdentifiable ? "true" : "false");
            o << "}";
        }
        o << "]}";
    }
    o << "]}}";
    return o.str();
}

/** Parse a compact estimation result produced by the Python bridge. */
inline EstimationResult estimationResultFromJson(const std::string& json)
{
    EstimationResult result;
    result.ok = detail::extractBool(json, "ok", false);
    if (json.find("\"error\"") != std::string::npos)
    {
        try
        {
            result.error = detail::extractString(json, "error");
        }
        catch (...)
        {
            result.error.clear();
        }
    }
    if (json.find("\"best_loss\"") != std::string::npos)
        result.bestLoss = detail::extractNumber(json, "best_loss");

    if (json.find("\"summary\"") != std::string::npos)
        result.summary = detail::extractString(json, "summary");

    // Pull rows by scanning for parameter objects.
    std::size_t pos = 0;
    while (true)
    {
        auto keyPos = json.find("\"parameter\"", pos);
        if (keyPos == std::string::npos)
            break;
        ParameterEstimateRow row;
        // Restrict search window to this object roughly.
        auto objStart = json.rfind('{', keyPos);
        auto objEnd = json.find('}', keyPos);
        if (objStart == std::string::npos || objEnd == std::string::npos)
            break;
        const std::string obj = json.substr(objStart, objEnd - objStart + 1);
        row.parameterKey = detail::extractString(obj, "parameter");
        if (obj.find("\"true_norm\"") != std::string::npos)
            row.trueNorm = detail::extractNumber(obj, "true_norm");
        if (obj.find("\"estimated_norm\"") != std::string::npos)
            row.estimatedNorm = detail::extractNumber(obj, "estimated_norm");
        if (obj.find("\"abs_error\"") != std::string::npos)
            row.absError = detail::extractNumber(obj, "abs_error");
        row.nonIdentifiable = detail::extractBool(obj, "non_identifiable", false);
        row.hasReference = detail::extractBool(obj, "has_reference", true);
        if (obj.find("\"label\"") != std::string::npos)
            row.label = detail::extractString(obj, "label");
        if (obj.find("\"display\"") != std::string::npos)
            row.display = detail::extractString(obj, "display");
        result.rows.push_back(row);
        pos = objEnd + 1;
    }
    return result;
}

inline std::string estimationResultToJson(const EstimationResult& result)
{
    std::ostringstream o;
    o << std::setprecision(17);
    o << "{\"ok\":" << (result.ok ? "true" : "false") << ",";
    o << "\"error\":\"" << detail::escapeJson(result.error) << "\",";
    o << "\"summary\":\"" << detail::escapeJson(result.summary) << "\",";
    o << "\"best_loss\":" << result.bestLoss << ",";
    o << "\"rows\":[";
    for (std::size_t i = 0; i < result.rows.size(); ++i)
    {
        const auto& row = result.rows[i];
        if (i)
            o << ",";
        o << "{";
        o << "\"parameter\":\"" << detail::escapeJson(row.parameterKey) << "\",";
        o << "\"true_norm\":" << row.trueNorm << ",";
        o << "\"estimated_norm\":" << row.estimatedNorm << ",";
        o << "\"abs_error\":" << row.absError << ",";
        o << "\"has_reference\":" << (row.hasReference ? "true" : "false") << ",";
        o << "\"label\":\"" << detail::escapeJson(row.label) << "\",";
        o << "\"display\":\"" << detail::escapeJson(row.display) << "\",";
        o << "\"non_identifiable\":" << (row.nonIdentifiable ? "true" : "false");
        o << "}";
    }
    o << "]}";
    return o.str();
}

} // namespace mpd
