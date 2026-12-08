#pragma once

#include "mpd/JsonProtocol.hpp"
#include "mpd/ShellQuote.hpp"
#include "mpd/Types.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>

#if defined(_WIN32)
#define MPD_POPEN _popen
#define MPD_PCLOSE _pclose
#else
#define MPD_POPEN popen
#define MPD_PCLOSE pclose
#endif

namespace mpd {

/**
 * Bridge from the VST UI to the Python research estimator.
 * Invokes: `uv run python scripts/estimate_from_request.py --request-json <path>`
 * Must only run off the audio thread (UI / ThreadPool job).
 */
class EstimationBridge
{
public:
    explicit EstimationBridge(std::filesystem::path repoRoot,
                              std::string pythonCommand = "uv run python")
        : repoRoot_(std::move(repoRoot))
        , pythonCommand_(std::move(pythonCommand))
    {
    }

    EstimationResult run(const EstimationRequest& request) const
    {
        const auto reqPath = repoRoot_ / "outputs" / "vst_ui" / "last_request.json";
        const auto outPath = repoRoot_ / "outputs" / "vst_ui" / "last_result.json";
        std::filesystem::create_directories(reqPath.parent_path());

        {
            std::ofstream out(reqPath);
            if (!out)
            {
                EstimationResult fail;
                fail.ok = false;
                fail.error = "cannot write estimation request json";
                return fail;
            }
            out << estimationRequestToJson(request);
        }

        const auto script = repoRoot_ / "scripts" / "estimate_from_request.py";
        std::ostringstream cmd;
        cmd << pythonCommand_ << " " << shellQuote(script.string())
            << " --request-json " << shellQuote(reqPath.string())
            << " --output-json " << shellQuote(outPath.string());
#if !defined(_WIN32)
        cmd << " 2>&1";
#endif

        std::array<char, 512> buffer {};
        std::string captured;
        FILE* pipe = MPD_POPEN(cmd.str().c_str(), "r");
        if (pipe == nullptr)
        {
            EstimationResult fail;
            fail.ok = false;
            fail.error = "failed to start python estimator process";
            return fail;
        }
        while (fgets(buffer.data(), static_cast<int>(buffer.size()), pipe) != nullptr)
            captured += buffer.data();
        const int code = MPD_PCLOSE(pipe);
        if (code != 0)
        {
            EstimationResult fail;
            fail.ok = false;
            fail.error = "estimator exited with code " + std::to_string(code) + ": " + captured;
            return fail;
        }
        if (!std::filesystem::exists(outPath))
        {
            EstimationResult fail;
            fail.ok = false;
            fail.error = "estimator did not write output json";
            return fail;
        }
        std::ifstream in(outPath);
        std::stringstream ss;
        ss << in.rdbuf();
        return estimationResultFromJson(ss.str());
    }

    /** Offline/unit-test helper: apply a fake estimate without spawning Python. */
    static EstimationResult simulateRandomEstimate(const SongSession& session)
    {
        EstimationResult result;
        result.ok = true;
        result.bestLoss = 0.42;
        for (std::size_t i = 0; i < session.chain.size(); ++i)
        {
            const auto& node = session.chain[i];
            for (const auto& param : node.parameters)
            {
                ParameterEstimateRow row;
                row.parameterKey = parameterKey(i, node, param);
                row.trueNorm = normalize(param.value, param.range);
                row.estimatedNorm = clamp01(row.trueNorm * 0.9 + 0.05);
                row.absError = std::abs(row.trueNorm - row.estimatedNorm);
                row.nonIdentifiable = param.nonIdentifiable
                                      || isNonIdentifiable(node.name, param.id);
                result.rows.push_back(row);
            }
        }
        return result;
    }

private:
    std::filesystem::path repoRoot_;
    std::string pythonCommand_;
};

} // namespace mpd
