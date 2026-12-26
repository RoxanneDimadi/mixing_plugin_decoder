#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>

#include "mpd/EstimationBridge.hpp"
#include "mpd/JsonProtocol.hpp"
#include "mpd/PedalboardDefaults.hpp"

using Catch::Approx;

TEST_CASE("estimation request json contains chain and env-facing fields", "[json]")
{
    mpd::EstimationRequest req;
    req.session = mpd::makeDemoSession();
    req.session.dryWavPath = "C:/tmp/dry.wav";
    req.session.targetWavPath = "/tmp/target.wav";
    req.optimizer = "cmaes";
    req.budget = 32;

    const auto json = mpd::estimationRequestToJson(req);
    REQUIRE(json.find("\"optimizer\":\"cmaes\"") != std::string::npos);
    REQUIRE(json.find("compressor") != std::string::npos);
    REQUIRE(json.find("freeze_mode") != std::string::npos);
    REQUIRE(json.find("non_identifiable\":true") != std::string::npos);
    REQUIRE(json.find("dry.wav") != std::string::npos);
}

TEST_CASE("estimation result round-trip", "[json]")
{
    mpd::EstimationResult in;
    in.ok = true;
    in.bestLoss = 0.123;
    in.rows.push_back({ "0:gain:gain_db", 0.5, 0.4, 0.1, false });
    in.rows.push_back({ "1:reverb:freeze_mode", 0.0, 1.0, 1.0, true });

    const auto json = mpd::estimationResultToJson(in);
    const auto out = mpd::estimationResultFromJson(json);
    REQUIRE(out.ok);
    REQUIRE(out.bestLoss == Approx(0.123));
    REQUIRE(out.rows.size() == 2);
    REQUIRE(out.rows[0].parameterKey == "0:gain:gain_db");
    REQUIRE(out.rows[0].absError == Approx(0.1));
    REQUIRE(out.rows[1].nonIdentifiable);
}

TEST_CASE("detected effects carry labels and no knob reference", "[json]")
{
    const auto out = mpd::estimationResultFromJson(
        R"({"ok": true, "error": "", "best_loss": 0.2, "summary": "Found: EQ bell",
            "rows": [{"parameter": "0:peak_eq:gain_db", "estimated_norm": 0.75,
                      "non_identifiable": false, "has_reference": false,
                      "label": "EQ bell: gain", "display": "+6.0 dB"}]})");
    REQUIRE(out.summary == "Found: EQ bell");
    REQUIRE(out.rows.size() == 1);
    REQUIRE_FALSE(out.rows[0].hasReference);
    REQUIRE(out.rows[0].label == "EQ bell: gain");
    REQUIRE(out.rows[0].display == "+6.0 dB");

    const auto again = mpd::estimationResultFromJson(mpd::estimationResultToJson(out));
    REQUIRE(again.summary == out.summary);
    REQUIRE(again.rows[0].display == out.rows[0].display);
    REQUIRE_FALSE(again.rows[0].hasReference);
}

TEST_CASE("an empty chain survives the round trip", "[json]")
{
    mpd::EstimationRequest req; // no chain: the bridge detects the effects
    const auto json = mpd::estimationRequestToJson(req);
    REQUIRE(json.find("\"chain\":[]") != std::string::npos);
    REQUIRE(mpd::estimationRequestFromJson(json).session.chain.empty());
}

TEST_CASE("estimation request round-trip preserves windows path escaping", "[json]")
{
    mpd::EstimationRequest req;
    req.session.songId = "song-1";
    req.session.sampleRate = 48000;
    req.session.dryWavPath = "C:\\Users\\Test User\\Documents\\dry song.wav";
    req.session.targetWavPath = "D:\\Projects\\mix\\target.wav";
    req.optimizer = "random";
    req.budget = 16;
    req.session.chain.push_back(mpd::makePedalboardNode("gain"));

    const auto json = mpd::estimationRequestToJson(req);
    REQUIRE(json.find("\\\\") != std::string::npos); // backslashes escaped
    const auto restored = mpd::estimationRequestFromJson(json);
    REQUIRE(restored.session.dryWavPath == req.session.dryWavPath);
    REQUIRE(restored.session.targetWavPath == req.session.targetWavPath);
    REQUIRE(restored.session.chain.size() == 1);
    REQUIRE(restored.session.chain[0].name == "gain");
    REQUIRE(restored.budget == 16);
}

TEST_CASE("estimation request json keeps utf-8 unicode path bytes", "[json]")
{
    mpd::EstimationRequest req;
    req.session = mpd::makeDemoSession();
    // UTF-8: José / 音楽
    req.session.dryWavPath = std::string("C:\\Users\\Jos") + "\xc3\xa9" + "\\Music\\" + "\xe9\x9f\xb3\xe6\xa5\xbd"
                             + "\\dry.wav";
    const auto json = mpd::estimationRequestToJson(req);
    REQUIRE(json.find("\xc3\xa9") != std::string::npos);
    REQUIRE(json.find("\xe9\x9f\xb3\xe6\xa5\xbd") != std::string::npos);
    const auto restored = mpd::estimationRequestFromJson(json);
    REQUIRE(restored.session.dryWavPath == req.session.dryWavPath);
}

TEST_CASE("malformed estimation request json throws", "[json]")
{
    REQUIRE_THROWS_AS(mpd::estimationRequestFromJson(""), std::runtime_error);
    REQUIRE_THROWS_AS(mpd::estimationRequestFromJson("not-json"), std::runtime_error);
    REQUIRE_THROWS_AS(mpd::estimationRequestFromJson("{\"optimizer\":"), std::runtime_error);
}

TEST_CASE("malformed estimation result stays parseable without crash", "[json]")
{
    auto result = mpd::estimationResultFromJson("{}");
    REQUIRE_FALSE(result.ok);
    REQUIRE(result.rows.empty());

    result = mpd::estimationResultFromJson("{\"ok\":false,\"error\":\"boom\",\"rows\":[]}");
    REQUIRE_FALSE(result.ok);
    REQUIRE(result.error == "boom");
}

TEST_CASE("empty chain serializes and simulates cleanly", "[json]")
{
    mpd::EstimationRequest req;
    req.session.songId = "empty";
    req.session.chain.clear();
    const auto json = mpd::estimationRequestToJson(req);
    REQUIRE(json.find("\"chain\":[]") != std::string::npos);
    const auto restored = mpd::estimationRequestFromJson(json);
    REQUIRE(restored.session.chain.empty());
    auto sim = mpd::EstimationBridge::simulateRandomEstimate(restored.session);
    REQUIRE(sim.ok);
    REQUIRE(sim.rows.empty());
}
