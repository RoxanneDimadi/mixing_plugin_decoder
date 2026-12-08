#include "PluginProcessor.h"
#include "PluginEditor.h"

#include "mpd/EnvPaths.hpp"

namespace
{
juce::File findRepoRoot()
{
    // Prefer explicit env so an installed VST3 can still find the Python bridge.
    if (auto fromEnv = mpd::repoRootFromEnv())
    {
        juce::File envRoot(fromEnv->string());
        if (envRoot.getChildFile("pyproject.toml").existsAsFile()
            && envRoot.getChildFile("scripts").isDirectory())
            return envRoot;
    }

    auto dir = juce::File::getCurrentWorkingDirectory();
    for (int i = 0; i < 8; ++i)
    {
        if (dir.getChildFile("pyproject.toml").existsAsFile()
            && dir.getChildFile("scripts").isDirectory())
            return dir;
        dir = dir.getParentDirectory();
    }
    // Also walk from the executable location (Standalone / VST host cwd can differ).
    dir = juce::File::getSpecialLocation(juce::File::currentExecutableFile).getParentDirectory();
    for (int i = 0; i < 8; ++i)
    {
        if (dir.getChildFile("pyproject.toml").existsAsFile()
            && dir.getChildFile("scripts").isDirectory())
            return dir;
        dir = dir.getParentDirectory();
    }
    return juce::File::getCurrentWorkingDirectory();
}
} // namespace

MixingPluginDecoderProcessor::MixingPluginDecoderProcessor()
    : AudioProcessor(BusesProperties()
                         .withInput("Input", juce::AudioChannelSet::stereo(), true)
                         .withOutput("Output", juce::AudioChannelSet::stereo(), true))
{
    session_ = mpd::makeDemoSession();
    requestMeta_.optimizer = "cmaes";
    requestMeta_.budget = 64;
    requestMeta_.embedding = "mel_stats";
    repoRoot_ = findRepoRoot();
}

MixingPluginDecoderProcessor::~MixingPluginDecoderProcessor()
{
    jobPool_.removeAllJobs(true, 8000);
}

void MixingPluginDecoderProcessor::prepareToPlay(double sampleRate, int)
{
    std::lock_guard<std::mutex> lock(mutex_);
    session_.sampleRate = static_cast<int>(sampleRate);
}

bool MixingPluginDecoderProcessor::isBusesLayoutSupported(const BusesLayout& layouts) const
{
    const auto& mainOut = layouts.getMainOutputChannelSet();
    const auto& mainIn = layouts.getMainInputChannelSet();
    if (mainOut != mainIn)
        return false;
    return mainOut == juce::AudioChannelSet::mono() || mainOut == juce::AudioChannelSet::stereo();
}

void MixingPluginDecoderProcessor::processBlock(juce::AudioBuffer<float>& buffer, juce::MidiBuffer&)
{
    // Realtime-safe pass-through: no file I/O, no Python, no locks that wait on jobs.
    juce::ScopedNoDenormals noDenormals;
    juce::ignoreUnused(noDenormals);
    for (auto i = getTotalNumInputChannels(); i < getTotalNumOutputChannels(); ++i)
        buffer.clear(i, 0, buffer.getNumSamples());
}

juce::AudioProcessorEditor* MixingPluginDecoderProcessor::createEditor()
{
    return new MixingPluginDecoderEditor(*this);
}

void MixingPluginDecoderProcessor::getStateInformation(juce::MemoryBlock& destData)
{
    mpd::EstimationRequest req;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        req = requestMeta_;
        req.session = session_;
    }
    const auto json = mpd::serializePluginState(req);
    destData.replaceAll(json.data(), static_cast<size_t>(json.size()));
}

void MixingPluginDecoderProcessor::setStateInformation(const void* data, int sizeInBytes)
{
    try
    {
        auto req = mpd::deserializePluginState(data, sizeInBytes);
        std::lock_guard<std::mutex> lock(mutex_);
        requestMeta_.optimizer = req.optimizer;
        requestMeta_.budget = req.budget;
        requestMeta_.embedding = req.embedding;
        session_ = std::move(req.session);
        mpd::annotateNonIdentifiable(session_);
    }
    catch (...)
    {
        // Ignore malformed host state rather than crashing the DAW.
    }
}

mpd::SongSession MixingPluginDecoderProcessor::getSession() const
{
    std::lock_guard<std::mutex> lock(mutex_);
    return session_;
}

void MixingPluginDecoderProcessor::setDryWavPath(const juce::String& path)
{
    std::lock_guard<std::mutex> lock(mutex_);
    session_.dryWavPath = path.toStdString();
}

void MixingPluginDecoderProcessor::setTargetWavPath(const juce::String& path)
{
    std::lock_guard<std::mutex> lock(mutex_);
    session_.targetWavPath = path.toStdString();
}

void MixingPluginDecoderProcessor::setChainPreset(const juce::String& presetName)
{
    std::lock_guard<std::mutex> lock(mutex_);
    session_.chain.clear();
    if (presetName == "waves")
    {
        // Placeholder ranges until VST3 param discovery fills the node.
        // Keeps the results table / bridge usable when .env points at a plugin.
        auto node = mpd::makePedalboardNode("compressor");
        node.name = "waves_plugin";
        node.source = mpd::PluginSource::Waves;
        if (auto resolved = mpd::resolveVendorVst3("waves"); resolved.ok)
            node.vst3Path = resolved.path.string();
        session_.chain.push_back(node);
    }
    else if (presetName == "fabfilter")
    {
        auto node = mpd::makePedalboardNode("peak_eq");
        node.name = "fabfilter_plugin";
        node.source = mpd::PluginSource::FabFilter;
        if (auto resolved = mpd::resolveVendorVst3("fabfilter"); resolved.ok)
            node.vst3Path = resolved.path.string();
        session_.chain.push_back(node);
    }
    else
    {
        session_.chain.push_back(mpd::makePedalboardNode("compressor"));
        session_.chain.push_back(mpd::makePedalboardNode("reverb"));
    }
    mpd::annotateNonIdentifiable(session_);
}

void MixingPluginDecoderProcessor::setOptimizer(const juce::String& optimizer)
{
    std::lock_guard<std::mutex> lock(mutex_);
    requestMeta_.optimizer = optimizer.toStdString();
}

void MixingPluginDecoderProcessor::setEmbedding(const juce::String& embedding)
{
    std::lock_guard<std::mutex> lock(mutex_);
    requestMeta_.embedding = embedding.toStdString();
}

void MixingPluginDecoderProcessor::setBudget(int budget)
{
    std::lock_guard<std::mutex> lock(mutex_);
    requestMeta_.budget = juce::jlimit(8, 4096, budget);
}

juce::String MixingPluginDecoderProcessor::exportLastResultJson() const
{
    // Mirror scripts/estimate_from_request.py payload fields used by the bridge.
    auto result = getLastResult();
    juce::DynamicObject::Ptr root = new juce::DynamicObject();
    root->setProperty("ok", result.ok);
    root->setProperty("error", juce::String(result.error));
    root->setProperty("best_loss", result.bestLoss);
    juce::Array<juce::var> rows;
    for (const auto& row : result.rows)
    {
        juce::DynamicObject::Ptr obj = new juce::DynamicObject();
        obj->setProperty("parameter", juce::String(row.parameterKey));
        obj->setProperty("true_norm", row.trueNorm);
        obj->setProperty("estimated_norm", row.estimatedNorm);
        obj->setProperty("abs_error", row.absError);
        obj->setProperty("non_identifiable", row.nonIdentifiable);
        rows.add(juce::var(obj.get()));
    }
    root->setProperty("rows", juce::var(rows));
    return juce::JSON::toString(juce::var(root.get()), true);
}

void MixingPluginDecoderProcessor::applyResultToSession(const mpd::EstimationResult& result)
{
    if (!result.ok)
        return;
    for (auto& node : session_.chain)
        for (auto& param : node.parameters)
            param.hasEstimate = false;

    for (const auto& row : result.rows)
    {
        for (std::size_t i = 0; i < session_.chain.size(); ++i)
        {
            auto& node = session_.chain[i];
            for (auto& param : node.parameters)
            {
                if (mpd::parameterKey(i, node, param) == row.parameterKey)
                {
                    param.estimatedValue = mpd::denormalize(row.estimatedNorm, param.range);
                    param.hasEstimate = true;
                    param.nonIdentifiable = row.nonIdentifiable;
                }
            }
        }
    }
}

mpd::EstimationResult MixingPluginDecoderProcessor::runEstimationLocked(bool simulateOnly)
{
    mpd::EstimationRequest req;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        req = requestMeta_;
        req.session = session_;
    }

    mpd::EstimationResult result;
    if (simulateOnly)
        result = mpd::EstimationBridge::simulateRandomEstimate(req.session);
    else
    {
        mpd::EstimationBridge bridge(repoRoot_.getFullPathName().toStdString());
        result = bridge.run(req);
    }

    {
        std::lock_guard<std::mutex> lock(mutex_);
        lastResult_ = result;
        applyResultToSession(result);
    }
    return result;
}

bool MixingPluginDecoderProcessor::queueEstimation(bool simulateOnly,
                                                   std::function<void(mpd::EstimationResult)> onComplete)
{
    bool expected = false;
    if (!estimating_.compare_exchange_strong(expected, true))
        return false;

    // JUCE 8 has addJob(std::function<JobStatus()>) and addJob(std::function<void()>).
    // MSVC treats a returning lambda as ambiguous (C2668); wrap as void() explicitly.
    std::function<void()> job = [this, simulateOnly, cb = std::move(onComplete)]()
    {
        mpd::EstimationResult result;
        try
        {
            result = runEstimationLocked(simulateOnly);
        }
        catch (const std::exception& ex)
        {
            result.ok = false;
            result.error = ex.what();
        }
        catch (...)
        {
            result.ok = false;
            result.error = "unknown estimation failure";
        }
        estimating_.store(false);
        if (cb)
        {
            juce::MessageManager::callAsync([cb, result]()
            {
                cb(result);
            });
        }
    };
    jobPool_.addJob(std::move(job));
    return true;
}

mpd::EstimationResult MixingPluginDecoderProcessor::getLastResult() const
{
    std::lock_guard<std::mutex> lock(mutex_);
    return lastResult_;
}

juce::String MixingPluginDecoderProcessor::getPluginVersion() const
{
#if defined(MPD_PLUGIN_VERSION)
    return MPD_PLUGIN_VERSION;
#else
    return "0.0.0";
#endif
}

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter()
{
    return new MixingPluginDecoderProcessor();
}
