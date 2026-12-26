#include "PluginProcessor.h"
#include "PluginEditor.h"

#include "mpd/EnvPaths.hpp"

#include <cmath>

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

juce::String chainIdToPreset(int choiceIndex)
{
    switch (choiceIndex)
    {
        case 1: return "waves";
        case 2: return "fabfilter";
        case 3: return "auto";
        default: return "pedalboard";
    }
}

juce::String optimizerIdToName(int choiceIndex)
{
    switch (choiceIndex)
    {
        case 1: return "optuna";
        case 2: return "random";
        case 3: return "regressor";
        default: return "cmaes";
    }
}
} // namespace

juce::AudioProcessorValueTreeState::ParameterLayout MixingPluginDecoderProcessor::createParameterLayout()
{
    std::vector<std::unique_ptr<juce::RangedAudioParameter>> params;

    params.push_back(std::make_unique<juce::AudioParameterBool>(
        juce::ParameterID { paramBypass, 1 },
        "Bypass",
        false));

    params.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID { paramBudget, 1 },
        "Budget",
        juce::NormalisableRange<float>(8.0f, 4096.0f, 1.0f),
        800.0f));

    params.push_back(std::make_unique<juce::AudioParameterChoice>(
        juce::ParameterID { paramOptimizer, 1 },
        "Optimizer",
        juce::StringArray { "cmaes", "optuna", "random", "regressor" },
        0));

    params.push_back(std::make_unique<juce::AudioParameterChoice>(
        juce::ParameterID { paramChain, 1 },
        "Chain",
        juce::StringArray { "pedalboard", "waves", "fabfilter", "auto" }, // append only: saved by index
        3));

    return { params.begin(), params.end() };
}

MixingPluginDecoderProcessor::MixingPluginDecoderProcessor()
    : AudioProcessor(BusesProperties()
                         .withInput("Input", juce::AudioChannelSet::stereo(), true)
                         .withOutput("Output", juce::AudioChannelSet::stereo(), true))
    , apvts_(*this, nullptr, "MPDPARAMS", createParameterLayout())
{
    bypassAtomic_ = apvts_.getRawParameterValue(paramBypass);
    budgetAtomic_ = apvts_.getRawParameterValue(paramBudget);

    session_ = mpd::makeDemoSession();
    requestMeta_.optimizer = "cmaes";
    requestMeta_.budget = 800;
    requestMeta_.embedding = "mel_stats";
    repoRoot_ = findRepoRoot();
    applyChainPresetLocked("auto");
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

void MixingPluginDecoderProcessor::scrubNonFinite(juce::AudioBuffer<float>& buffer, int numSamples) const noexcept
{
    const auto numChannels = buffer.getNumChannels();
    for (int ch = 0; ch < numChannels; ++ch)
    {
        auto* data = buffer.getWritePointer(ch);
        for (int i = 0; i < numSamples; ++i)
        {
            if (!std::isfinite(data[i]))
                data[i] = 0.0f;
        }
    }
}

void MixingPluginDecoderProcessor::processBlock(juce::AudioBuffer<float>& buffer, juce::MidiBuffer&)
{
    // Realtime-safe pass-through: no file I/O, no Python, no locks, no allocs.
    // Hosts may call with zero samples to flush parameters (Steinberg VST3 FAQ).
    juce::ScopedNoDenormals noDenormals;
    juce::ignoreUnused(noDenormals); // keep guard alive for the whole callback

    const auto numSamples = buffer.getNumSamples();
    if (numSamples <= 0)
        return;

    for (auto i = getTotalNumInputChannels(); i < getTotalNumOutputChannels(); ++i)
        buffer.clear(i, 0, numSamples);

    // Host bypass flag (APVTS atomic). Analyzer is already pass-through; when wet DSP
    // lands, bypass will skip processing. Always read the atomic on the audio thread.
    const bool bypassed = bypassAtomic_ != nullptr && bypassAtomic_->load(std::memory_order_relaxed) >= 0.5f;

    // Sanitize NaN/Inf so bad samples never escape processBlock (wet or dry path).
    scrubNonFinite(buffer, numSamples);

    juce::ignoreUnused(bypassed);
    juce::ignoreUnused(budgetAtomic_); // host-automatable; estimation reads APVTS off-audio
}

juce::AudioProcessorEditor* MixingPluginDecoderProcessor::createEditor()
{
    return new MixingPluginDecoderEditor(*this);
}

juce::AudioProcessorParameter* MixingPluginDecoderProcessor::getBypassParameter() const
{
    return apvts_.getParameter(paramBypass);
}

void MixingPluginDecoderProcessor::getStateInformation(juce::MemoryBlock& destData)
{
    syncHostParamsFromApvts();

    auto state = apvts_.copyState();
    mpd::EstimationRequest req;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        req = requestMeta_;
        req.session = session_;
    }
    state.setProperty("pluginStateJson", juce::String(mpd::serializePluginState(req)), nullptr);

    if (auto xml = state.createXml())
        copyXmlToBinary(*xml, destData);
}

void MixingPluginDecoderProcessor::setStateInformation(const void* data, int sizeInBytes)
{
    if (data == nullptr || sizeInBytes <= 0)
        return;

    if (auto xml = getXmlFromBinary(data, sizeInBytes))
    {
        if (xml->hasTagName(apvts_.state.getType()))
        {
            auto tree = juce::ValueTree::fromXml(*xml);
            const auto jsonProp = tree.getProperty("pluginStateJson").toString();
            tree.removeProperty("pluginStateJson", nullptr);
            apvts_.replaceState(tree);

            if (jsonProp.isNotEmpty())
            {
                try
                {
                    auto req = mpd::deserializePluginState(jsonProp.toStdString());
                    std::lock_guard<std::mutex> lock(mutex_);
                    requestMeta_.optimizer = req.optimizer;
                    requestMeta_.budget = req.budget;
                    requestMeta_.embedding = req.embedding;
                    session_ = std::move(req.session);
                    mpd::annotateNonIdentifiable(session_);
                    if (!session_.chain.empty())
                    {
                        const auto src = session_.chain.front().source;
                        if (src == mpd::PluginSource::Waves)
                            appliedChainPreset_ = "waves";
                        else if (src == mpd::PluginSource::FabFilter)
                            appliedChainPreset_ = "fabfilter";
                        else
                            appliedChainPreset_ = "pedalboard";
                    }
                }
                catch (...)
                {
                    // Keep APVTS restore; ignore malformed session JSON.
                }
            }

            syncHostParamsFromApvts();
            return;
        }
    }

    // Legacy: raw EstimationRequest JSON blob (pre-APVTS hosts).
    try
    {
        auto req = mpd::deserializePluginState(data, sizeInBytes);
        juce::String chainPreset = "pedalboard";
        if (!req.session.chain.empty())
        {
            const auto& first = req.session.chain.front();
            if (first.source == mpd::PluginSource::Waves)
                chainPreset = "waves";
            else if (first.source == mpd::PluginSource::FabFilter)
                chainPreset = "fabfilter";
        }

        {
            std::lock_guard<std::mutex> lock(mutex_);
            requestMeta_.optimizer = req.optimizer;
            requestMeta_.budget = req.budget;
            requestMeta_.embedding = req.embedding;
            session_ = std::move(req.session);
            mpd::annotateNonIdentifiable(session_);
            appliedChainPreset_ = chainPreset.toStdString();
        }

        // Push host params into APVTS without rebuilding the restored chain.
        if (auto* p = apvts_.getParameter(paramBudget))
            p->setValueNotifyingHost(p->convertTo0to1(static_cast<float>(juce::jlimit(8, 4096, req.budget))));

        if (auto* p = dynamic_cast<juce::AudioParameterChoice*>(apvts_.getParameter(paramOptimizer)))
        {
            int index = 0;
            if (req.optimizer == "optuna")
                index = 1;
            else if (req.optimizer == "random")
                index = 2;
            else if (req.optimizer == "regressor")
                index = 3;
            p->setValueNotifyingHost(p->convertTo0to1(static_cast<float>(index)));
        }

        if (auto* p = dynamic_cast<juce::AudioParameterChoice*>(apvts_.getParameter(paramChain)))
        {
            int index = 0;
            if (chainPreset == "waves")
                index = 1;
            else if (chainPreset == "fabfilter")
                index = 2;
            p->setValueNotifyingHost(p->convertTo0to1(static_cast<float>(index)));
        }
    }
    catch (...)
    {
        // Ignore malformed host state rather than crashing the DAW.
    }
}

void MixingPluginDecoderProcessor::syncHostParamsFromApvts()
{
    const int budget = budgetAtomic_ != nullptr
                           ? static_cast<int>(budgetAtomic_->load(std::memory_order_relaxed))
                           : 64;
    const auto* optParam = dynamic_cast<juce::AudioParameterChoice*>(apvts_.getParameter(paramOptimizer));
    const auto* chainParam = dynamic_cast<juce::AudioParameterChoice*>(apvts_.getParameter(paramChain));

    const juce::String optimizer = optParam != nullptr
                                       ? optimizerIdToName(optParam->getIndex())
                                       : juce::String("cmaes");
    const juce::String chain = chainParam != nullptr
                                   ? chainIdToPreset(chainParam->getIndex())
                                   : juce::String("pedalboard");

    std::lock_guard<std::mutex> lock(mutex_);
    requestMeta_.budget = juce::jlimit(8, 4096, budget);
    requestMeta_.optimizer = optimizer.toStdString();
    applyChainPresetLocked(chain);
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

void MixingPluginDecoderProcessor::applyChainPresetLocked(const juce::String& presetName)
{
    const auto preset = presetName.toStdString();
    if (preset == appliedChainPreset_ && !session_.chain.empty())
        return;

    appliedChainPreset_ = preset;
    session_.chain.clear();
    if (presetName == "auto")
        return; // an empty chain asks the bridge to detect the effects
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
        appliedChainPreset_ = "pedalboard";
        session_.chain.push_back(mpd::makePedalboardNode("compressor"));
        session_.chain.push_back(mpd::makePedalboardNode("reverb"));
    }
    mpd::annotateNonIdentifiable(session_);
}

void MixingPluginDecoderProcessor::setChainPreset(const juce::String& presetName)
{
    if (auto* p = dynamic_cast<juce::AudioParameterChoice*>(apvts_.getParameter(paramChain)))
    {
        int index = 0;
        if (presetName == "waves")
            index = 1;
        else if (presetName == "fabfilter")
            index = 2;
        else if (presetName == "auto")
            index = 3;
        p->setValueNotifyingHost(p->getNormalisableRange().convertTo0to1(static_cast<float>(index)));
    }

    std::lock_guard<std::mutex> lock(mutex_);
    applyChainPresetLocked(presetName);
}

void MixingPluginDecoderProcessor::setOptimizer(const juce::String& optimizer)
{
    if (auto* p = dynamic_cast<juce::AudioParameterChoice*>(apvts_.getParameter(paramOptimizer)))
    {
        int index = 0;
        if (optimizer == "optuna")
            index = 1;
        else if (optimizer == "random")
            index = 2;
        else if (optimizer == "regressor")
            index = 3;
        p->setValueNotifyingHost(p->getNormalisableRange().convertTo0to1(static_cast<float>(index)));
    }

    std::lock_guard<std::mutex> lock(mutex_);
    requestMeta_.optimizer = optimizer.toStdString();
}

void MixingPluginDecoderProcessor::setEmbedding(const juce::String& embedding)
{
    std::lock_guard<std::mutex> lock(mutex_);
    requestMeta_.embedding = embedding.toStdString();
}

juce::String MixingPluginDecoderProcessor::getEmbedding() const
{
    std::lock_guard<std::mutex> lock(mutex_);
    return requestMeta_.embedding;
}

void MixingPluginDecoderProcessor::setBudget(int budget)
{
    const int clamped = juce::jlimit(8, 4096, budget);
    if (auto* p = apvts_.getParameter(paramBudget))
        p->setValueNotifyingHost(p->convertTo0to1(static_cast<float>(clamped)));

    std::lock_guard<std::mutex> lock(mutex_);
    requestMeta_.budget = clamped;
}

juce::String MixingPluginDecoderProcessor::exportLastResultJson() const
{
    // Mirror scripts/estimate_from_request.py payload fields used by the bridge.
    auto result = getLastResult();
    juce::DynamicObject::Ptr root = new juce::DynamicObject();
    root->setProperty("ok", result.ok);
    root->setProperty("error", juce::String(result.error));
    root->setProperty("summary", juce::String(result.summary));
    root->setProperty("best_loss", result.bestLoss);
    juce::Array<juce::var> rows;
    for (const auto& row : result.rows)
    {
        juce::DynamicObject::Ptr obj = new juce::DynamicObject();
        obj->setProperty("parameter", juce::String(row.parameterKey));
        obj->setProperty("label", juce::String(row.label));
        obj->setProperty("display", juce::String(row.display));
        if (row.hasReference)
            obj->setProperty("true_norm", row.trueNorm);
        obj->setProperty("estimated_norm", row.estimatedNorm);
        if (row.hasReference)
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
    if (simulateOnly && req.session.chain.empty())
        req.session.chain = mpd::makeDemoSession().chain;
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

    syncHostParamsFromApvts();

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
