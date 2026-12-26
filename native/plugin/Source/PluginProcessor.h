#pragma once

#include <juce_audio_processors/juce_audio_processors.h>

#include "mpd/EstimationBridge.hpp"
#include "mpd/PedalboardDefaults.hpp"
#include "mpd/PluginState.hpp"
#include "mpd/Types.hpp"

#include <atomic>
#include <functional>
#include <mutex>

class MixingPluginDecoderProcessor final : public juce::AudioProcessor
{
public:
    static constexpr const char* paramBypass = "bypass";
    static constexpr const char* paramBudget = "budget";
    static constexpr const char* paramOptimizer = "optimizer";
    static constexpr const char* paramChain = "chain";

    MixingPluginDecoderProcessor();
    ~MixingPluginDecoderProcessor() override;

    void prepareToPlay(double sampleRate, int samplesPerBlock) override;
    void releaseResources() override {}
    bool isBusesLayoutSupported(const BusesLayout& layouts) const override;
    void processBlock(juce::AudioBuffer<float>&, juce::MidiBuffer&) override;

    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }

    const juce::String getName() const override { return "Mixer Decoder"; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    bool isMidiEffect() const override { return false; }
    double getTailLengthSeconds() const override { return 0.0; }

    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram(int) override {}
    const juce::String getProgramName(int) override { return {}; }
    void changeProgramName(int, const juce::String&) override {}

    void getStateInformation(juce::MemoryBlock& destData) override;
    void setStateInformation(const void* data, int sizeInBytes) override;

    juce::AudioProcessorParameter* getBypassParameter() const override;

    juce::AudioProcessorValueTreeState& getAPVTS() noexcept { return apvts_; }
    const juce::AudioProcessorValueTreeState& getAPVTS() const noexcept { return apvts_; }

    mpd::SongSession getSession() const;
    void setDryWavPath(const juce::String& path);
    void setTargetWavPath(const juce::String& path);
    void setChainPreset(const juce::String& presetName);
    void setOptimizer(const juce::String& optimizer);
    void setEmbedding(const juce::String& embedding);
    juce::String getEmbedding() const;
    void setBudget(int budget);
    juce::String exportLastResultJson() const;

    /** Apply current APVTS host params into session / request meta (message thread). */
    void syncHostParamsFromApvts();

    /** Queue estimation on a background job. Never call from the audio thread. */
    bool queueEstimation(bool simulateOnly, std::function<void(mpd::EstimationResult)> onComplete);
    bool isEstimating() const { return estimating_.load(); }
    mpd::EstimationResult getLastResult() const;
    juce::String getPluginVersion() const;

    static juce::AudioProcessorValueTreeState::ParameterLayout createParameterLayout();

private:
    mpd::EstimationResult runEstimationLocked(bool simulateOnly);
    void applyResultToSession(const mpd::EstimationResult& result);
    void applyChainPresetLocked(const juce::String& presetName);
    void scrubNonFinite(juce::AudioBuffer<float>& buffer, int numSamples) const noexcept;

    juce::AudioProcessorValueTreeState apvts_;
    std::atomic<float>* bypassAtomic_ = nullptr;
    std::atomic<float>* budgetAtomic_ = nullptr;

    mutable std::mutex mutex_;
    mpd::SongSession session_;
    mpd::EstimationRequest requestMeta_;
    mpd::EstimationResult lastResult_;
    std::string appliedChainPreset_;
    juce::File repoRoot_;
    juce::ThreadPool jobPool_ { 1 };
    std::atomic<bool> estimating_ { false };

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(MixingPluginDecoderProcessor)
};
