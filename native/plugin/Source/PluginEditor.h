#pragma once

#include "PluginProcessor.h"

/** Analyzer-style editor: load dry/target, run ST-ITO, inspect true vs estimated. */
class MixingPluginDecoderEditor final : public juce::AudioProcessorEditor,
                                        private juce::Button::Listener,
                                        private juce::FileDragAndDropTarget,
                                        private juce::TableListBoxModel
{
public:
    explicit MixingPluginDecoderEditor(MixingPluginDecoderProcessor&);
    ~MixingPluginDecoderEditor() override = default;

    void paint(juce::Graphics&) override;
    void resized() override;

private:
    void buttonClicked(juce::Button* button) override;
    void refreshResultsTable();
    void chooseWav(bool dry);
    void setBusy(bool busy);
    void applyControlsToProcessor();
    void setPathLabel(bool dry, const juce::File& file);

    // FileDragAndDropTarget
    bool isInterestedInFileDrag(const juce::StringArray& files) override;
    void filesDropped(const juce::StringArray& files, int x, int y) override;

    // TableListBoxModel
    int getNumRows() override;
    void paintRowBackground(juce::Graphics&, int rowNumber, int width, int height, bool rowIsSelected) override;
    void paintCell(juce::Graphics&, int rowNumber, int columnId, int width, int height, bool rowIsSelected) override;

    MixingPluginDecoderProcessor& processor_;
    mpd::EstimationResult displayedResult_;

    juce::Label title_;
    juce::Label versionLabel_;
    juce::Label sectionIO_ { {}, "I/O" };
    juce::Label sectionSearch_ { {}, "Search" };
    juce::Label sectionResults_ { {}, "Results (true vs estimated)" };

    juce::TextButton loadDryButton_ { "Load dry WAV" };
    juce::TextButton loadTargetButton_ { "Load target WAV" };
    juce::ComboBox chainBox_;
    juce::ComboBox optimizerBox_;
    juce::ComboBox embeddingBox_;
    juce::Slider budgetSlider_;
    juce::TextButton estimateButton_ { "Estimate settings" };
    juce::TextButton simulateButton_ { "Simulate (offline)" };
    juce::TextButton exportButton_ { "Export JSON" };
    juce::Label dryPathLabel_;
    juce::Label targetPathLabel_;
    juce::Label statusLabel_;
    juce::Label dropHint_ { {}, "Drop .wav files here (dry → left half, target → right half)" };
    juce::TableListBox resultsTable_ { {}, this };

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(MixingPluginDecoderEditor)
};
