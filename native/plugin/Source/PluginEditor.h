#pragma once

#include "LookAndFeel_MPD.h"
#include "PluginProcessor.h"

class MixingPluginDecoderEditor final : public juce::AudioProcessorEditor,
                                        // Public: JUCE finds drop targets by dynamic_cast,
                                        // which a private base would hide.
                                        public juce::FileDragAndDropTarget,
                                        private juce::Button::Listener,
                                        private juce::TableListBoxModel
{
public:
    explicit MixingPluginDecoderEditor(MixingPluginDecoderProcessor&);
    ~MixingPluginDecoderEditor() override;

    void paint(juce::Graphics&) override;
    void resized() override;

private:
    void buttonClicked(juce::Button* button) override;
    void refreshResultsTable();
    void chooseWav(bool dry);
    void setBusy(bool busy);
    void syncPathLabels();
    void exportResult();

    // FileDragAndDropTarget
    bool isInterestedInFileDrag(const juce::StringArray& files) override;
    void filesDropped(const juce::StringArray& files, int x, int y) override;

    // TableListBoxModel
    int getNumRows() override;
    void paintRowBackground(juce::Graphics&, int rowNumber, int width, int height, bool rowIsSelected) override;
    void paintCell(juce::Graphics&, int rowNumber, int columnId, int width, int height, bool rowIsSelected) override;
    void styleSectionLabel(juce::Label& label, const juce::String& text);

    MixingPluginDecoderProcessor& processor_;
    LookAndFeel_MPD lookAndFeel_;
    mpd::EstimationResult displayedResult_;

    juce::Label title_;
    juce::Label subtitle_;
    juce::Label versionLabel_;

    juce::Label sourcesSection_;
    juce::TextButton loadDryButton_ { "Load dry WAV" };
    juce::TextButton loadTargetButton_ { "Load target WAV" };
    juce::Label dryPathLabel_;
    juce::Label targetPathLabel_;

    juce::Label matchingSection_;
    juce::Label chainLabel_;
    juce::ComboBox chainBox_;
    juce::Label optimizerLabel_;
    juce::ComboBox optimizerBox_;
    juce::Label embeddingLabel_;
    juce::ComboBox embeddingBox_;
    juce::Label budgetLabel_;
    juce::Slider budgetSlider_;

    juce::TextButton estimateButton_ { "Estimate settings" };
    juce::TextButton simulateButton_ { "Simulate (offline)" };
    juce::TextButton exportButton_ { "Export JSON" };
    juce::Label statusLabel_;

    juce::Label resultsSection_;
    juce::TableListBox resultsTable_ { {}, this };

    juce::Rectangle<int> sourcesPanel_;
    juce::Rectangle<int> matchingPanel_;
    juce::Rectangle<int> resultsPanel_;

    using SliderAttachment = juce::AudioProcessorValueTreeState::SliderAttachment;
    using ComboAttachment = juce::AudioProcessorValueTreeState::ComboBoxAttachment;

    std::unique_ptr<SliderAttachment> budgetAttachment_;
    std::unique_ptr<ComboAttachment> chainAttachment_;
    std::unique_ptr<ComboAttachment> optimizerAttachment_;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(MixingPluginDecoderEditor)
};
