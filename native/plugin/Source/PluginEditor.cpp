#include "PluginEditor.h"

MixingPluginDecoderEditor::MixingPluginDecoderEditor(MixingPluginDecoderProcessor& p)
    : AudioProcessorEditor(&p)
    , processor_(p)
{
    setSize(720, 560);

    title_.setText("Mixing Plugin Decoder", juce::dontSendNotification);
    title_.setFont(juce::FontOptions(22.0f, juce::Font::bold));
    title_.setJustificationType(juce::Justification::centredLeft);
    addAndMakeVisible(title_);

    versionLabel_.setText("v" + processor_.getPluginVersion(), juce::dontSendNotification);
    versionLabel_.setJustificationType(juce::Justification::centredRight);
    addAndMakeVisible(versionLabel_);

    addAndMakeVisible(loadDryButton_);
    addAndMakeVisible(loadTargetButton_);
    loadDryButton_.addListener(this);
    loadTargetButton_.addListener(this);

    chainBox_.addItem("Pedalboard (tests)", 1);
    chainBox_.addItem("Waves (WAVES_VST3_PATH)", 2);
    chainBox_.addItem("FabFilter (FABFILTER_VST3_PATH)", 3);
    chainBox_.setSelectedId(1);
    addAndMakeVisible(chainBox_);

    optimizerBox_.addItem("cmaes", 1);
    optimizerBox_.addItem("optuna", 2);
    optimizerBox_.addItem("random", 3);
    optimizerBox_.setSelectedId(1);
    addAndMakeVisible(optimizerBox_);

    budgetSlider_.setRange(8, 256, 1);
    budgetSlider_.setValue(64);
    budgetSlider_.setTextBoxStyle(juce::Slider::TextBoxRight, false, 60, 22);
    budgetSlider_.setSliderStyle(juce::Slider::LinearHorizontal);
    addAndMakeVisible(budgetSlider_);

    addAndMakeVisible(estimateButton_);
    addAndMakeVisible(simulateButton_);
    estimateButton_.addListener(this);
    simulateButton_.addListener(this);

    dryPathLabel_.setText("Dry: (none)", juce::dontSendNotification);
    targetPathLabel_.setText("Target: (none)", juce::dontSendNotification);
    statusLabel_.setText("Ready", juce::dontSendNotification);
    addAndMakeVisible(dryPathLabel_);
    addAndMakeVisible(targetPathLabel_);
    addAndMakeVisible(statusLabel_);

    results_.setMultiLine(true);
    results_.setReadOnly(true);
    results_.setFont(juce::FontOptions(juce::Font::getDefaultMonospacedFontName(), 13.0f, juce::Font::plain));
    results_.setText("Estimated settings appear here (true vs estimated when available).\n"
                     "Non-identifiable parameters are flagged and not treated as failures.\n"
                     "Estimation runs on a background thread; audio stays pass-through.\n");
    addAndMakeVisible(results_);
}

void MixingPluginDecoderEditor::paint(juce::Graphics& g)
{
    g.fillAll(juce::Colour(0xff12151c));
    g.setColour(juce::Colour(0xff2a3140));
    g.fillRoundedRectangle(getLocalBounds().reduced(10).toFloat(), 10.0f);
}

void MixingPluginDecoderEditor::resized()
{
    auto area = getLocalBounds().reduced(20);
    auto titleRow = area.removeFromTop(32);
    title_.setBounds(titleRow.removeFromLeft(titleRow.getWidth() - 80));
    versionLabel_.setBounds(titleRow);
    area.removeFromTop(8);

    auto row1 = area.removeFromTop(28);
    loadDryButton_.setBounds(row1.removeFromLeft(140));
    row1.removeFromLeft(8);
    loadTargetButton_.setBounds(row1.removeFromLeft(160));
    area.removeFromTop(6);
    dryPathLabel_.setBounds(area.removeFromTop(22));
    targetPathLabel_.setBounds(area.removeFromTop(22));
    area.removeFromTop(8);

    auto row2 = area.removeFromTop(28);
    chainBox_.setBounds(row2.removeFromLeft(260));
    row2.removeFromLeft(8);
    optimizerBox_.setBounds(row2.removeFromLeft(120));
    area.removeFromTop(8);
    budgetSlider_.setBounds(area.removeFromTop(28));
    area.removeFromTop(8);

    auto row3 = area.removeFromTop(32);
    estimateButton_.setBounds(row3.removeFromLeft(180));
    row3.removeFromLeft(8);
    simulateButton_.setBounds(row3.removeFromLeft(180));
    area.removeFromTop(6);
    statusLabel_.setBounds(area.removeFromTop(22));
    area.removeFromTop(8);
    results_.setBounds(area);
}

void MixingPluginDecoderEditor::setBusy(bool busy)
{
    estimateButton_.setEnabled(!busy);
    simulateButton_.setEnabled(!busy);
    statusLabel_.setText(busy ? "Estimating on background thread..." : "Ready",
                         juce::dontSendNotification);
}

void MixingPluginDecoderEditor::chooseWav(bool dry)
{
    auto chooser = std::make_shared<juce::FileChooser>(
        dry ? "Select dry song WAV" : "Select target / reference WAV",
        juce::File(),
        "*.wav");
    const auto browserFlags = juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectFiles;
    chooser->launchAsync(browserFlags, [this, dry, chooser](const juce::FileChooser& fc)
    {
        auto file = fc.getResult();
        if (!file.existsAsFile())
            return;
        if (dry)
        {
            processor_.setDryWavPath(file.getFullPathName());
            dryPathLabel_.setText("Dry: " + file.getFullPathName(), juce::dontSendNotification);
        }
        else
        {
            processor_.setTargetWavPath(file.getFullPathName());
            targetPathLabel_.setText("Target: " + file.getFullPathName(), juce::dontSendNotification);
        }
    });
}

void MixingPluginDecoderEditor::buttonClicked(juce::Button* button)
{
    if (button == &loadDryButton_)
    {
        chooseWav(true);
        return;
    }
    if (button == &loadTargetButton_)
    {
        chooseWav(false);
        return;
    }

    const auto chainId = chainBox_.getSelectedId();
    if (chainId == 2)
        processor_.setChainPreset("waves");
    else if (chainId == 3)
        processor_.setChainPreset("fabfilter");
    else
        processor_.setChainPreset("pedalboard");

    processor_.setOptimizer(optimizerBox_.getText());
    processor_.setBudget(static_cast<int>(budgetSlider_.getValue()));

    const bool simulate = (button == &simulateButton_);
    setBusy(true);
    const bool queued = processor_.queueEstimation(simulate, [this](mpd::EstimationResult result)
    {
        setBusy(false);
        refreshResultsTable();
        if (!result.ok)
            results_.setText("Estimation failed:\n" + juce::String(result.error),
                             juce::dontSendNotification);
    });
    if (!queued)
    {
        setBusy(false);
        statusLabel_.setText("Estimation already running", juce::dontSendNotification);
    }
}

void MixingPluginDecoderEditor::refreshResultsTable()
{
    auto result = processor_.getLastResult();
    if (!result.ok && result.rows.empty())
        return;

    juce::String text;
    text << "best_loss=" << juce::String(result.bestLoss, 6) << "\n";
    text << "parameter\ttrue_norm\testimated_norm\tabs_error\tnon_identifiable\n";
    for (const auto& row : result.rows)
    {
        text << row.parameterKey << "\t"
             << juce::String(row.trueNorm, 4) << "\t"
             << juce::String(row.estimatedNorm, 4) << "\t"
             << juce::String(row.absError, 4) << "\t"
             << (row.nonIdentifiable ? "yes" : "no") << "\n";
    }
    results_.setText(text, juce::dontSendNotification);
}
