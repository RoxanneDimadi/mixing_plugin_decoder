#include "PluginEditor.h"

namespace
{
enum ColumnIds
{
    colParameter = 1,
    colTrue,
    colEstimated,
    colError,
    colNonId
};
} // namespace

MixingPluginDecoderEditor::MixingPluginDecoderEditor(MixingPluginDecoderProcessor& p)
    : AudioProcessorEditor(&p)
    , processor_(p)
{
    setSize(820, 640);

    title_.setText("Mixing Plugin Decoder", juce::dontSendNotification);
    title_.setFont(juce::FontOptions(22.0f, juce::Font::bold));
    title_.setJustificationType(juce::Justification::centredLeft);
    addAndMakeVisible(title_);

    versionLabel_.setText("v" + processor_.getPluginVersion(), juce::dontSendNotification);
    versionLabel_.setJustificationType(juce::Justification::centredRight);
    addAndMakeVisible(versionLabel_);

    for (auto* label : { &sectionIO_, &sectionSearch_, &sectionResults_, &dropHint_ })
    {
        label->setColour(juce::Label::textColourId, juce::Colours::lightgrey);
        addAndMakeVisible(label);
    }

    addAndMakeVisible(loadDryButton_);
    addAndMakeVisible(loadTargetButton_);
    loadDryButton_.addListener(this);
    loadTargetButton_.addListener(this);

    chainBox_.addItem("Pedalboard (compressor + reverb)", 1);
    chainBox_.addItem("Waves (WAVES_VST3_PATH)", 2);
    chainBox_.addItem("FabFilter (FABFILTER_VST3_PATH)", 3);
    chainBox_.setSelectedId(1);
    addAndMakeVisible(chainBox_);

    // Match scripts/estimate_from_request.py optimizers, including regressor.
    optimizerBox_.addItem("cmaes", 1);
    optimizerBox_.addItem("optuna", 2);
    optimizerBox_.addItem("random", 3);
    optimizerBox_.addItem("regressor", 4);
    optimizerBox_.setSelectedId(1);
    addAndMakeVisible(optimizerBox_);

    embeddingBox_.addItem("mel_stats", 1);
    embeddingBox_.addItem("afx_rep", 2);
    embeddingBox_.addItem("clap", 3);
    embeddingBox_.setSelectedId(1);
    addAndMakeVisible(embeddingBox_);

    budgetSlider_.setRange(8, 1000, 1);
    budgetSlider_.setValue(300);
    budgetSlider_.setTextBoxStyle(juce::Slider::TextBoxRight, false, 60, 22);
    budgetSlider_.setSliderStyle(juce::Slider::LinearHorizontal);
    budgetSlider_.setTextValueSuffix(" evals");
    addAndMakeVisible(budgetSlider_);

    addAndMakeVisible(estimateButton_);
    addAndMakeVisible(simulateButton_);
    addAndMakeVisible(exportButton_);
    estimateButton_.addListener(this);
    simulateButton_.addListener(this);
    exportButton_.addListener(this);

    dryPathLabel_.setText("Dry: (none) — drop a WAV on the left half", juce::dontSendNotification);
    targetPathLabel_.setText("Target: (none) — drop a WAV on the right half", juce::dontSendNotification);
    statusLabel_.setText("Ready — realtime audio is pass-through; estimation is offline",
                         juce::dontSendNotification);
    addAndMakeVisible(dryPathLabel_);
    addAndMakeVisible(targetPathLabel_);
    addAndMakeVisible(statusLabel_);

    resultsTable_.setColour(juce::ListBox::backgroundColourId, juce::Colour(0xff1a1f2b));
    resultsTable_.getHeader().addColumn("Parameter", colParameter, 260);
    resultsTable_.getHeader().addColumn("Knob now", colTrue, 90);
    resultsTable_.getHeader().addColumn("Estimated", colEstimated, 90);
    resultsTable_.getHeader().addColumn("Change", colError, 80);
    resultsTable_.getHeader().addColumn("Non-ID", colNonId, 70);
    resultsTable_.setHeaderHeight(24);
    resultsTable_.setRowHeight(22);
    addAndMakeVisible(resultsTable_);
}

void MixingPluginDecoderEditor::paint(juce::Graphics& g)
{
    g.fillAll(juce::Colour(0xff0e1117));
    g.setColour(juce::Colour(0xff1c2330));
    g.fillRoundedRectangle(getLocalBounds().reduced(10).toFloat(), 10.0f);
    // Subtle drop zones
    auto area = getLocalBounds().reduced(20);
    area.removeFromTop(220);
    auto drop = area.removeFromTop(36);
    g.setColour(juce::Colour(0xff243044));
    g.drawRoundedRectangle(drop.toFloat(), 6.0f, 1.0f);
}

void MixingPluginDecoderEditor::resized()
{
    auto area = getLocalBounds().reduced(20);
    auto titleRow = area.removeFromTop(32);
    title_.setBounds(titleRow.removeFromLeft(titleRow.getWidth() - 80));
    versionLabel_.setBounds(titleRow);
    area.removeFromTop(6);

    sectionIO_.setBounds(area.removeFromTop(18));
    auto row1 = area.removeFromTop(28);
    loadDryButton_.setBounds(row1.removeFromLeft(140));
    row1.removeFromLeft(8);
    loadTargetButton_.setBounds(row1.removeFromLeft(160));
    area.removeFromTop(4);
    dryPathLabel_.setBounds(area.removeFromTop(20));
    targetPathLabel_.setBounds(area.removeFromTop(20));
    dropHint_.setBounds(area.removeFromTop(20));
    area.removeFromTop(8);

    sectionSearch_.setBounds(area.removeFromTop(18));
    auto row2 = area.removeFromTop(28);
    chainBox_.setBounds(row2.removeFromLeft(280));
    row2.removeFromLeft(8);
    optimizerBox_.setBounds(row2.removeFromLeft(120));
    row2.removeFromLeft(8);
    embeddingBox_.setBounds(row2.removeFromLeft(120));
    area.removeFromTop(6);
    budgetSlider_.setBounds(area.removeFromTop(28));
    area.removeFromTop(6);

    auto row3 = area.removeFromTop(32);
    estimateButton_.setBounds(row3.removeFromLeft(170));
    row3.removeFromLeft(8);
    simulateButton_.setBounds(row3.removeFromLeft(160));
    row3.removeFromLeft(8);
    exportButton_.setBounds(row3.removeFromLeft(120));
    area.removeFromTop(6);
    statusLabel_.setBounds(area.removeFromTop(22));
    area.removeFromTop(6);

    sectionResults_.setBounds(area.removeFromTop(18));
    resultsTable_.setBounds(area);
}

void MixingPluginDecoderEditor::setBusy(bool busy)
{
    estimateButton_.setEnabled(!busy);
    simulateButton_.setEnabled(!busy);
    exportButton_.setEnabled(!busy);
    statusLabel_.setText(busy ? "Estimating on background thread (audio stays pass-through)..."
                              : "Ready",
                         juce::dontSendNotification);
}

void MixingPluginDecoderEditor::setPathLabel(bool dry, const juce::File& file)
{
    if (dry)
        dryPathLabel_.setText("Dry: " + file.getFullPathName(), juce::dontSendNotification);
    else
        targetPathLabel_.setText("Target: " + file.getFullPathName(), juce::dontSendNotification);
}

void MixingPluginDecoderEditor::chooseWav(bool dry)
{
    auto chooser = std::make_shared<juce::FileChooser>(
        dry ? "Select dry song WAV" : "Select target / reference WAV",
        juce::File(),
        "*.wav");
    const auto browserFlags = juce::FileBrowserComponent::openMode
                              | juce::FileBrowserComponent::canSelectFiles;
    chooser->launchAsync(browserFlags, [this, dry, chooser](const juce::FileChooser& fc)
    {
        auto file = fc.getResult();
        if (!file.existsAsFile())
            return;
        if (dry)
            processor_.setDryWavPath(file.getFullPathName());
        else
            processor_.setTargetWavPath(file.getFullPathName());
        setPathLabel(dry, file);
    });
}

bool MixingPluginDecoderEditor::isInterestedInFileDrag(const juce::StringArray& files)
{
    for (const auto& f : files)
        if (juce::File(f).hasFileExtension("wav"))
            return true;
    return false;
}

void MixingPluginDecoderEditor::filesDropped(const juce::StringArray& files, int x, int)
{
    juce::String wav;
    for (const auto& f : files)
        if (juce::File(f).hasFileExtension("wav"))
        {
            wav = f;
            break;
        }
    if (wav.isEmpty())
        return;

    // Left half → dry, right half → target (analyzer-plugin convention).
    const bool dry = x < getWidth() / 2;
    const juce::File file(wav);
    if (dry)
        processor_.setDryWavPath(file.getFullPathName());
    else
        processor_.setTargetWavPath(file.getFullPathName());
    setPathLabel(dry, file);
    statusLabel_.setText((dry ? "Loaded dry: " : "Loaded target: ") + file.getFileName(),
                         juce::dontSendNotification);
}

void MixingPluginDecoderEditor::applyControlsToProcessor()
{
    const auto chainId = chainBox_.getSelectedId();
    if (chainId == 2)
        processor_.setChainPreset("waves");
    else if (chainId == 3)
        processor_.setChainPreset("fabfilter");
    else
        processor_.setChainPreset("pedalboard");

    processor_.setOptimizer(optimizerBox_.getText());
    processor_.setEmbedding(embeddingBox_.getText());
    processor_.setBudget(static_cast<int>(budgetSlider_.getValue()));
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
    if (button == &exportButton_)
    {
        auto chooser = std::make_shared<juce::FileChooser>(
            "Export estimation JSON",
            juce::File::getSpecialLocation(juce::File::userDocumentsDirectory)
                .getChildFile("mpd_estimate.json"),
            "*.json");
        const auto flags = juce::FileBrowserComponent::saveMode
                           | juce::FileBrowserComponent::canSelectFiles
                           | juce::FileBrowserComponent::warnAboutOverwriting;
        chooser->launchAsync(flags, [this, chooser](const juce::FileChooser& fc)
        {
            auto file = fc.getResult();
            if (file == juce::File())
                return;
            file.replaceWithText(processor_.exportLastResultJson());
            statusLabel_.setText("Wrote " + file.getFullPathName(), juce::dontSendNotification);
        });
        return;
    }

    applyControlsToProcessor();
    const bool simulate = (button == &simulateButton_);
    setBusy(true);
    const bool queued = processor_.queueEstimation(simulate, [this](mpd::EstimationResult result)
    {
        setBusy(false);
        displayedResult_ = result;
        refreshResultsTable();
        if (!result.ok)
            statusLabel_.setText("Estimation failed: " + juce::String(result.error),
                                 juce::dontSendNotification);
        else
            statusLabel_.setText("Done — best_loss=" + juce::String(result.bestLoss, 4)
                                     + "  rows=" + juce::String((int) result.rows.size()),
                                 juce::dontSendNotification);
    });
    if (!queued)
    {
        setBusy(false);
        statusLabel_.setText("Estimation already running", juce::dontSendNotification);
    }
}

int MixingPluginDecoderEditor::getNumRows()
{
    return static_cast<int>(displayedResult_.rows.size());
}

void MixingPluginDecoderEditor::paintRowBackground(juce::Graphics& g,
                                                   int,
                                                   int width,
                                                   int height,
                                                   bool rowIsSelected)
{
    g.fillAll(rowIsSelected ? juce::Colour(0xff2a3a55) : juce::Colour(0xff1a1f2b));
    g.setColour(juce::Colour(0xff2a3140));
    g.drawLine(0.0f, (float) height - 1.0f, (float) width, (float) height - 1.0f);
}

void MixingPluginDecoderEditor::paintCell(juce::Graphics& g,
                                          int rowNumber,
                                          int columnId,
                                          int width,
                                          int height,
                                          bool)
{
    if (!juce::isPositiveAndBelow(rowNumber, (int) displayedResult_.rows.size()))
        return;
    const auto& row = displayedResult_.rows[(size_t) rowNumber];
    juce::String text;
    switch (columnId)
    {
        case colParameter: text = row.parameterKey; break;
        case colTrue: text = juce::String(row.trueNorm, 4); break;
        case colEstimated: text = juce::String(row.estimatedNorm, 4); break;
        case colError: text = juce::String(row.absError, 4); break;
        case colNonId: text = row.nonIdentifiable ? "yes" : "no"; break;
        default: break;
    }
    g.setColour(row.nonIdentifiable ? juce::Colours::grey : juce::Colours::whitesmoke);
    g.setFont(13.0f);
    g.drawText(text, 4, 0, width - 8, height, juce::Justification::centredLeft, true);
}

void MixingPluginDecoderEditor::refreshResultsTable()
{
    displayedResult_ = processor_.getLastResult();
    resultsTable_.updateContent();
    resultsTable_.repaint();
}
