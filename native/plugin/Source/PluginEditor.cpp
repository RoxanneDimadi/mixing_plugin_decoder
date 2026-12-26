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
    setLookAndFeel(&lookAndFeel_);
    const auto& pal = lookAndFeel_.getPalette();

    // Default size; constrained resize; hosts apply their own scale — do not call setScaleFactor.
    setSize(760, 640);
    setResizable(true, true);
    setResizeLimits(600, 480, 1400, 1000);

    title_.setText("Mixer Decoder", juce::dontSendNotification);
    title_.getProperties().set("mpdTitle", true);
    title_.setJustificationType(juce::Justification::centredLeft);
    title_.setTitle("Plugin title");
    title_.setColour(juce::Label::textColourId, pal.text);
    addAndMakeVisible(title_);

    subtitle_.setText("Match dry input to a processed reference - audio stays pass-through",
                      juce::dontSendNotification);
    subtitle_.getProperties().set("mpdSubtitle", true);
    subtitle_.setJustificationType(juce::Justification::centredLeft);
    subtitle_.setTitle("Plugin subtitle");
    subtitle_.setColour(juce::Label::textColourId, pal.muted);
    addAndMakeVisible(subtitle_);

    versionLabel_.setText("v" + processor_.getPluginVersion(), juce::dontSendNotification);
    versionLabel_.setJustificationType(juce::Justification::centredRight);
    versionLabel_.setTitle("Plugin version");
    versionLabel_.setColour(juce::Label::textColourId, pal.muted);
    addAndMakeVisible(versionLabel_);

    styleSectionLabel(sourcesSection_, "SOURCES");
    styleSectionLabel(matchingSection_, "MATCHING");
    styleSectionLabel(resultsSection_, "RESULTS");

    loadDryButton_.setTitle("Load dry WAV");
    loadDryButton_.setTooltip("Dry WAV = unprocessed input song used as the source for matching.");
    loadDryButton_.setWantsKeyboardFocus(true);
    loadTargetButton_.setTitle("Load target WAV");
    loadTargetButton_.setTooltip("Target WAV = processed reference mix to match with the chosen chain.");
    loadTargetButton_.setWantsKeyboardFocus(true);
    addAndMakeVisible(loadDryButton_);
    addAndMakeVisible(loadTargetButton_);
    loadDryButton_.addListener(this);
    loadTargetButton_.addListener(this);

    dryPathLabel_.setTitle("Dry WAV path (unprocessed input)");
    dryPathLabel_.setColour(juce::Label::textColourId, pal.muted);
    targetPathLabel_.setTitle("Target WAV path (processed reference)");
    targetPathLabel_.setColour(juce::Label::textColourId, pal.muted);
    addAndMakeVisible(dryPathLabel_);
    addAndMakeVisible(targetPathLabel_);
    syncPathLabels();

    chainLabel_.setText("Chain", juce::dontSendNotification);
    chainLabel_.setTitle("Plugin chain");
    chainLabel_.setColour(juce::Label::textColourId, pal.muted);
    addAndMakeVisible(chainLabel_);
    chainBox_.addItem("Pedalboard (compressor + reverb)", 1);
    chainBox_.addItem("Waves (WAVES_VST3_PATH)", 2);
    chainBox_.addItem("FabFilter (FABFILTER_VST3_PATH)", 3);
    chainBox_.addItem("Detect effects automatically", 4);
    chainBox_.setTitle("Plugin chain preset");
    chainBox_.setTooltip("Detect finds EQ, compression, saturation, distortion, modulation, delay and reverb. "
                         "The other choices fix the chain; Waves/FabFilter paths come from env vars only.");
    chainBox_.setWantsKeyboardFocus(true);
    addAndMakeVisible(chainBox_);

    optimizerLabel_.setText("Optimizer", juce::dontSendNotification);
    optimizerLabel_.setTitle("Optimizer");
    optimizerLabel_.setColour(juce::Label::textColourId, pal.muted);
    addAndMakeVisible(optimizerLabel_);
    optimizerBox_.addItem("cmaes", 1);
    optimizerBox_.addItem("optuna", 2);
    optimizerBox_.addItem("random", 3);
    optimizerBox_.addItem("regressor", 4);
    optimizerBox_.setTitle("Optimizer");
    optimizerBox_.setTooltip("Search strategy used by the Python estimation bridge.");
    optimizerBox_.setWantsKeyboardFocus(true);
    addAndMakeVisible(optimizerBox_);

    embeddingLabel_.setText("Embedding", juce::dontSendNotification);
    embeddingLabel_.setTitle("Embedding");
    embeddingLabel_.setColour(juce::Label::textColourId, pal.muted);
    addAndMakeVisible(embeddingLabel_);
    embeddingBox_.addItem("mel_stats", 1);
    embeddingBox_.addItem("afx_rep", 2);
    embeddingBox_.addItem("clap", 3);
    embeddingBox_.setText(processor_.getEmbedding(), juce::dontSendNotification);
    embeddingBox_.onChange = [this] { processor_.setEmbedding(embeddingBox_.getText()); };
    embeddingBox_.setTitle("Embedding");
    embeddingBox_.setTooltip("Used only when the target is not the dry WAV processed.");
    embeddingBox_.setWantsKeyboardFocus(true);
    addAndMakeVisible(embeddingBox_);

    budgetLabel_.setText("Budget (trials)", juce::dontSendNotification);
    budgetLabel_.setTitle("Search budget");
    budgetLabel_.setColour(juce::Label::textColourId, pal.muted);
    addAndMakeVisible(budgetLabel_);
    budgetSlider_.setTextBoxStyle(juce::Slider::TextBoxRight, false, 56, 24);
    budgetSlider_.setSliderStyle(juce::Slider::LinearHorizontal);
    budgetSlider_.setTitle("Search budget");
    budgetSlider_.setTooltip("Number of optimizer trials (higher is slower). Host-automatable via APVTS.");
    budgetSlider_.setWantsKeyboardFocus(true);
    addAndMakeVisible(budgetSlider_);

    estimateButton_.getProperties().set("mpdPrimary", true);
    estimateButton_.setTitle("Estimate settings");
    estimateButton_.setTooltip("Run estimation on a background thread (audio stays pass-through).");
    estimateButton_.setWantsKeyboardFocus(true);
    simulateButton_.setTitle("Simulate offline");
    simulateButton_.setTooltip("Fill the results table without spawning Python.");
    simulateButton_.setWantsKeyboardFocus(true);
    addAndMakeVisible(estimateButton_);
    addAndMakeVisible(simulateButton_);
    exportButton_.setTitle("Export results as JSON");
    exportButton_.setWantsKeyboardFocus(true);
    addAndMakeVisible(exportButton_);
    exportButton_.addListener(this);
    estimateButton_.addListener(this);
    simulateButton_.addListener(this);

    statusLabel_.setText("Ready - audio is pass-through", juce::dontSendNotification);
    statusLabel_.setTitle("Estimation status");
    statusLabel_.setColour(juce::Label::textColourId, pal.ready);
    addAndMakeVisible(statusLabel_);

    resultsTable_.setColour(juce::ListBox::backgroundColourId, pal.surface);
    auto& header = resultsTable_.getHeader();
    header.setColour(juce::TableHeaderComponent::backgroundColourId, pal.surfaceRaised);
    header.setColour(juce::TableHeaderComponent::textColourId, pal.text);
    header.setColour(juce::TableHeaderComponent::outlineColourId, pal.border);
    // "Knob now" is where the knob stands, which is not the target's true setting.
    header.addColumn("Parameter", colParameter, 260);
    header.addColumn("Knob now", colTrue, 90);
    header.addColumn("Estimated", colEstimated, 100);
    header.addColumn("Change", colError, 80);
    header.addColumn("Non-ID", colNonId, 70);
    resultsTable_.setHeaderHeight(24);
    resultsTable_.setRowHeight(22);
    resultsTable_.setTitle("Estimation results");
    resultsTable_.setTooltip("Knob now and Change are 0-1 positions within each knob's range.");
    resultsTable_.setWantsKeyboardFocus(true);
    addAndMakeVisible(resultsTable_);

    // APVTS attachments: UI writes host params; audio thread reads atomics only.
    auto& apvts = processor_.getAPVTS();
    chainAttachment_ = std::make_unique<ComboAttachment>(apvts, MixingPluginDecoderProcessor::paramChain, chainBox_);
    optimizerAttachment_ = std::make_unique<ComboAttachment>(
        apvts, MixingPluginDecoderProcessor::paramOptimizer, optimizerBox_);
    budgetAttachment_ = std::make_unique<SliderAttachment>(
        apvts, MixingPluginDecoderProcessor::paramBudget, budgetSlider_);

    // Stable keyboard tab order for accessibility.
    loadDryButton_.setExplicitFocusOrder(1);
    loadTargetButton_.setExplicitFocusOrder(2);
    chainBox_.setExplicitFocusOrder(3);
    optimizerBox_.setExplicitFocusOrder(4);
    embeddingBox_.setExplicitFocusOrder(5);
    budgetSlider_.setExplicitFocusOrder(6);
    estimateButton_.setExplicitFocusOrder(7);
    simulateButton_.setExplicitFocusOrder(8);
    exportButton_.setExplicitFocusOrder(9);
    resultsTable_.setExplicitFocusOrder(10);

    setBusy(false);
}

MixingPluginDecoderEditor::~MixingPluginDecoderEditor()
{
    budgetAttachment_.reset();
    chainAttachment_.reset();
    optimizerAttachment_.reset();
    loadDryButton_.removeListener(this);
    loadTargetButton_.removeListener(this);
    estimateButton_.removeListener(this);
    simulateButton_.removeListener(this);
    exportButton_.removeListener(this);
    setLookAndFeel(nullptr);
}

void MixingPluginDecoderEditor::styleSectionLabel(juce::Label& label, const juce::String& text)
{
    label.setText(text, juce::dontSendNotification);
    label.getProperties().set("mpdSection", true);
    label.setJustificationType(juce::Justification::centredLeft);
    label.setTitle(text + " section");
    label.setColour(juce::Label::textColourId, lookAndFeel_.getPalette().accent);
    addAndMakeVisible(label);
}

void MixingPluginDecoderEditor::syncPathLabels()
{
    const auto session = processor_.getSession();
    if (session.dryWavPath.empty())
        dryPathLabel_.setText("Dry (unprocessed input): (none)", juce::dontSendNotification);
    else
        dryPathLabel_.setText("Dry (unprocessed input): " + juce::String(session.dryWavPath),
                              juce::dontSendNotification);

    if (session.targetWavPath.empty())
        targetPathLabel_.setText("Target (processed reference): (none)", juce::dontSendNotification);
    else
        targetPathLabel_.setText("Target (processed reference): " + juce::String(session.targetWavPath),
                                 juce::dontSendNotification);
}

void MixingPluginDecoderEditor::paint(juce::Graphics& g)
{
    const auto& pal = lookAndFeel_.getPalette();
    g.fillAll(pal.background);

    auto drawPanel = [&](juce::Rectangle<int> r)
    {
        g.setColour(pal.surface);
        g.fillRoundedRectangle(r.toFloat(), 10.0f);
        g.setColour(pal.border.withMultipliedAlpha(0.85f));
        g.drawRoundedRectangle(r.toFloat().reduced(0.5f), 10.0f, 1.0f);
    };

    drawPanel(sourcesPanel_);
    drawPanel(matchingPanel_);
    drawPanel(resultsPanel_);
}

void MixingPluginDecoderEditor::resized()
{
    auto area = getLocalBounds().reduced(16);

    auto header = area.removeFromTop(52);
    auto versionCol = header.removeFromRight(72);
    versionLabel_.setBounds(versionCol.removeFromTop(24));
    title_.setBounds(header.removeFromTop(28));
    subtitle_.setBounds(header);

    area.removeFromTop(10);

    // Proportional panels so host scale / resize keep hierarchy readable.
    const int sourcesH = juce::jlimit(118, 150, area.getHeight() / 5);
    const int matchingH = juce::jlimit(212, 230, area.getHeight() / 3);
    sourcesPanel_ = area.removeFromTop(sourcesH);
    area.removeFromTop(10);
    matchingPanel_ = area.removeFromTop(matchingH);
    area.removeFromTop(10);
    resultsPanel_ = area;

    {
        auto s = sourcesPanel_.reduced(14, 10);
        sourcesSection_.setBounds(s.removeFromTop(18));
        s.removeFromTop(6);
        auto buttons = s.removeFromTop(32);
        const int gap = 10;
        const int half = (buttons.getWidth() - gap) / 2;
        loadDryButton_.setBounds(buttons.removeFromLeft(half));
        buttons.removeFromLeft(gap);
        loadTargetButton_.setBounds(buttons);
        s.removeFromTop(6);
        dryPathLabel_.setBounds(s.removeFromTop(20));
        targetPathLabel_.setBounds(s.removeFromTop(20));
    }

    {
        auto m = matchingPanel_.reduced(14, 10);
        matchingSection_.setBounds(m.removeFromTop(18));
        m.removeFromTop(4);

        auto labels = m.removeFromTop(18);
        const int gap = 10;
        const int chainW = juce::jmax(200, labels.getWidth() / 2);
        chainLabel_.setBounds(labels.removeFromLeft(chainW));
        labels.removeFromLeft(gap);
        const int optimizerW = (labels.getWidth() - gap) / 2;
        optimizerLabel_.setBounds(labels.removeFromLeft(optimizerW));
        labels.removeFromLeft(gap);
        embeddingLabel_.setBounds(labels);

        auto combos = m.removeFromTop(30);
        chainBox_.setBounds(combos.removeFromLeft(chainW));
        combos.removeFromLeft(gap);
        optimizerBox_.setBounds(combos.removeFromLeft(optimizerW));
        combos.removeFromLeft(gap);
        embeddingBox_.setBounds(combos);

        m.removeFromTop(8);
        budgetLabel_.setBounds(m.removeFromTop(18));
        budgetSlider_.setBounds(m.removeFromTop(28));
        m.removeFromTop(8);

        auto actions = m.removeFromTop(34);
        const int btnGap = 10;
        const int estimateW = juce::jmin(200, (actions.getWidth() - 2 * btnGap) / 3);
        estimateButton_.setBounds(actions.removeFromLeft(estimateW));
        actions.removeFromLeft(btnGap);
        simulateButton_.setBounds(actions.removeFromLeft(estimateW));
        actions.removeFromLeft(btnGap);
        exportButton_.setBounds(actions.removeFromLeft(estimateW));
        m.removeFromTop(4);
        statusLabel_.setBounds(m.removeFromTop(20));
    }

    {
        auto r = resultsPanel_.reduced(14, 10);
        resultsSection_.setBounds(r.removeFromTop(18));
        r.removeFromTop(6);
        resultsTable_.setBounds(r);
    }
}

void MixingPluginDecoderEditor::setBusy(bool busy)
{
    estimateButton_.setEnabled(!busy);
    simulateButton_.setEnabled(!busy);
    loadDryButton_.setEnabled(!busy);
    loadTargetButton_.setEnabled(!busy);
    chainBox_.setEnabled(!busy);
    optimizerBox_.setEnabled(!busy);
    embeddingBox_.setEnabled(!busy);
    exportButton_.setEnabled(!busy);
    budgetSlider_.setEnabled(!busy);

    const auto& pal = lookAndFeel_.getPalette();
    if (busy)
    {
        statusLabel_.setText("Estimating on background thread - audio stays pass-through",
                             juce::dontSendNotification);
        statusLabel_.setColour(juce::Label::textColourId, pal.busy);
    }
    else
    {
        statusLabel_.setText("Ready - audio is pass-through", juce::dontSendNotification);
        statusLabel_.setColour(juce::Label::textColourId, pal.ready);
    }
}

void MixingPluginDecoderEditor::chooseWav(bool dry)
{
    auto chooser = std::make_shared<juce::FileChooser>(
        dry ? "Select dry WAV (unprocessed input)" : "Select target WAV (processed reference)",
        juce::File(),
        "*.wav");
    const auto browserFlags = juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectFiles;
    chooser->launchAsync(browserFlags, [this, dry, chooser](const juce::FileChooser& fc)
    {
        auto file = fc.getResult();
        if (!file.existsAsFile())
            return;
        if (dry)
            processor_.setDryWavPath(file.getFullPathName());
        else
            processor_.setTargetWavPath(file.getFullPathName());
        syncPathLabels();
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

    if (button == &exportButton_)
    {
        exportResult();
        return;
    }

    // Budget / optimizer / chain come from APVTS attachments; sync into session before job.
    const bool simulate = (button == &simulateButton_);
    const auto session = processor_.getSession();
    if (!simulate && chainBox_.getSelectedId() == 4
        && (session.dryWavPath.empty() || session.targetWavPath.empty()))
    {
        statusLabel_.setText("Load a dry and a target WAV first", juce::dontSendNotification);
        statusLabel_.setColour(juce::Label::textColourId, lookAndFeel_.getPalette().busy);
        return;
    }
    setBusy(true);
    const bool queued = processor_.queueEstimation(simulate, [this](mpd::EstimationResult result)
    {
        setBusy(false);
        refreshResultsTable();
        if (!result.ok)
        {
            statusLabel_.setText("Estimation failed: " + juce::String(result.error),
                                 juce::dontSendNotification);
            statusLabel_.setColour(juce::Label::textColourId, lookAndFeel_.getPalette().danger);
        }
        else
            statusLabel_.setText(result.summary.empty()
                                     ? "Done - best_loss=" + juce::String(result.bestLoss, 4)
                                     : juce::String(result.summary),
                                 juce::dontSendNotification);
    });
    if (!queued)
    {
        setBusy(false);
        statusLabel_.setText("Estimation already running", juce::dontSendNotification);
        statusLabel_.setColour(juce::Label::textColourId, lookAndFeel_.getPalette().busy);
    }
}

void MixingPluginDecoderEditor::exportResult()
{
    auto chooser = std::make_shared<juce::FileChooser>(
        "Export estimation JSON",
        juce::File::getSpecialLocation(juce::File::userDocumentsDirectory)
            .getChildFile("mpd_estimate.json"),
        "*.json");
    const auto saveFlags = juce::FileBrowserComponent::saveMode
                       | juce::FileBrowserComponent::canSelectFiles
                       | juce::FileBrowserComponent::warnAboutOverwriting;
    chooser->launchAsync(saveFlags, [this, chooser](const juce::FileChooser& fc)
    {
        auto file = fc.getResult();
        if (file == juce::File())
            return;
        const bool written = file.replaceWithText(processor_.exportLastResultJson());
        statusLabel_.setText((written ? "Wrote " : "Could not write ") + file.getFullPathName(),
                             juce::dontSendNotification);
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
    if (wav.isEmpty() || !loadDryButton_.isEnabled())
        return;

    // Left half → dry, right half → target (analyzer-plugin convention).
    const bool dry = x < getWidth() / 2;
    const juce::File file(wav);
    if (dry)
        processor_.setDryWavPath(file.getFullPathName());
    else
        processor_.setTargetWavPath(file.getFullPathName());
    syncPathLabels();
    statusLabel_.setText((dry ? "Loaded dry: " : "Loaded target: ") + file.getFileName(),
                         juce::dontSendNotification);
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
    g.fillAll(rowIsSelected ? lookAndFeel_.getPalette().surfaceRaised : lookAndFeel_.getPalette().surface);
    g.setColour(lookAndFeel_.getPalette().border);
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
        case colParameter: text = row.label.empty() ? row.parameterKey : row.label; break;
        case colTrue: text = row.hasReference ? juce::String(row.trueNorm, 4) : juce::String("-"); break;
        case colEstimated: text = row.display.empty() ? juce::String(row.estimatedNorm, 4) : juce::String(row.display); break;
        case colError: text = row.hasReference ? juce::String(row.absError, 4) : juce::String("-"); break;
        case colNonId: text = row.nonIdentifiable ? "yes" : "no"; break;
        default: break;
    }
    g.setColour(row.nonIdentifiable ? lookAndFeel_.getPalette().muted : lookAndFeel_.getPalette().text);
    g.setFont(13.0f);
    g.drawText(text, 4, 0, width - 8, height, juce::Justification::centredLeft, true);
}

void MixingPluginDecoderEditor::refreshResultsTable()
{
    displayedResult_ = processor_.getLastResult();
    resultsTable_.updateContent();
    resultsTable_.repaint();
}
