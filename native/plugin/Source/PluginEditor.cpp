#include "PluginEditor.h"

namespace
{
constexpr auto kBg = 0xff12151c;
constexpr auto kPanel = 0xff2a3140;
constexpr auto kText = 0xffe8ecf4;
constexpr auto kMuted = 0xffa8b0c0;
constexpr auto kBusy = 0xfff0c674;
constexpr auto kReady = 0xff8fbc8f;
} // namespace

MixingPluginDecoderEditor::MixingPluginDecoderEditor(MixingPluginDecoderProcessor& p)
    : AudioProcessorEditor(&p)
    , processor_(p)
{
    setSize(720, 560);
    // Constrained resize (JUCE / host convention); corner grip for user resize.
    setResizable(true, true);
    setResizeLimits(560, 420, 1400, 1000);

    title_.setText("Mixing Plugin Decoder", juce::dontSendNotification);
    title_.setFont(juce::FontOptions(22.0f, juce::Font::bold));
    title_.setJustificationType(juce::Justification::centredLeft);
    title_.setTitle("Plugin title");
    addAndMakeVisible(title_);

    versionLabel_.setText("v" + processor_.getPluginVersion(), juce::dontSendNotification);
    versionLabel_.setJustificationType(juce::Justification::centredRight);
    versionLabel_.setTitle("Plugin version");
    addAndMakeVisible(versionLabel_);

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

    chainLabel_.setText("Chain", juce::dontSendNotification);
    chainLabel_.setTitle("Plugin chain");
    addAndMakeVisible(chainLabel_);
    chainBox_.addItem("Pedalboard (tests)", 1);
    chainBox_.addItem("Waves (WAVES_VST3_PATH)", 2);
    chainBox_.addItem("FabFilter (FABFILTER_VST3_PATH)", 3);
    chainBox_.setTitle("Plugin chain preset");
    chainBox_.setTooltip("Pedalboard for tests; Waves/FabFilter paths come from env vars only.");
    chainBox_.setWantsKeyboardFocus(true);
    addAndMakeVisible(chainBox_);

    optimizerLabel_.setText("Optimizer", juce::dontSendNotification);
    optimizerLabel_.setTitle("Optimizer");
    addAndMakeVisible(optimizerLabel_);
    optimizerBox_.addItem("cmaes", 1);
    optimizerBox_.addItem("optuna", 2);
    optimizerBox_.addItem("random", 3);
    optimizerBox_.setTitle("Optimizer");
    optimizerBox_.setTooltip("Search strategy used by the Python estimation bridge.");
    optimizerBox_.setWantsKeyboardFocus(true);
    addAndMakeVisible(optimizerBox_);

    budgetLabel_.setText("Budget", juce::dontSendNotification);
    budgetLabel_.setTitle("Search budget");
    addAndMakeVisible(budgetLabel_);
    budgetSlider_.setRange(8, 256, 1);
    budgetSlider_.setTextBoxStyle(juce::Slider::TextBoxRight, false, 60, 22);
    budgetSlider_.setSliderStyle(juce::Slider::LinearHorizontal);
    budgetSlider_.setTitle("Search budget");
    budgetSlider_.setTooltip("Number of optimizer trials (higher is slower). Host-automatable via APVTS.");
    budgetSlider_.setWantsKeyboardFocus(true);
    addAndMakeVisible(budgetSlider_);

    estimateButton_.setTitle("Estimate settings");
    estimateButton_.setTooltip("Run estimation on a background thread (audio stays pass-through).");
    estimateButton_.setWantsKeyboardFocus(true);
    simulateButton_.setTitle("Simulate offline");
    simulateButton_.setTooltip("Fill the results table without spawning Python.");
    simulateButton_.setWantsKeyboardFocus(true);
    addAndMakeVisible(estimateButton_);
    addAndMakeVisible(simulateButton_);
    estimateButton_.addListener(this);
    simulateButton_.addListener(this);

    dryPathLabel_.setTitle("Dry WAV path (unprocessed input)");
    targetPathLabel_.setTitle("Target WAV path (processed reference)");
    statusLabel_.setText("Ready — audio is pass-through", juce::dontSendNotification);
    statusLabel_.setTitle("Estimation status");
    addAndMakeVisible(dryPathLabel_);
    addAndMakeVisible(targetPathLabel_);
    addAndMakeVisible(statusLabel_);
    syncPathLabels();

    results_.setMultiLine(true);
    results_.setReadOnly(true);
    results_.setFont(juce::FontOptions(juce::Font::getDefaultMonospacedFontName(), 13.0f, juce::Font::plain));
    results_.setTitle("Estimation results");
    results_.setText("Estimated settings appear here (true vs estimated when available).\n"
                     "Non-identifiable parameters are flagged and not treated as failures.\n"
                     "Estimation runs on a background thread; audio stays pass-through.\n"
                     "Dry WAV = unprocessed input; target WAV = processed reference.\n");
    results_.setWantsKeyboardFocus(true);
    addAndMakeVisible(results_);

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
    budgetSlider_.setExplicitFocusOrder(5);
    estimateButton_.setExplicitFocusOrder(6);
    simulateButton_.setExplicitFocusOrder(7);
    results_.setExplicitFocusOrder(8);

    applyControlColours();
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

void MixingPluginDecoderEditor::applyControlColours()
{
    const auto text = juce::Colour(kText);
    const auto muted = juce::Colour(kMuted);

    title_.setColour(juce::Label::textColourId, text);
    versionLabel_.setColour(juce::Label::textColourId, muted);
    chainLabel_.setColour(juce::Label::textColourId, muted);
    optimizerLabel_.setColour(juce::Label::textColourId, muted);
    budgetLabel_.setColour(juce::Label::textColourId, muted);
    dryPathLabel_.setColour(juce::Label::textColourId, muted);
    targetPathLabel_.setColour(juce::Label::textColourId, muted);

    results_.setColour(juce::TextEditor::backgroundColourId, juce::Colour(0xff1a1f2a));
    results_.setColour(juce::TextEditor::outlineColourId, juce::Colour(0xff3a4254));
    results_.setColour(juce::TextEditor::textColourId, text);
}

void MixingPluginDecoderEditor::paint(juce::Graphics& g)
{
    g.fillAll(juce::Colour(kBg));
    g.setColour(juce::Colour(kPanel));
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

    auto labelRow = area.removeFromTop(18);
    chainLabel_.setBounds(labelRow.removeFromLeft(260));
    labelRow.removeFromLeft(8);
    optimizerLabel_.setBounds(labelRow.removeFromLeft(120));
    area.removeFromTop(2);

    auto row2 = area.removeFromTop(28);
    chainBox_.setBounds(row2.removeFromLeft(260));
    row2.removeFromLeft(8);
    optimizerBox_.setBounds(row2.removeFromLeft(120));
    area.removeFromTop(6);
    budgetLabel_.setBounds(area.removeFromTop(18));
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
    loadDryButton_.setEnabled(!busy);
    loadTargetButton_.setEnabled(!busy);
    chainBox_.setEnabled(!busy);
    optimizerBox_.setEnabled(!busy);
    budgetSlider_.setEnabled(!busy);

    if (busy)
    {
        statusLabel_.setText("Estimating on background thread — audio stays pass-through",
                             juce::dontSendNotification);
        statusLabel_.setColour(juce::Label::textColourId, juce::Colour(kBusy));
    }
    else
    {
        statusLabel_.setText("Ready — audio is pass-through", juce::dontSendNotification);
        statusLabel_.setColour(juce::Label::textColourId, juce::Colour(kReady));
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

    // Budget / optimizer / chain come from APVTS attachments; sync into session before job.
    const bool simulate = (button == &simulateButton_);
    setBusy(true);
    const bool queued = processor_.queueEstimation(simulate, [this](mpd::EstimationResult result)
    {
        setBusy(false);
        refreshResultsTable();
        if (!result.ok)
        {
            results_.setText("Estimation failed:\n" + juce::String(result.error),
                             juce::dontSendNotification);
            statusLabel_.setText("Estimation failed", juce::dontSendNotification);
            statusLabel_.setColour(juce::Label::textColourId, juce::Colours::indianred);
        }
    });
    if (!queued)
    {
        setBusy(false);
        statusLabel_.setText("Estimation already running", juce::dontSendNotification);
        statusLabel_.setColour(juce::Label::textColourId, juce::Colour(kBusy));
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
