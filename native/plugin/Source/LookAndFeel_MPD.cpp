#include "LookAndFeel_MPD.h"

LookAndFeel_MPD::LookAndFeel_MPD()
{
    setColour(juce::ResizableWindow::backgroundColourId, palette_.background);
    setColour(juce::Label::textColourId, palette_.text);
    setColour(juce::Label::textWhenEditingColourId, palette_.text);
    setColour(juce::TextButton::buttonColourId, palette_.surfaceRaised);
    setColour(juce::TextButton::buttonOnColourId, palette_.accentDim);
    setColour(juce::TextButton::textColourOffId, palette_.text);
    setColour(juce::TextButton::textColourOnId, palette_.text);
    setColour(juce::ComboBox::backgroundColourId, palette_.surfaceRaised);
    setColour(juce::ComboBox::outlineColourId, palette_.border);
    setColour(juce::ComboBox::textColourId, palette_.text);
    setColour(juce::ComboBox::arrowColourId, palette_.muted);
    setColour(juce::ComboBox::focusedOutlineColourId, palette_.accent);
    setColour(juce::PopupMenu::backgroundColourId, palette_.surface);
    setColour(juce::PopupMenu::textColourId, palette_.text);
    setColour(juce::PopupMenu::highlightedBackgroundColourId, palette_.accentDim);
    setColour(juce::PopupMenu::highlightedTextColourId, palette_.text);
    setColour(juce::Slider::backgroundColourId, palette_.track);
    setColour(juce::Slider::trackColourId, palette_.accent);
    setColour(juce::Slider::thumbColourId, palette_.text);
    setColour(juce::Slider::textBoxTextColourId, palette_.text);
    setColour(juce::Slider::textBoxBackgroundColourId, palette_.surfaceRaised);
    setColour(juce::Slider::textBoxOutlineColourId, palette_.border);
    setColour(juce::TextEditor::backgroundColourId, palette_.surface);
    setColour(juce::TextEditor::textColourId, palette_.text);
    setColour(juce::TextEditor::outlineColourId, palette_.border);
    setColour(juce::TextEditor::focusedOutlineColourId, palette_.accent);
    setColour(juce::TextEditor::highlightColourId, palette_.accentDim);
    setColour(juce::CaretComponent::caretColourId, palette_.accent);
    setColour(juce::ScrollBar::thumbColourId, palette_.border);
}

void LookAndFeel_MPD::drawButtonBackground(juce::Graphics& g,
                                           juce::Button& button,
                                           const juce::Colour& backgroundColour,
                                           bool shouldDrawButtonAsHighlighted,
                                           bool shouldDrawButtonAsDown)
{
    auto bounds = button.getLocalBounds().toFloat().reduced(0.5f);
    const float radius = 6.0f;
    const bool primary = static_cast<bool>(button.getProperties()["mpdPrimary"]);
    const bool enabled = button.isEnabled();

    juce::Colour fill = primary ? palette_.accent : backgroundColour;
    if (!enabled)
        fill = fill.withMultipliedAlpha(0.45f);
    else if (shouldDrawButtonAsDown)
        fill = fill.darker(0.18f);
    else if (shouldDrawButtonAsHighlighted)
        fill = fill.brighter(0.12f);

    g.setColour(fill);
    g.fillRoundedRectangle(bounds, radius);

    g.setColour(primary ? palette_.accentDim.brighter(0.05f) : palette_.border);
    g.drawRoundedRectangle(bounds, radius, 1.0f);
}

void LookAndFeel_MPD::drawButtonText(juce::Graphics& g,
                                     juce::TextButton& button,
                                     bool /*shouldDrawButtonAsHighlighted*/,
                                     bool /*shouldDrawButtonAsDown*/)
{
    const bool primary = static_cast<bool>(button.getProperties()["mpdPrimary"]);
    auto font = getTextButtonFont(button, button.getHeight());
    g.setFont(font);
    g.setColour(primary && button.isEnabled() ? juce::Colour(0xff0e1218) : palette_.text.withMultipliedAlpha(button.isEnabled() ? 1.0f : 0.5f));

    auto bounds = button.getLocalBounds().reduced(4, 2);
    g.drawFittedText(button.getButtonText(), bounds, juce::Justification::centred, 1);
}

void LookAndFeel_MPD::drawComboBox(juce::Graphics& g,
                                   int width,
                                   int height,
                                   bool /*isButtonDown*/,
                                   int /*buttonX*/,
                                   int /*buttonY*/,
                                   int /*buttonW*/,
                                   int /*buttonH*/,
                                   juce::ComboBox& box)
{
    auto bounds = juce::Rectangle<float>(0.0f, 0.0f, (float) width, (float) height).reduced(0.5f);
    const float radius = 6.0f;

    g.setColour(box.findColour(juce::ComboBox::backgroundColourId));
    g.fillRoundedRectangle(bounds, radius);

    g.setColour(box.hasKeyboardFocus(true) ? palette_.accent : box.findColour(juce::ComboBox::outlineColourId));
    g.drawRoundedRectangle(bounds, radius, 1.0f);

    const float arrowSize = 8.0f;
    auto arrowZone = juce::Rectangle<float>((float) width - 28.0f, 0.0f, 20.0f, (float) height);
    juce::Path arrow;
    arrow.addTriangle(arrowZone.getCentreX() - arrowSize * 0.5f,
                      arrowZone.getCentreY() - 2.0f,
                      arrowZone.getCentreX() + arrowSize * 0.5f,
                      arrowZone.getCentreY() - 2.0f,
                      arrowZone.getCentreX(),
                      arrowZone.getCentreY() + 4.0f);
    g.setColour(box.findColour(juce::ComboBox::arrowColourId).withMultipliedAlpha(box.isEnabled() ? 1.0f : 0.4f));
    g.fillPath(arrow);
}

void LookAndFeel_MPD::positionComboBoxText(juce::ComboBox& box, juce::Label& label)
{
    label.setBounds(10, 1, box.getWidth() - 36, box.getHeight() - 2);
    label.setFont(getComboBoxFont(box));
}

void LookAndFeel_MPD::drawPopupMenuBackground(juce::Graphics& g, int width, int height)
{
    g.fillAll(palette_.surface);
    g.setColour(palette_.border);
    g.drawRect(0, 0, width, height, 1);
}

void LookAndFeel_MPD::drawPopupMenuItem(juce::Graphics& g,
                                        const juce::Rectangle<int>& area,
                                        bool isSeparator,
                                        bool isActive,
                                        bool isHighlighted,
                                        bool isTicked,
                                        bool /*hasSubMenu*/,
                                        const juce::String& text,
                                        const juce::String& /*shortcutKeyText*/,
                                        const juce::Drawable* /*icon*/,
                                        const juce::Colour* /*textColourToUse*/)
{
    if (isSeparator)
    {
        auto r = area.reduced(8, 0).withHeight(1).withY(area.getCentreY());
        g.setColour(palette_.border);
        g.fillRect(r);
        return;
    }

    auto r = area.reduced(1);
    if (isHighlighted && isActive)
    {
        g.setColour(palette_.accentDim);
        g.fillRoundedRectangle(r.toFloat(), 4.0f);
    }

    g.setColour(isActive ? palette_.text : palette_.muted);
    g.setFont(juce::FontOptions(14.0f));
    auto textArea = area.reduced(12, 0);
    if (isTicked)
        textArea.removeFromLeft(14);
    g.drawFittedText(text, textArea, juce::Justification::centredLeft, 1);

    if (isTicked)
    {
        g.setColour(palette_.accent);
        g.fillEllipse((float) area.getX() + 8.0f, (float) area.getCentreY() - 3.0f, 6.0f, 6.0f);
    }
}

void LookAndFeel_MPD::drawLinearSlider(juce::Graphics& g,
                                       int x,
                                       int y,
                                       int width,
                                       int height,
                                       float sliderPos,
                                       float /*minSliderPos*/,
                                       float /*maxSliderPos*/,
                                       const juce::Slider::SliderStyle /*style*/,
                                       juce::Slider& slider)
{
    auto trackBounds = juce::Rectangle<float>((float) x, (float) y + (float) height * 0.5f - 3.0f, (float) width, 6.0f);
    g.setColour(palette_.track);
    g.fillRoundedRectangle(trackBounds, 3.0f);

    auto filled = trackBounds.withWidth(juce::jmax(6.0f, sliderPos - (float) x));
    g.setColour(slider.isEnabled() ? palette_.accent : palette_.muted);
    g.fillRoundedRectangle(filled, 3.0f);

    const float thumbR = 8.0f;
    g.setColour(slider.isEnabled() ? palette_.text : palette_.muted);
    g.fillEllipse(sliderPos - thumbR, (float) y + (float) height * 0.5f - thumbR, thumbR * 2.0f, thumbR * 2.0f);
    g.setColour(palette_.accentDim);
    g.drawEllipse(sliderPos - thumbR, (float) y + (float) height * 0.5f - thumbR, thumbR * 2.0f, thumbR * 2.0f, 1.5f);
}

void LookAndFeel_MPD::fillTextEditorBackground(juce::Graphics& g, int width, int height, juce::TextEditor& editor)
{
    g.setColour(editor.findColour(juce::TextEditor::backgroundColourId));
    g.fillRoundedRectangle(0.0f, 0.0f, (float) width, (float) height, 8.0f);
}

void LookAndFeel_MPD::drawTextEditorOutline(juce::Graphics& g, int width, int height, juce::TextEditor& editor)
{
    const bool focused = editor.hasKeyboardFocus(true) && !editor.isReadOnly();
    g.setColour(focused ? palette_.accent : editor.findColour(juce::TextEditor::outlineColourId));
    g.drawRoundedRectangle(0.5f, 0.5f, (float) width - 1.0f, (float) height - 1.0f, 8.0f, focused ? 1.5f : 1.0f);
}

juce::Font LookAndFeel_MPD::getLabelFont(juce::Label& label)
{
    if (static_cast<bool>(label.getProperties()["mpdSection"]))
        return juce::FontOptions(12.0f, juce::Font::bold);
    if (static_cast<bool>(label.getProperties()["mpdTitle"]))
        return juce::FontOptions(22.0f, juce::Font::bold);
    if (static_cast<bool>(label.getProperties()["mpdSubtitle"]))
        return juce::FontOptions(12.5f);
    return juce::FontOptions(13.5f);
}

juce::Font LookAndFeel_MPD::getTextButtonFont(juce::TextButton& /*button*/, int buttonHeight)
{
    return juce::FontOptions(juce::jlimit(13.0f, 15.0f, (float) buttonHeight * 0.42f));
}

juce::Font LookAndFeel_MPD::getComboBoxFont(juce::ComboBox& /*box*/)
{
    return juce::FontOptions(14.0f);
}
