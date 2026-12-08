#pragma once

#include <juce_gui_basics/juce_gui_basics.h>

/** Custom LookAndFeel for Mixing Plugin Decoder — colours and widget chrome only. */
class LookAndFeel_MPD final : public juce::LookAndFeel_V4
{
public:
    struct Palette
    {
        juce::Colour background { 0xff0e1218 };
        juce::Colour surface { 0xff1a222d };
        juce::Colour surfaceRaised { 0xff232d3b };
        juce::Colour border { 0xff3a4658 };
        juce::Colour text { 0xfff0f3f8 };
        juce::Colour muted { 0xff9aa6b8 };
        juce::Colour accent { 0xff3db8a0 };
        juce::Colour accentDim { 0xff2a8f7c };
        juce::Colour ready { 0xff6fcf97 };
        juce::Colour busy { 0xffe8b84a };
        juce::Colour danger { 0xffe07070 };
        juce::Colour track { 0xff2c3645 };
    };

    LookAndFeel_MPD();

    const Palette& getPalette() const noexcept { return palette_; }

    void drawButtonBackground(juce::Graphics& g,
                              juce::Button& button,
                              const juce::Colour& backgroundColour,
                              bool shouldDrawButtonAsHighlighted,
                              bool shouldDrawButtonAsDown) override;

    void drawButtonText(juce::Graphics& g,
                        juce::TextButton& button,
                        bool shouldDrawButtonAsHighlighted,
                        bool shouldDrawButtonAsDown) override;

    void drawComboBox(juce::Graphics& g,
                      int width,
                      int height,
                      bool isButtonDown,
                      int buttonX,
                      int buttonY,
                      int buttonW,
                      int buttonH,
                      juce::ComboBox& box) override;

    void positionComboBoxText(juce::ComboBox& box, juce::Label& label) override;

    void drawPopupMenuBackground(juce::Graphics& g, int width, int height) override;

    void drawPopupMenuItem(juce::Graphics& g,
                           const juce::Rectangle<int>& area,
                           bool isSeparator,
                           bool isActive,
                           bool isHighlighted,
                           bool isTicked,
                           bool hasSubMenu,
                           const juce::String& text,
                           const juce::String& shortcutKeyText,
                           const juce::Drawable* icon,
                           const juce::Colour* textColour) override;

    void drawLinearSlider(juce::Graphics& g,
                          int x,
                          int y,
                          int width,
                          int height,
                          float sliderPos,
                          float minSliderPos,
                          float maxSliderPos,
                          const juce::Slider::SliderStyle style,
                          juce::Slider& slider) override;

    void fillTextEditorBackground(juce::Graphics& g, int width, int height, juce::TextEditor& editor) override;
    void drawTextEditorOutline(juce::Graphics& g, int width, int height, juce::TextEditor& editor) override;

    juce::Font getLabelFont(juce::Label& label) override;
    juce::Font getTextButtonFont(juce::TextButton& button, int buttonHeight) override;
    juce::Font getComboBoxFont(juce::ComboBox& box) override;

private:
    Palette palette_;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(LookAndFeel_MPD)
};
