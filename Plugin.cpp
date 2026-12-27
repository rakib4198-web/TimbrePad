#include <juce_audio_utils/juce_audio_utils.h>
#include <juce_dsp/juce_dsp.h>
using namespace juce;
using APVTS = AudioProcessorValueTreeState;
constexpr int P = 256;          // envelope curve points
constexpr float TOP = 12000.f;  // curve range, Hz
using Curve = std::array<std::atomic<float>, P>;

static float lookup(const float* a, int n, float x) {
    x = jlimit(0.f, n - 1.001f, x); int i = (int) x;
    return a[i] + (x - i) * (a[i + 1] - a[i]);
}
// Cepstral spectral envelope (natural log), bins 0..N/2
static void envelope(dsp::FFT& fft, const float* mag, float* env, int N, double sr) {
    std::array<dsp::Complex<float>, 4096> a, b;
    for (int i = 0; i < N; ++i) a[i] = { std::log(mag[i <= N/2 ? i : N-i] + 1e-6f), 0.f };
    fft.perform(a.data(), b.data(), true);
    int cut = (int) (sr / 500.0);
    for (int i = cut; i <= N - cut; ++i) b[i] = {};
    fft.perform(b.data(), a.data(), false);
    for (int i = 0; i <= N/2; ++i) env[i] = a[i].real();
}

struct Settings { float pitch, formant, bright, breath, match, morph; bool useA, useB; };

struct Engine {
    int order, N, hop, pos = 0; double sr = 48000; dsp::FFT fft;
    std::vector<float> in, out, win, data, mag, env, freq, last, acc, avg;
    Random rng;
    Engine(int o) : order(o), N(1 << o), hop(N / 4), fft(o), in(N), out(N), win(N), data(2*N),
        mag(N/2+1), env(N/2+1), freq(N/2+1), last(N/2+1), acc(N/2+1), avg(P) {
        for (int i = 0; i < N; ++i) win[i] = 0.5f - 0.5f * std::cos(MathConstants<float>::twoPi * i / N);
    }
    void reset() { for (auto* v : { &in, &out, &last, &acc, &avg }) std::fill(v->begin(), v->end(), 0.f); pos = 0; }

    float process(float x, float& dry, const Settings& s, const Curve& A, const Curve& B) {
        dry = in[pos]; in[pos] = x;
        float y = out[pos]; out[pos] = 0; pos = (pos + 1) % N;
        if (pos % hop == 0) frame(s, A, B);
        return y;
    }
    void frame(const Settings& s, const Curve& A, const Curve& B) {
        const float tp = MathConstants<float>::twoPi;
        for (int i = 0; i < N; ++i) data[i] = in[(pos + i) % N] * win[i];
        std::fill(data.begin() + N, data.end(), 0.f);
        fft.performRealOnlyForwardTransform(data.data());
        float energy = 0;
        for (int k = 0; k <= N/2; ++k) {
            float re = data[2*k], im = data[2*k+1], ph = std::atan2(im, re);
            mag[k] = std::hypot(re, im); energy += mag[k] * mag[k];
            float d = ph - last[k] - tp * k * hop / N; last[k] = ph;
            d -= tp * std::round(d / tp);
            freq[k] = k + d * N / (tp * hop);
        }
        envelope(fft, mag.data(), env.data(), N, sr);
        float binHz = (float) sr / N, step = TOP / (P - 1);
        float pr = std::pow(2.f, s.pitch / 12.f), fr = std::pow(2.f, s.formant / 12.f);
        // long-term average of the (formant-shifted) input, for reference matching
        float shape[P], mean = 0;
        for (int i = 0; i < P; ++i) { shape[i] = lookup(env.data(), N/2+1, i * step / fr / binHz); mean += shape[i] / P; }
        if (energy > 1.f) for (int i = 0; i < P; ++i) avg[i] += 0.04f * (shape[i] - mean - avg[i]);

        for (int j = 0; j <= N/2; ++j) {
            int k = roundToInt(j / pr);
            float m = 0, f = (float) j;
            if (k <= N/2) { f = freq[k] * pr;
                m = mag[k] * std::exp(lookup(env.data(), N/2+1, j / fr) - env[k]); }
            float hz = j * binHz, p = hz / step;
            float a = s.useA ? A[(int) jmin(p, P - 1.f)].load() : 0.f;
            float b = s.useB ? B[(int) jmin(p, P - 1.f)].load() : a;
            if (! s.useA) a = b;
            if ((s.useA || s.useB) && hz < TOP)
                m *= std::exp(jlimit(-2.f, 2.f, a + s.morph * (b - a) - lookup(avg.data(), P, p)) * s.match);
            m *= Decibels::decibelsToGain(jlimit(-18.f, 18.f, s.bright * std::log2(jmax(hz, 50.f) / 1000.f)));
            acc[j] = std::fmod(acc[j] + tp * hop / N * f, tp);
            auto z = std::polar(m, acc[j]);
            if (hz > 2000.f) z = z * (1.f - s.breath) + std::polar(m * s.breath, rng.nextFloat() * tp);
            data[2*j] = z.real(); data[2*j+1] = z.imag();
            if (j > 0 && j < N/2) { data[2*(N-j)] = z.real(); data[2*(N-j)+1] = -z.imag(); }
        }
        fft.performRealOnlyInverseTransform(data.data());
        for (int i = 0; i < N; ++i) out[(pos + i) % N] += data[i] * win[i] / 1.5f;
    }
};

struct Preset { float pitch, formant, bright, breath; };
static Preset preset(int i) {
    float g = -1.f + 2.f * (i % 8) / 7.f; int r = i / 8;
    return { g * 7.f, g * 3.5f, -3.f + 1.5f * r, (r % 3) * 0.12f };
}

class Proc : public AudioProcessor, private AsyncUpdater {
public:
    APVTS state { *this, nullptr, "STATE", layout() };
    Curve curveA {}, curveB {};
    std::atomic<bool> hasA { false }, hasB { false };
    Engine live { 11 }, hq { 12 };
    Engine* engine = &live;
    int program = 0;

    Proc() : AudioProcessor(BusesProperties().withInput("In", AudioChannelSet::stereo())
                                             .withOutput("Out", AudioChannelSet::stereo())) {}
    ~Proc() override { cancelPendingUpdate(); }
    static APVTS::ParameterLayout layout() {
        APVTS::ParameterLayout l;
        auto add = [&](const char* id, const char* name, float lo, float hi, float def) {
            l.add(std::make_unique<AudioParameterFloat>(ParameterID { id, 1 }, name, NormalisableRange<float>(lo, hi), def)); };
        add("pitch", "Pitch", -12, 12, 0); add("formant", "Formant", -7, 7, 0);
        add("bright", "Bright", -6, 6, 0); add("breath", "Breath", 0, 1, 0);
        add("match", "Match", 0, 1, 0.8f); add("morph", "Morph A-B", 0, 1, 0); add("mix", "Mix", 0, 1, 1);
        l.add(std::make_unique<AudioParameterChoice>(ParameterID { "mode", 1 }, "Mode", StringArray { "Live", "Quality" }, 0));
        return l;
    }
    float get(const char* id) { return state.getRawParameterValue(id)->load(); }
    void set(const char* id, float v) { auto* p = state.getParameter(id); p->setValueNotifyingHost(p->convertTo0to1(v)); }

    void prepareToPlay(double sr, int) override {
        live.sr = hq.sr = sr; live.reset(); hq.reset();
        engine = get("mode") > 0.5f ? &hq : &live; setLatencySamples(engine->N);
    }
    void handleAsyncUpdate() override { setLatencySamples(get("mode") > 0.5f ? hq.N : live.N); }
    void releaseResources() override {}
    bool isBusesLayoutSupported(const BusesLayout& l) const override {
        auto o = l.getMainOutputChannelSet();
        return o == l.getMainInputChannelSet() && (o == AudioChannelSet::mono() || o == AudioChannelSet::stereo());
    }
    void processBlock(AudioBuffer<float>& buf, MidiBuffer& midi) override {
        ScopedNoDenormals nd;
        for (const auto meta : midi) {   // CC1 morph, CC16 gender, CC17 brightness
            auto m = meta.getMessage(); if (! m.isController()) continue;
            float v = m.getControllerValue() / 127.f; int cc = m.getControllerNumber();
            if (cc == 1) set("morph", v);
            if (cc == 16) { set("pitch", (v*2-1) * 8); set("formant", (v*2-1) * 3.5f); }
            if (cc == 17) set("bright", (v*2-1) * 6);
        }
        auto* wanted = get("mode") > 0.5f ? &hq : &live;
        if (wanted != engine) { engine = wanted; engine->reset(); triggerAsyncUpdate(); }
        Settings s { get("pitch"), get("formant"), get("bright"), get("breath"), get("match"), get("morph"), hasA.load(), hasB.load() };
        float mix = get("mix"); int ch = buf.getNumChannels();
        for (int i = 0; i < buf.getNumSamples(); ++i) {
            float x = 0; for (int c = 0; c < ch; ++c) x += buf.getSample(c, i) / ch;
            float dry, wet = engine->process(x, dry, s, curveA, curveB);
            for (int c = 0; c < ch; ++c) buf.setSample(c, i, dry + mix * (wet - dry));
        }
    }
    bool analyse(const File& file, int slot) {
        AudioFormatManager fm; fm.registerBasicFormats();
        std::unique_ptr<AudioFormatReader> r(fm.createReaderFor(file));
        if (! r) return false;
        int len = (int) jmin(r->lengthInSamples, (int64) (r->sampleRate * 30));
        if (len < 4096) return false;
        AudioBuffer<float> b(1, len); r->read(&b, 0, len, 0, true, false);
        dsp::FFT fft(11); std::vector<float> d(4096), env(1025), sum(P, 0.f);
        float binHz = (float) r->sampleRate / 2048; int count = 0;
        for (int start = 0; start + 2048 <= len; start += 1024) {
            if (b.getRMSLevel(0, start, 2048) < 0.02f) continue;
            std::fill(d.begin(), d.end(), 0.f);
            for (int i = 0; i < 2048; ++i) d[i] = b.getSample(0, start + i) * (0.5f - 0.5f * std::cos(MathConstants<float>::twoPi * i / 2048));
            fft.performFrequencyOnlyForwardTransform(d.data());
            envelope(fft, d.data(), env.data(), 2048, r->sampleRate);
            for (int i = 0; i < P; ++i) sum[i] += lookup(env.data(), 1025, i * TOP / (P-1) / binHz);
            ++count;
        }
        if (count == 0) return false;
        float mean = 0; for (float v : sum) mean += v / (count * P);
        for (int i = 0; i < P; ++i) (slot ? curveB : curveA)[i] = sum[i] / count - mean;
        (slot ? hasB : hasA) = true;
        return true;
    }
    int getNumPrograms() override { return 40; }
    int getCurrentProgram() override { return program; }
    const String getProgramName(int i) override {
        static const char* tone[] { "Velvet", "Warm", "Natural", "Clear", "Glass" };
        return String(tone[i / 8]) + " " + String(i % 8 + 1);
    }
    void setCurrentProgram(int i) override {
        program = i; auto p = preset(i);
        set("pitch", p.pitch); set("formant", p.formant); set("bright", p.bright); set("breath", p.breath);
    }
    void changeProgramName(int, const String&) override {}
    void getStateInformation(MemoryBlock& dest) override {
        auto t = state.copyState(); t.setProperty("program", program, nullptr);
        auto save = [&](const char* key, Curve& c, bool has) {
            StringArray v; if (has) for (auto& x : c) v.add(String(x.load()));
            t.setProperty(key, v.joinIntoString(","), nullptr); };
        save("a", curveA, hasA); save("b", curveB, hasB);
        if (auto xml = t.createXml()) copyXmlToBinary(*xml, dest);
    }
    void setStateInformation(const void* data, int size) override {
        auto xml = getXmlFromBinary(data, size); if (! xml) return;
        auto t = ValueTree::fromXml(*xml); program = t.getProperty("program", 0);
        auto load = [&](const char* key, Curve& c, std::atomic<bool>& has) {
            auto v = StringArray::fromTokens(t[key].toString(), ",", ""); has = v.size() == P;
            if (has) for (int i = 0; i < P; ++i) c[i] = v[i].getFloatValue(); };
        load("a", curveA, hasA); load("b", curveB, hasB);
        state.replaceState(t);
    }
    const String getName() const override { return "TimbrePad"; }
    bool acceptsMidi() const override { return true; }
    bool producesMidi() const override { return false; }
    double getTailLengthSeconds() const override { return 0.1; }
    bool hasEditor() const override { return true; }
    AudioProcessorEditor* createEditor() override;
};

// Gender (x) / brightness (y) voice generator
struct Pad : Component {
    Proc& p; Pad(Proc& pr) : p(pr) {}
    void paint(Graphics& g) override {
        auto r = getLocalBounds().toFloat();
        g.setGradientFill(ColourGradient(Colour(0xff3566d6), r.getX(), 0, Colour(0xffe0569b), r.getRight(), 0, false));
        g.fillRoundedRectangle(r, 12);
        g.setGradientFill(ColourGradient(Colours::white.withAlpha(.35f), 0, 0, Colours::black.withAlpha(.5f), 0, r.getBottom(), false));
        g.fillRoundedRectangle(r, 12);
        float x = (p.get("formant") / 7.f + .5f * 0 + 1) * .5f, y = .5f - p.get("bright") / 12.f;
        g.setColour(Colours::white); g.drawEllipse(x * r.getWidth() - 9, y * r.getHeight() - 9, 18, 18, 3);
        g.drawText("Masculine", getLocalBounds().reduced(8), Justification::bottomLeft);
        g.drawText("Feminine", getLocalBounds().reduced(8), Justification::bottomRight);
        g.drawText("Bright", getLocalBounds().reduced(8), Justification::centredTop);
    }
    void mouseDown(const MouseEvent& e) override { mouseDrag(e); }
    void mouseDrag(const MouseEvent& e) override {
        float x = jlimit(0.f, 1.f, e.position.x / getWidth()) * 2 - 1;
        float y = jlimit(0.f, 1.f, e.position.y / getHeight());
        p.set("formant", x * 7); p.set("pitch", x * 12); p.set("bright", (.5f - y) * 12);
    }
};

class Editor : public AudioProcessorEditor, public FileDragAndDropTarget, private Timer {
    Proc& p; Pad pad { p };
    ApplicationProperties props;
    ComboBox presets, themes, mode;
    TextButton random { "Randomize" };
    std::array<Slider, 7> knobs; std::array<Label, 7> labels;
    std::vector<std::unique_ptr<APVTS::SliderAttachment>> att;
    std::unique_ptr<APVTS::ComboBoxAttachment> modeAtt;
    Rectangle<int> drop; Colour bg, panel, ink, accent;
    String message { "Drop dry vocal here: left = A, right = B" };
public:
    Editor(Proc& pr) : AudioProcessorEditor(pr), p(pr) {
        PropertiesFile::Options o; o.applicationName = "TimbrePad"; o.filenameSuffix = "settings";
        o.folderName = "TimbrePad"; o.osxLibrarySubFolder = "Application Support";
        props.setStorageParameters(o);
        for (auto* c : std::initializer_list<Component*> { &pad, &presets, &themes, &mode, &random }) addAndMakeVisible(c);
        for (int i = 0; i < 40; ++i) presets.addItem(p.getProgramName(i), i + 1);
        presets.setSelectedId(p.program + 1, dontSendNotification);
        presets.onChange = [this] { p.setCurrentProgram(presets.getSelectedId() - 1); };
        random.onClick = [this] { auto& r = Random::getSystemRandom(); float g = r.nextFloat() * 2 - 1;
            p.set("pitch", g * 9); p.set("formant", g * 5); p.set("bright", r.nextFloat() * 8 - 4); p.set("breath", r.nextFloat() * .4f); };
        mode.addItemList({ "Live", "Quality" }, 1);
        modeAtt = std::make_unique<APVTS::ComboBoxAttachment>(p.state, "mode", mode);
        const char* ids[] { "pitch", "formant", "bright", "breath", "match", "morph", "mix" };
        for (int i = 0; i < 7; ++i) {
            knobs[i].setSliderStyle(Slider::RotaryHorizontalVerticalDrag);
            knobs[i].setTextBoxStyle(Slider::TextBoxBelow, false, 60, 16);
            addAndMakeVisible(knobs[i]); addAndMakeVisible(labels[i]);
            labels[i].setText(p.state.getParameter(ids[i])->getName(20), dontSendNotification);
            labels[i].setJustificationType(Justification::centred);
            att.push_back(std::make_unique<APVTS::SliderAttachment>(p.state, ids[i], knobs[i]));
            knobs[i].setNumDecimalPlacesToDisplay(2);
        }
        themes.addItemList({ "Midnight", "Daylight", "Neon" }, 1);
        themes.onChange = [this] { applyTheme(); };
        auto* s = props.getUserSettings();
        themes.setSelectedId(s->getIntValue("theme", 1), dontSendNotification);
        int w = s->getIntValue("w", 820), h = s->getIntValue("h", 540);
        setResizable(true, true); setResizeLimits(680, 460, 1600, 1100);
        setSize(w, h); applyTheme(); startTimerHz(20);
    }
    void applyTheme() {
        int t = jmax(1, themes.getSelectedId()) - 1;
        const uint32 c[3][4] { { 0xff14161c, 0xff20242e, 0xffe8eaf0, 0xff5cc8ff },
                               { 0xffeef0f4, 0xffffffff, 0xff20242e, 0xff3566d6 },
                               { 0xff0d0618, 0xff1c0f30, 0xfff4e9ff, 0xffff4fd8 } };
        bg = Colour(c[t][0]); panel = Colour(c[t][1]); ink = Colour(c[t][2]); accent = Colour(c[t][3]);
        for (auto& k : knobs) { k.setColour(Slider::rotarySliderFillColourId, accent); k.setColour(Slider::thumbColourId, accent);
            k.setColour(Slider::textBoxTextColourId, ink); }
        for (auto& l : labels) l.setColour(Label::textColourId, ink);
        props.getUserSettings()->setValue("theme", t + 1); repaint();
    }
    void resized() override {
        auto r = getLocalBounds().reduced(12);
        auto top = r.removeFromTop(30);
        themes.setBounds(top.removeFromRight(120)); mode.setBounds(top.removeFromRight(110).reduced(6, 0));
        random.setBounds(top.removeFromRight(100)); presets.setBounds(top.removeFromRight(180).reduced(6, 0));
        auto row = r.removeFromBottom(110); int w = row.getWidth() / 7;
        for (int i = 0; i < 7; ++i) { auto c = row.removeFromLeft(w); labels[i].setBounds(c.removeFromTop(20)); knobs[i].setBounds(c); }
        r.reduce(0, 10);
        pad.setBounds(r.removeFromLeft(r.getWidth() / 2).withTrimmedRight(6));
        drop = r.withTrimmedLeft(6);
        props.getUserSettings()->setValue("w", getWidth()); props.getUserSettings()->setValue("h", getHeight());
    }
    void paint(Graphics& g) override {
        g.fillAll(bg); g.setColour(ink); g.setFont(22.f);
        g.drawText("TimbrePad", 14, 8, 140, 26, Justification::centredLeft);
        g.setFont(12.f); g.drawText("Developer: Rakib Rafi Music", 14, 33, 220, 16, Justification::centredLeft);
        g.setColour(panel); g.fillRoundedRectangle(drop.toFloat(), 12);
        auto plot = [&](Curve& c, Colour col) {
            Path path;
            for (int i = 0; i < P; ++i) {
                float x = drop.getX() + drop.getWidth() * i / (P - 1.f);
                float y = drop.getCentreY() - jlimit(-4.f, 4.f, c[i].load()) * drop.getHeight() / 9.f;
                i == 0 ? path.startNewSubPath(x, y) : path.lineTo(x, y);
            }
            g.setColour(col); g.strokePath(path, PathStrokeType(2.5f));
        };
        if (p.hasA) plot(p.curveA, accent);
        if (p.hasB) plot(p.curveB, Colours::orange);
        g.setColour(ink); g.setFont(14.f); g.drawText(message, drop.reduced(8), Justification::centredTop);
    }
    bool isInterestedInFileDrag(const StringArray& f) override { return File(f[0]).hasFileExtension("wav;aif;aiff;flac;mp3"); }
    void filesDropped(const StringArray& f, int x, int) override {
        int slot = x > drop.getCentreX() ? 1 : 0;
        message = p.analyse(File(f[0]), slot) ? String(slot ? "B: " : "A: ") + File(f[0]).getFileName()
                                              : "Could not analyse that file";
        repaint();
    }
    void timerCallback() override { pad.repaint(); }
};
AudioProcessorEditor* Proc::createEditor() { return new Editor(*this); }
AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new Proc(); }
