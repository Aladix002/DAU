"""Build a short A4 PDF report from the outputs saved in lab5.ipynb.

Run the notebook first (Run All, then save), then:  python build_report.py
"""
import html
import os
import re
import shutil
import subprocess

import nbformat

HERE = os.path.dirname(os.path.abspath(__file__))
ANSI = re.compile(r"\x1b\[[0-9;]*m")


def load(name):
    nb = nbformat.read(os.path.join(HERE, name), as_version=4)
    return [c for c in nb.cells if c.cell_type == "code"]


def cell(code, snippet):
    return next(c for c in code if snippet in c.source)


def text_of(code, snippet):
    """Printed text (stdout) of the code cell containing `snippet`."""
    return ANSI.sub("", "".join(o.get("text", "") for o in cell(code, snippet).outputs if o.get("name") == "stdout"))


def images_of(code, snippet):
    return [o["data"]["image/png"] for o in cell(code, snippet).outputs if "image/png" in o.get("data", {})]


def summary(code, snippet, which=0):
    """Keras model.summary() of a cell as a compact text table."""
    plain = [ANSI.sub("", o["data"]["text/plain"]) for o in cell(code, snippet).outputs
             if o.get("output_type") == "display_data" and "text/plain" in o.get("data", {})]
    starts = [i for i, t in enumerate(plain) if "Layer (type)" in t]
    i = starts[which]
    rows = []
    for line in plain[i].splitlines():
        if not line.startswith("│"):
            continue
        name, shape, params = [p.strip() for p in line.strip("│").split("│")]
        if rows and not shape and not params:
            rows[-1][0] += " " + name
        else:
            rows.append([name, shape, params])
    rows = [r for r in rows if r[0] != "Layer (type)"]
    def short_name(n):                      # "conv2d_1 (Conv2D)" -> "Conv2D", "xception (Functional)" -> "xception"
        m = re.match(r"(\S+)\s*\((\w+)\)", re.sub(r"\s+", " ", n))
        return (m.group(1) if m.group(2) == "Functional" else m.group(2)) if m else n
    rows = [[short_name(r[0]), r[1].replace("None, ", "").replace("None", "-"), r[2]] for r in rows]
    w = [max(len(r[k]) for r in rows + [["Layer", "Output", "Params"]]) for k in range(3)]
    out = [f"{'Layer':{w[0]}}  {'Output':{w[1]}}  {'Params':>{w[2]}}"]
    out += [f"{r[0]:{w[0]}}  {r[1]:{w[1]}}  {r[2]:>{w[2]}}" for r in rows]
    total = next(t.strip() for t in plain[i:] if "Total params" in t)
    return "\n".join(out + [total])


SHORT = {"accuracy": "acc", "loss": "loss", "val_accuracy": "val_acc", "val_loss": "val_loss"}


def epochs(code, snippet, start=None, stop=None):
    """One compact line per epoch of a verbose=2 fit: 'Ep  1  acc ...  loss ...  val_acc ...  val_loss ...'."""
    lines = [l for l in text_of(code, snippet).splitlines() if "val_loss" in l and "step - " in l]
    out = []
    for i, l in enumerate(lines, 1):
        secs = re.search(r"- (\d+)s -", l)
        vals = dict(re.findall(r"(\w+): ([\d.e+-]+)", l.split("step - ", 1)[1]))
        cols = "  ".join(f"{SHORT[k]} {float(v):.3f}" for k, v in vals.items() if k in SHORT)
        out.append(f"Ep {i:2d}  {cols}")
    return "\n".join(out[start:stop])


img = lambda b, w="100%": f'<img src="data:image/png;base64,{b}" style="width:{w}">'
pre = lambda t: f"<pre>{html.escape(t.strip(chr(10)).rstrip())}</pre>"

CSS = """
@page { size: A4; margin: 12mm 14mm 13mm; }
body { font-family: Lato, "Helvetica Neue", Arial, sans-serif; font-size: 9pt; line-height: 1.38; color: #1F2937; margin: 0; }
.head { border-bottom: 2px solid #E07A2E; padding-bottom: 1.5mm; margin-bottom: 2.5mm; display: flex; justify-content: space-between; align-items: flex-end; }
h1 { font-size: 14pt; color: #16213A; margin: 0; }
.sub { font-size: 8pt; color: #6B7280; }
h2 { font-size: 10.5pt; color: #16213A; margin: 3mm 0 1.2mm; padding-left: 2mm; border-left: 3px solid #E07A2E; break-after: avoid; }
h3 { font-size: 9pt; color: #2F5F9E; margin: 2mm 0 0.8mm; break-after: avoid; }
p { margin: 0.8mm 0; } ul, ol { margin: 0.6mm 0; padding-left: 5mm; } li { margin: 0.4mm 0; }
b, strong { color: #16213A; }
pre { font-family: "DejaVu Sans Mono", monospace; font-size: 6.4pt; line-height: 1.25; background: #F4F6FA; border-left: 2px solid #2F5F9E; padding: 1.5mm 2mm; margin: 1mm 0; white-space: pre-wrap; break-inside: avoid; }
figure { margin: 1.5mm 0; break-inside: avoid; text-align: center; }
figure img { display: block; margin: 0 auto; }
figcaption { font-size: 7.5pt; color: #6B7280; margin-top: 0.8mm; }
table.res { border-collapse: collapse; width: 100%; font-size: 8pt; margin: 1.2mm 0; break-inside: avoid; }
table.res th { background: #16213A; color: #FFFFFF; text-align: left; padding: 1mm 1.6mm; font-weight: 600; }
table.res td { padding: 0.9mm 1.6mm; border-bottom: 0.5px solid #E5E7EB; }
table.res tr:nth-child(even) td { background: #F9FAFB; }
table.res tr.best td { background: #FBEBDD; font-weight: 600; }
.keys { display: flex; gap: 2.5mm; margin: 1.5mm 0 2mm; }
.key { flex: 1; border: 1px solid #E3DFD4; background: #FBFAF6; border-radius: 2mm; padding: 1.4mm 2.2mm; }
.key b { display: block; font-size: 13pt; color: #B4530F; line-height: 1.1; }
.key span { font-size: 7.5pt; color: #4B5563; }
.note { background: #EEF3FA; border-left: 3px solid #2F5F9E; padding: 1.5mm 2.5mm; margin: 1.5mm 0; break-inside: avoid; }
.cols { display: flex; gap: 4mm; } .cols > div { flex: 1; min-width: 0; }
.pb { break-before: page; }
table.res td.n, table.res th.n { text-align: right; font-variant-numeric: tabular-nums; }
table.res tr.grp td { background: #EEF3FA; color: #2F5F9E; font-weight: 600; font-size: 7.5pt; }
"""


def write_pdf(title, body, pdf_name):
    doc = f'<!doctype html><html><head><meta charset="utf-8"><title>{title}</title><style>{CSS}</style></head><body>{body}</body></html>'
    html_path = os.path.join(HERE, "_report.html")
    pdf_path = os.path.join(HERE, pdf_name)
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(doc)
    chrome = shutil.which("google-chrome") or shutil.which("chromium")
    subprocess.run([chrome, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf_path}", "file://" + html_path],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    os.remove(html_path)
    print("Report written:", pdf_path)


# ---------------------------------------------------------------- Lab 5 report
code = load("lab5.ipynb")
table_txt = text_of(code, "table = pd.DataFrame(results)").strip("\n").rstrip()
rnn_sum = summary(code, "deep_rnn_1 = run(")
bach_sum = summary(code, "bach_model = keras.Sequential")
bach_log = epochs(code, "history_bach = bach_model.fit(")
bach_end = "\n".join(l for l in text_of(code, "history_bach = bach_model.fit(").splitlines() if l.startswith(("training", "test")))
data_info = text_of(code, "train_ch, valid_ch, test_ch = load_chorales").splitlines()[0]
windows = text_of(code, "n_notes = int(max_note").strip()
gen = "\n".join(l for l in text_of(code, "def generate_chorale(").splitlines() if l.startswith("temperature"))
I = lambda s, k=0: images_of(code, s)[k]
acc = float(re.search(r"\[[\d.]+ ([\d.]+)\]", bach_end).group(1))
base_acc = float(re.search(r"accuracy: ([\d.]+)", windows).group(1))

# parse the printed results table -> rows (name, MSE, RMSE, MAE, params, sec)
rows = []
for line in table_txt.splitlines()[1:]:
    m = re.match(r"(.+?)\s+([\d.]+) ([\d.]+) ([\d.]+)\s+(\d+)\s+(\d+)$", line)
    rows.append((m.group(1).strip(), *map(float, m.group(2, 3, 4)), int(m.group(5)), int(m.group(6))))
R = {r[0]: r for r in rows}
best = {g: min((r for r in rows if r[0].startswith(g)), key=lambda r: r[1])[0] for g in ("1-step", "10-step")}


def res_table():
    out = ['<table class="res"><tr><th>Model</th><th class="n">MSE</th><th class="n">RMSE</th>'
           '<th class="n">MAE</th><th class="n">Params</th><th class="n">Time (s)</th></tr>']
    for g, label in (("1-step", "1 step ahead (predict t = 50)"), ("10-step", "10 steps ahead (predict t = 50 &hellip; 59)")):
        out.append(f'<tr class="grp"><td colspan="6">{label}</td></tr>')
        for name, mse, rmse, mae, par, sec in (r for r in rows if r[0].startswith(g + " ")):
            cls = ' class="best"' if name == best[g] else ""
            out.append(f'<tr{cls}><td>{html.escape(name[len(g) + 1:])}</td><td class="n">{mse:.5f}</td><td class="n">{rmse:.4f}</td>'
                       f'<td class="n">{mae:.4f}</td><td class="n">{par:,}</td><td class="n">{sec}</td></tr>')
    return "\n".join(out) + "</table>"


mse = lambda name: f"{R[name][1]:.5f}"
fig = lambda b, w, cap: f'<figure>{img(b, w)}<figcaption>{cap}</figcaption></figure>'
b1, b10 = R[best["1-step"]], R[best["10-step"]]

body = f"""
<div class="head"><h1>DAU500 Lab 5 &mdash; Recurrent Neural Networks</h1>
<div class="sub">Filip Botlo &middot; Python 3.11, TensorFlow/Keras, CPU</div></div>

<div class="keys">
<div class="key"><b>{b1[1]:.5f}</b><span>best 1-step test MSE (deep RNN) &mdash; {R['1-step naive (last value)'][1] / b1[1]:.1f}&times; lower than naive</span></div>
<div class="key"><b>{b10[1]:.5f}</b><span>best 10-step test MSE (GRU seq2vec); linear model {mse('10-step linear (Dense)')}</span></div>
<div class="key"><b>2&times; worse</b><span>BN / LN in the deep RNN: {mse('10-step deep RNN + BN')} / {mse('10-step deep RNN + LN')} vs {mse('10-step deep RNN seq2vec')}</span></div>
<div class="key"><b>{acc:.1%}</b><span>Bach next-note test accuracy vs {base_acc:.1%} for &ldquo;copy the previous chord&rdquo;</span></div>
</div>

<h2>How the recurrent models work</h2>
<div class="cols"><div>
<p><b>An RNN reads step by step.</b> It keeps a memory, the <i>hidden state</i> h (h<sub>0</sub> = 0). At each of the
50 steps it reads one value x<sub>t</sub> and updates h<sub>t</sub> = tanh(W<sub>x</sub>x<sub>t</sub> + W<sub>h</sub>h<sub>t&minus;1</sub> + b),
always with the <b>same weights</b>. So the parameter count does not depend on the length. <code>SimpleRNN(20)</code> has 20&times;1 + 20&times;20 + 20 = 440 weights.</p>
<p><b><code>return_sequences=True</code></b> returns h<sub>1</sub>&hellip;h<sub>50</sub> (shape [batch, 50, 20]) instead of only h<sub>50</sub>
([batch, 20]). Needed when another RNN layer follows, and for seq2seq (a forecast at every step).</p>
</div><div>
<p><b>Why gates help.</b> In a SimpleRNN the learning signal shrinks a little at every step back in time (<i>vanishing gradient</i>), so it forgets quickly.
A gate is a vector of values 0&hellip;1 (sigmoid) that works like a valve. The <b>LSTM</b> has a separate cell state c<sub>t</sub> = f&middot;c<sub>t&minus;1</sub> + i&middot;candidate
(forget gate f, input gate i) and an output gate. With f &asymp; 1 the memory and the gradient pass through unchanged. The <b>GRU</b> merges this into
one state with an update gate and a reset gate: fewer weights, similar results.</p>
</div></div>

<h2>Data and setup (tasks 1&ndash;4)</h2>
<div class="cols"><div style="flex:1.05">
<p>10,000 generated series: two sine waves with random frequency/phase + noise. Input = 50 steps, shape (series, 50, 1).
Target = the next value (1 step) or the next 10 values (10 steps). 7,000 train / 2,000 validation / 1,000 test.
Every model: Adam, MSE loss, 20 epochs, same seed. Error indicators: <b>MSE</b> (mean squared error), <b>RMSE</b> = &radic;MSE (unit of the data),
<b>MAE</b> (mean absolute error).</p>
<p><b>seq2vec</b>: the last RNN layer returns only h<sub>50</sub> and <code>Dense(10)</code> outputs the 10 values.
<b>seq2seq</b>: <code>Dense(10)</code> at every step, target = next 10 values at each step; only the last step is tested.</p>
</div><div style="flex:0.95">
{fig(I("def generate_time_series"), "100%", "Figure 1. Three validation series: 50 inputs (blue) and the 10 future values to predict (red). Smooth waves with small noise: learnable, but more than copying the last value.")}
</div></div>

<h2>Results on the test set</h2>
<div class="cols"><div style="flex:1.25">
{res_table()}
</div><div style="flex:0.75">
<p><b>1 step:</b> the deep RNN (2 &times; SimpleRNN(20) + Dense) wins. The 1-unit RNN (3 weights) is worse than the linear model:
one number of memory cannot describe two waves.</p>
<p><b>10 steps:</b> much harder. The deep RNN seq2vec halves the linear error; <b>GRU and LSTM</b> are best thanks to their gates,
GRU with fewer parameters. seq2seq was not better than seq2vec in 20 epochs.</p>
<p><b>BN and LN hurt</b> (about 2&times; the MSE). BN averages over the batch, but the hidden state changes from step to step under the same weights;
LN is the right type for RNNs, but this small net on short series has nothing to fix. MSE, RMSE and MAE give the same ranking. Times are rough (shared CPU).</p>
</div></div>

<h2 class="pb">Learning curves and forecasts</h2>
{fig(I("names = list(histories)"), "100%", "Figure 2. MSE per epoch (log scale, shared y-axis) on train (blue), validation (orange) and test (green dashed) for all 12 trained models. "
     "The three curves overlap &rarr; no overfitting; most models still improve slowly at epoch 20. BN: validation/test rise at the end; LN: jump around epochs 18&ndash;19. "
     "seq2seq curves are higher because their loss averages all 50 steps, also the first ones with almost no history.")}
<div class="cols"><div style="flex:1.5">
{fig(I("# forecasts of the best models"), "100%", "Figure 3. Three test series (zoom t = 30&ndash;60): input (gray), true future (black), LSTM (blue &times;) and GRU (orange +) 10-step forecasts, deep RNN 1-step forecast (red star).")}
</div><div style="flex:0.5">
<p style="margin-top:3mm">The 1-step star lies close to the first true value. LSTM and GRU follow the shape of the wave but drift near the end
of the horizon &rarr; the error grows with distance, as in the table.</p>
<pre>{html.escape(rnn_sum)}</pre>
<p style="font-size:7.5pt;color:#6B7280">Deep RNN (1 step): 440 + 820 + 21 = 1,281 weights.</p>
</div></div>

<h2>Task 5 &mdash; Bach chorales: data and model</h2>
<p>{html.escape(data_info)}. Each time step is a chord of 4 notes (soprano, alto, tenor, bass). Windows of 33 chords (shift 16) are flattened to
132 notes (<i>arpeggio</i>); the model predicts the next note at every position: a classifier with 47 classes (46 keys + silence),
cross-entropy loss, Nadam, early stopping (patience 4). Baseline &ldquo;same voice as in the previous chord&rdquo; (4 positions back) = <b>{base_acc:.1%}</b>,
because notes are often held.</p>
<div class="cols"><div>
<p><b>Model:</b> Embedding(47, 5) &rarr; 4 &times; Conv1D (kernel 2, dilation 1, 2, 4, 8) + BN &rarr; LSTM(256, return_sequences) &rarr; Dense(47, softmax).</p>
<p><b>Causal</b> (<code>padding="causal"</code>): zeros are added only on the left, so the output at note t uses only notes &le; t &mdash; the model never sees the note it must predict,
and it can generate note by note. <b>Dilated</b>: the kernel skips positions (dilation 8 looks at t and t&minus;8). Doubling the dilation gives a receptive field of
1 + 1 + 2 + 4 + 8 = 16 notes = 4 chords with only 4 small layers. The LSTM then adds longer memory over the whole window.</p>
</div><div>
{pre(bach_sum)}
</div></div>
"""

body += f"""
<div class="cols pb"><div style="flex:1">
{fig(I("history_bach.history[k]"), "100%", "Figure 4. Bach model: loss and accuracy per epoch (x-axis from 0 = epoch 1). Validation starts near 0 because the BN moving averages are not ready yet; from plot epoch 7 it is flat at about 0.82, while training keeps rising &rarr; overfitting.")}
</div><div style="flex:1">
<pre style="font-size:6pt;white-space:pre">{html.escape((bach_log + chr(10) + bach_end).strip())}</pre>
</div></div>
<p><b>Test accuracy {acc:.1%}</b> vs {base_acc:.1%} for the copy rule (measured on the validation windows): the model learns about
{(acc - base_acc) * 100:.1f} percentage points beyond copying held notes. The very low early validation accuracy (0.0365 in epoch 1) comes from
BatchNormalization: in training it uses the batch statistics, in evaluation slow moving averages that start at mean 0 / variance 1.
After epoch 10 (lowest val_loss 0.6145) validation loss rises; early stopping ended training after epoch 14 and restored epoch 10.</p>

<h2>Generating music with a temperature</h2>
<p>Seed = first 8 chords of test chorale 2; then 56 chords are generated one note at a time. At each step the model gives 47 probabilities p;
<b>temperature sampling</b> changes them to p<sup>1/T</sup> (rescaled to sum 1) and draws one note at random. T &lt; 1 sharpens the distribution
(the favourite note wins more often), T &gt; 1 flattens it (rare notes get more chance). Example: 0.70/0.20/0.10 becomes 0.77/0.16/0.07 at T = 0.8
and 0.59/0.25/0.16 at T = 1.5. The pieces are saved as <code>bach_generated_T0.8/1.0/1.5.wav</code> (simple sine-wave synth, 0.375 s per chord).</p>
{fig(I("def generate_chorale("), "100%", "Figure 5. Original chorale and the three generated pieces: piano key per voice (blue soprano, orange alto, green tenor, red bass); dotted line = end of the 8-chord seed.")}
<table class="res"><tr><th>Temperature</th><th>What Figure 5 shows</th></tr>
<tr><td>0.8</td><td>Almost flat lines: the first generated chords are all [69 66 61 54]. &ldquo;Hold the note&rdquo; is the most likely answer, so a careful sampler gets stuck.</td></tr>
<tr class="best"><td>1.0</td><td>Best compromise: voices move in small steps and hold notes like a chorale, but at chord ~15 the bass jumps above all other voices and stays there.</td></tr>
<tr><td>1.5</td><td>Much movement, big jumps, voices cross (the tenor goes above the soprano): sounds random.</td></tr>
</table>
<div class="note"><b>Conclusion.</b> Baselines are essential: the naive and linear forecasts and the 77.9% copy rule tell us what the numbers mean.
A deep RNN beats the linear model, and gated cells (GRU {mse('10-step GRU seq2vec')}, LSTM {mse('10-step LSTM seq2vec')}) give the best 10-step forecasts,
GRU with fewer weights. Normalization is not automatically good: BN and LN hurt this small RNN. For music, causal dilated convolutions + an LSTM
learn {(acc - base_acc) * 100:.1f} points beyond copying, and for generation the temperature matters as much as the model:
T = 1.0 sounds most like a chorale, but there is no long-term structure (phrases, cadences), because the model only saw windows of 33 chords.</div>
"""
write_pdf("DAU500 Lab 5", body, "DAU500_Lab5_report.pdf")
