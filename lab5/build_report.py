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
@page { size: A4; margin: 11mm 13mm; }
body { font-family: Arial, sans-serif; font-size: 9pt; margin: 0; line-height: 1.3; }
h1 { font-size: 13pt; margin: 0 0 1mm; } h2 { font-size: 10pt; margin: 2.4mm 0 0.8mm; break-after: avoid; }
p { margin: 0.6mm 0; } ul { margin: 0.5mm 0; padding-left: 5mm; } li { margin: 0.3mm 0; }
pre { font-size: 6.4pt; background: #f3f3f3; padding: 1.5mm 2mm; margin: 0.8mm 0; white-space: pre-wrap; line-height: 1.2; break-inside: avoid; }
img { display: block; margin: 1mm auto; break-inside: avoid; }
.cols { display: flex; gap: 3mm; } .cols pre { font-size: 6pt; } .cols > div { flex: 1; min-width: 0; }
.pb { break-before: page; }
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
table = text_of(code, "table = pd.DataFrame(results)").strip("\n").rstrip()
rnn_sum = summary(code, "deep_rnn_1 = run(")
bach_sum = summary(code, "bach_model = keras.Sequential")
bach_log = epochs(code, "history_bach = bach_model.fit(")
bach_end = "\n".join(l for l in text_of(code, "history_bach = bach_model.fit(").splitlines() if l.startswith(("training", "test")))
data_info = text_of(code, "train_ch, valid_ch, test_ch = load_chorales").splitlines()[0]
windows = text_of(code, "n_notes = int(max_note").strip()
gen = "\n".join(l for l in text_of(code, "def generate_chorale(").splitlines() if l.startswith("temperature"))
I = lambda s, k=0: images_of(code, s)[k]
acc = re.search(r"\[[\d.]+ ([\d.]+)\]", bach_end).group(1)

body = f"""
<h1>DAU500 Lab 5 &ndash; Recurrent Neural Networks</h1>
<p>Filip Botlo &middot; Python 3.11, TensorFlow/Keras, CPU</p>

<h2>Dataset (tasks 1&ndash;4)</h2>
<p>10,000 generated time series: sum of two sine waves with random frequency/phase + noise. Input = 50 time
steps, target = the next value (1 step) or the next 10 values (10 steps). 7,000 train / 2,000 validation /
1,000 test. Every model: Adam, MSE loss, 20 epochs.</p>
{img(I("def generate_time_series"), "78%")}

<h2>Results &ndash; error indicators on the test set (MSE, RMSE, MAE)</h2>
{pre(table)}
<div class="cols"><div>
{pre(rnn_sum)}
</div><div>
<p><b>1 step:</b> the deep RNN is the best (MSE 0.0026), ~6&times; better than the naive forecast. The simple
RNN with 1 unit has only 3 parameters and is worse than a plain linear model &ndash; one number of memory is too little.</p>
<p><b>10 steps:</b> much harder (errors grow with the horizon). The deep RNN (seq2vec) halves the error of
the linear model. LSTM and GRU are the best (MSE ~0.0076&ndash;0.0078): their gates keep information over
the 50 steps better than a SimpleRNN. GRU is as good as LSTM with fewer parameters.</p>
</div></div>
<p><b>Normalization:</b> both BN (between the layers) and LN (inside the cell) made the deep RNN <i>worse</i> here
(MSE 0.020 / 0.018 vs 0.009) and the curves are unstable at the end (LN jumps around epoch 18&ndash;19). BN
normalizes over the batch, but in an RNN the same weights are used at every time step, so the batch statistics
don't fit well. LN would help more with long sequences or exploding activations; this network is small (20 units)
and the series are short, so it only adds noise. LN is also slower than the plain deep RNN (custom Python cell, no fast
kernel). The times (sec) are only rough &ndash; other trainings were running on the CPU at the same time.</p>
<p><b>seq2seq vs seq2vec:</b> seq2seq was not better on the last-step forecast in 20 epochs. Its training
loss (higher curves below) is the mean over <i>all</i> 50 time steps, also the first ones where the model has
almost no history, so the curves are not directly comparable.</p>

<h2>Training / validation / test history (MSE per epoch, log scale)</h2>
{img(I("names = list(histories)"))}
<p>Train, validation and test curves lie on top of each other in all models &rarr; no overfitting (the data
is generated, so all 3 sets come from the same distribution). Most models are still slowly improving after 20 epochs.</p>
{img(I("# forecasts of the best models"), "85%")}

<h2 class="pb">Task 5 &ndash; Bach chorales</h2>
<p>{html.escape(data_info)}. Each window of 33 chords is flattened to 132 notes (<i>arpeggio</i>); the model
predicts the next note at every position (47 classes: 46 notes + silence). Model from the book's solution:
Embedding &rarr; 4 causal Conv1D with dilation 1, 2, 4, 8 (+BN) &rarr; LSTM(256) &rarr; softmax.</p>
{pre(windows)}
<div class="cols"><div>
{pre(bach_sum)}
</div><div>
{pre(bach_log + chr(10) + bach_end)}
</div></div>
{img(I("history_bach.history[k]"), "62%")}
<p>Test accuracy {float(acc):.1%} for the next note. That sounds high, but the simple rule &ldquo;same note as in
the previous chord&rdquo; already gives 77.9%, because notes are often held for several steps. So the model
learns a real part (~3.5 points more) on top of that. The validation accuracy is very low in the first 5 epochs: the
BatchNormalization layers still have bad moving averages, which are used in evaluation. From epoch ~10 the
model starts to overfit (train accuracy goes up, val_loss goes up), and early stopping kept the best epoch.</p>

<h2>Generated music</h2>
<p>Seed = first 8 chords of a test chorale, then 56 chords generated one note at a time (sampling with a temperature).
Saved as <code>bach_generated_T*.wav</code> (simple sine-wave synth).</p>
{pre(gen)}
{img(I("def generate_chorale("))}
<p>Temperature 0.8: the model mostly repeats the held notes &ndash; &ldquo;repeat the previous note&rdquo; is
the most likely answer, so a careful sampler gets stuck. Temperature 1.5: much more movement, but voices jump
around and cross each other, so it sounds random. Temperature 1.0 is the best compromise: the voices move in
small steps and hold notes like in a chorale, but the model makes mistakes a composer would not (at chord ~15 the
bass jumps above all other voices and stays there). The model was trained on windows of 32 chords and its convolutions look only at the last few chords, so there is no
long-term structure (phrases, cadences).</p>
"""
write_pdf("DAU500 Lab 5", body, "DAU500_Lab5_report.pdf")
