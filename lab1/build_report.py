"""Build a 1-page A4 PDF report from the outputs saved in lab1.ipynb.

Run the notebook first (Run All, then save), then:  python build_report.py
"""
import html
import os
import re
import shutil
import subprocess

import nbformat

HERE = os.path.dirname(os.path.abspath(__file__))
nb = nbformat.read(os.path.join(HERE, "lab1.ipynb"), as_version=4)
code = [c for c in nb.cells if c.cell_type == "code"]


def cell(snippet):
    return next(c for c in code if snippet in c.source)


def text_of(snippet):
    """Printed text of the code cell containing `snippet`."""
    return re.sub(r"\x1b\[[0-9;]*m", "", "".join(o.get("text", "") for o in cell(snippet).outputs))


def images_of(snippet):
    """Base64 PNGs produced by the code cell containing `snippet`."""
    return [o["data"]["image/png"] for o in cell(snippet).outputs if "image/png" in o.get("data", {})]


def epoch_rows(snippet):
    """One table row per epoch: train acc, train loss, val acc, val loss."""
    rows = []
    for l in text_of(snippet).splitlines():
        if "val_loss" not in l:
            continue
        v = dict(re.findall(r"(\w+): ([\d.]+)", l.split("step - ", 1)[1]))
        rows.append(f"<tr><td>{len(rows) + 1}</td><td>{v['accuracy']}</td><td>{v['loss']}</td>"
                    f"<td>{v['val_accuracy']}</td><td>{v['val_loss']}</td></tr>")
    return "".join(rows)


def test_metrics(snippet):
    m = re.search(r"test loss: ([\d.]+) \| test acc: ([\d.]+)", text_of(snippet))
    return float(m.group(1)), float(m.group(2))


img = lambda b: f'<img src="data:image/png;base64,{b}">'

# --- numbers and figures from the notebook ---
mn_loss, mn_acc = test_metrics("test_acc = mnist_model.evaluate")
im_loss, im_acc = test_metrics("acc = imdb_model.evaluate")
mnist_imgs = images_of("history_mnist.history")      # loss, accuracy
imdb_imgs = images_of("history_imdb.history")        # loss, accuracy
digits_img = images_of("plt.subplots(2, 10")[0]      # my drawn digits vs. model input

digits = [l for l in text_of('predict_digit_from_file(f"').splitlines() if "Predicted" in l]
n_ok = sum(int(l[0]) == int(re.search(r"digit: (\d)", l).group(1)) for l in digits)

texts = ["Bad movie.", "Boring, predictable, and way too long.",
         "I loved this film, the acting was brilliant and the story was beautiful.",
         "The worst movie I have ever seen, terrible acting and an awful script."]
preds = re.findall(r"\('(\w+)', ([\d.]+)\)", text_of("Prediction 1"))
truth = ["negative", "negative", "positive", "negative"]
review_rows = "".join(
    f"<tr><td>{i + 1}</td><td>&ldquo;{html.escape(t)}&rdquo;</td><td>{float(p):.3f}</td>"
    f"<td>{lab}{'' if lab == tr else ' &#10007;'}</td></tr>"
    for i, (t, (lab, p), tr) in enumerate(zip(texts, preds, truth)))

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
/* tweaks so that everything fits on one page */
body { font-size: 8.4pt; line-height: 1.3; }
h2 { margin: 2mm 0 0.8mm; }
table.res { font-size: 7.3pt; margin: 0.8mm 0; }
table.res th { padding: 0.6mm 1.4mm; } table.res td { padding: 0.35mm 1.4mm; }
table.num td:nth-child(n+2), table.num th:nth-child(n+2) { text-align: right; }
.pair { display: flex; gap: 1mm; justify-content: center; } .pair img { width: 48%; margin: 0; }
figure { margin: 1mm 0; }
figure.wide img { width: 96%; }
.key { padding: 1mm 2.2mm; } .keys { margin: 0.5mm 0 1.5mm; }
table.rev td:last-child { white-space: nowrap; }
"""

EP_HEAD = "<tr><th>Epoch</th><th>train acc</th><th>train loss</th><th>val acc</th><th>val loss</th></tr>"

doc = f"""<!doctype html><html><head><meta charset="utf-8"><title>DAU500 Lab 1</title><style>{CSS}</style></head><body>
<div class="head"><h1>DAU500 Lab 1 &mdash; Building neural networks</h1>
<div class="sub">Filip Botlo &middot; Python 3.11, TensorFlow/Keras, CPU</div></div>

<div class="keys">
<div class="key"><b>{mn_acc * 100:.1f}%</b><span>MNIST test accuracy (5 epochs)</span></div>
<div class="key"><b>{im_acc * 100:.1f}%</b><span>IMDb test accuracy (6 epochs)</span></div>
<div class="key"><b>98.1% / 88.2%</b><span>best MNIST / IMDb in experiments</span></div>
<div class="key"><b>{n_ok}/10</b><span>my own drawn digits correct</span></div>
</div>
<p><b>Tasks 1&ndash;2</b> (NumPy tensors, Keras workflow on random data) worked as expected: all tensor results match
hand calculations, and the 20&rarr;16&rarr;3 test model (387 parameters) stayed near chance accuracy (~1/3) on random labels.</p>

<div class="cols"><div>
<h2>MNIST &mdash; 784 &rarr; 128 &rarr; Dropout 0.2 &rarr; 10</h2>
<table class="res num">{EP_HEAD}{epoch_rows("history_mnist = mnist_model.fit(")}</table>
<figure><div class="pair">{img(mnist_imgs[0])}{img(mnist_imgs[1])}</div>
<figcaption>Figure 1. MNIST loss and accuracy (blue = train, orange = validation; x-axis counts epochs from 0).
Both curves improve together &rarr; no overfitting.</figcaption></figure>
<p>Test: <b>{mn_acc:.4f}</b> accuracy, loss {mn_loss:.4f}. Validation loss is below training loss because dropout is
only used in training. Both curves still improve at epoch 5, so the model is slightly undertrained.</p>
</div><div>
<h2>IMDb &mdash; Embedding 64 &rarr; average &rarr; 64 &rarr; 1</h2>
<table class="res num">{EP_HEAD}{epoch_rows("history_imdb = imdb_model.fit(")}</table>
<figure><div class="pair">{img(imdb_imgs[0])}{img(imdb_imgs[1])}</div>
<figcaption>Figure 2. IMDb loss and accuracy. After epoch 4 training pulls ahead (gap ~3 points), but validation
loss still falls &rarr; overfitting is only starting.</figcaption></figure>
<p>Test: <b>{im_acc:.4f}</b> accuracy, loss {im_loss:.4f}. Lower than MNIST: averaging word vectors ignores word
order, so negation and sarcasm are lost.</p>
</div></div>

<h2>Experiments &mdash; can I get better results? (test accuracy)</h2>
<div class="cols"><div>
<table class="res num"><tr><th>MNIST</th><th>epochs</th><th>test</th></tr>
<tr><td>original: 128 neurons, dropout 0.2</td><td>5</td><td>97.2%</td></tr>
<tr><td>128 + early stopping</td><td>14</td><td>97.7%</td></tr>
<tr class="best"><td>256, dropout 0.3 + early stopping</td><td>13</td><td>98.1%</td></tr>
<tr><td>512, dropout 0.4 + early stopping</td><td>14</td><td>98.1%</td></tr>
<tr><td>2 layers &times; 256 + early stopping</td><td>15</td><td>98.1%</td></tr></table>
</div><div>
<table class="res num"><tr><th>IMDb (each row adds to the one above)</th><th>epochs</th><th>test</th></tr>
<tr><td>original: 10k words, maxlen 200</td><td>6</td><td>85.2%</td></tr>
<tr><td>+ early stopping</td><td>14</td><td>86.2%</td></tr>
<tr><td>+ mask_zero (ignore padding)</td><td>11</td><td>86.3%</td></tr>
<tr class="best"><td>+ maxlen 400</td><td>11</td><td>88.2%</td></tr>
<tr><td>+ 20k words</td><td>11</td><td>88.3%</td></tr></table>
</div></div>
<p>Early stopping (stop when val_loss has not improved for 3 epochs, keep the best weights) helped both models.
MNIST: a bigger hidden layer reaches ~98%, but more neurons or a second layer do not help &ndash; the limit of a
dense network. IMDb: the biggest gain came from maxlen 400, because with 200 the end of long reviews (often the
verdict) is cut off; validation loss was lowest around epoch 10&ndash;11.</p>

<h2>My own inputs</h2>
<figure class="wide">{img(digits_img)}
<figcaption>Figure 3. My hand-drawn digits (top) and the 28&times;28 image the model really gets (bottom);
green = correct, red = wrong. {n_ok}/10 correct, confidence at most 0.77. Thin pen lines break into dots when
shrunk, the digits are not centred like MNIST, and my 7 has a cross line.</figcaption></figure>
<div class="cols"><div style="flex:2">
<table class="res rev"><tr><th>#</th><th>Review (1&ndash;2 given, 3&ndash;4 mine)</th><th>output</th><th>label</th></tr>
{review_rows}</table>
</div><div>
<p>Long reviews with strong words are classified correctly and confidently. &ldquo;Bad movie.&rdquo; is wrong
(&#10007;): it has 2 real words and the rest is padding, and the average over all 200 positions pushes the
output to ~0.5.</p>
</div></div>

<div class="note"><b>Conclusion.</b> Simple dense networks reach ~97% on MNIST and ~85% on IMDb (98% / 88% with
early stopping and better settings). The curves show that MNIST is undertrained and IMDb starts to overfit after
~5 epochs. The models only work well on inputs that look like their training data, so preprocessing (scaling,
inverting, padding) must match exactly.</div>
</body></html>"""

html_path = os.path.join(HERE, "_report.html")
pdf_path = os.path.join(HERE, "DAU500_Lab1_report.pdf")
with open(html_path, "w", encoding="utf-8") as f:
    f.write(doc)
chrome = shutil.which("google-chrome") or shutil.which("chromium")
subprocess.run([chrome, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                f"--print-to-pdf={pdf_path}", "file://" + html_path],
               check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
os.remove(html_path)
print("Report written:", pdf_path)
