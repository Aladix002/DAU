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


def text_of(snippet):
    """Printed text of the code cell containing `snippet`."""
    c = next(c for c in code if snippet in c.source)
    return re.sub(r"\x1b\[[0-9;]*m", "", "".join(o.get("text", "") for o in c.outputs))


def epochs(snippet):
    """Final line of every epoch -> 'Epoch n: accuracy ... val_loss ...'."""
    lines = [l for l in text_of(snippet).splitlines() if "val_loss" in l]
    return "\n".join(f"Epoch {i}: " + l.split("step - ", 1)[1] for i, l in enumerate(lines, 1))


def grep(snippet, pattern):
    return "\n".join(l for l in text_of(snippet).splitlines() if re.search(pattern, l))


images = [o["data"]["image/png"] for c in code for o in c.outputs if "image/png" in o.get("data", {})]
img = lambda b: f'<img src="data:image/png;base64,{b}">'
imgs_mnist = img(images[0]) + img(images[1])   # MNIST loss, accuracy
imgs_imdb = img(images[2]) + img(images[3])    # IMDb loss, accuracy

digits = grep('predict_digit_from_file(f"', r"Predicted")
n_ok = sum(int(l.split()[0][0]) == int(re.search(r"digit: (\d)", l).group(1)) for l in digits.splitlines())
reviews = text_of("Prediction 1").strip()
pre = lambda t: f"<pre>{html.escape(t.strip())}</pre>"

doc = f"""<!doctype html><html><head><meta charset="utf-8"><title>DAU500 Lab 1</title><style>
@page {{ size: A4; margin: 11mm 13mm; }}
body {{ font-family: Arial, sans-serif; font-size: 9pt; margin: 0; line-height: 1.3; }}
h1 {{ font-size: 13pt; margin: 0 0 1mm; }} h2 {{ font-size: 10pt; margin: 2.2mm 0 0.8mm; }}
p {{ margin: 0.6mm 0; }}
pre {{ font-size: 6.6pt; background: #f3f3f3; padding: 1.5mm 2mm; margin: 0.8mm 0; white-space: pre-wrap; line-height: 1.2; }}
img {{ width: 23%; margin: 0 13.5%; }}
.cols {{ display: flex; gap: 3mm; }}
table {{ border-collapse: collapse; width: 100%; font-size: 7.6pt; }} td, th {{ border-bottom: 1px solid #ddd; padding: 0.4mm 1.5mm; text-align: left; }} td + td, th + th {{ text-align: right; }} .cols > div {{ flex: 1; min-width: 0; }}
</style></head><body>
<h1>DAU500 Lab 1 &ndash; Building neural networks</h1>
<p>Filip Botlo &middot; Python 3.11, TensorFlow/Keras, CPU</p>

<h2>MNIST (784 &rarr; 128 &rarr; Dropout &rarr; 10, 101,770 params)</h2>
{pre(epochs("history_mnist = mnist_model.fit(") + chr(10) + grep("test_acc = mnist_model.evaluate", r"test acc"))}
{imgs_mnist}
<p>~97% on the test set. Train and validation curves go the same way, so no overfitting. Validation loss is
lower than training loss because dropout is only used during training. Both curves are still improving after
5 epochs, so the model is a bit undertrained &ndash; with ~15 epochs it reaches ~98%.</p>

<h2>IMDb (Embedding 64 &rarr; average &rarr; 64 &rarr; Dropout &rarr; 1 sigmoid)</h2>
{pre(epochs("history_imdb = imdb_model.fit(") + chr(10) + grep("acc = imdb_model.evaluate", r"test acc"))}
{imgs_imdb}
<p>~85% on the test set. Training accuracy grows faster than validation accuracy (gap ~3%), but validation loss
is still going down after 6 epochs, so the model is not overfitting yet. When I trained longer, validation loss
was lowest around epoch 10&ndash;11 and then went up &ndash; that is where overfitting starts.</p>

<h2>Experiments &ndash; can I get better results? (test accuracy)</h2>
<div class="cols"><div>
<table><tr><th>MNIST</th><th>epochs</th><th>test</th></tr>
<tr><td>original: 128 neurons, dropout 0.2</td><td>5</td><td>97.2%</td></tr>
<tr><td>128 + early stopping</td><td>14</td><td>97.7%</td></tr>
<tr><td><b>256, dropout 0.3 + early stopping</b></td><td>13</td><td><b>98.1%</b></td></tr>
<tr><td>512, dropout 0.4 + early stopping</td><td>14</td><td>98.1%</td></tr>
<tr><td>2 layers &times; 256 + early stopping</td><td>15</td><td>98.1%</td></tr></table>
</div><div>
<table><tr><th>IMDb</th><th>epochs</th><th>test</th></tr>
<tr><td>original: 10k words, maxlen 200</td><td>6</td><td>85.2%</td></tr>
<tr><td>+ early stopping</td><td>14</td><td>86.2%</td></tr>
<tr><td>+ mask_zero (ignore padding)</td><td>11</td><td>86.3%</td></tr>
<tr><td><b>+ maxlen 400</b></td><td>11</td><td><b>88.2%</b></td></tr>
<tr><td>+ 20k words</td><td>11</td><td>88.3%</td></tr></table>
</div></div>
<p>Early stopping (stop when val_loss doesn't improve for 3 epochs, keep the best weights) helped both models.
MNIST: a bigger hidden layer gives ~98%, but more neurons or a second layer don't help anymore &ndash; this is the limit
of a simple dense network. IMDb: the biggest gain was maxlen 400, because with 200 the end of longer reviews
(often the conclusion) is cut off.</p>

<div class="cols"><div>
<h2>My own digits ({n_ok}/10 correct)</h2>
{pre(digits)}
<p>I drew 0&ndash;9, cut the picture into 10 images and used the given test code (resize to 28&times;28, invert).
The model is much less sure than on MNIST: my pen lines are thin and almost disappear at 28&times;28, and my 7
has a cross line, which is rare in MNIST.</p>
</div><div>
<h2>My own reviews</h2>
{pre(reviews)}
<p>1&ndash;2: given examples, 3&ndash;4: mine. Longer reviews with strong words are classified correctly and
confidently. &ldquo;Bad movie.&rdquo; is close to 0.5: it has only 2 words and the rest is padding, and the model
averages over all 200 positions. The model also ignores word order, so it can't understand &ldquo;not good&rdquo;.</p>
</div></div>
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
