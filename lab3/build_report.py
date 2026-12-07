"""Build a short A4 PDF report from the outputs saved in lab3.ipynb.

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

TEXTS = {}
TEXTS["MNIST_TEXT"] = (
    "The loss is lowest at lr &asymp; 0.15, becomes unstable above ~0.3 and explodes after lr &asymp; 1, so I used "
    "lr = 0.075. <b>Result: 98.1% test accuracy and 98.1% precision (macro), so the 98% goal is reached.</b> "
    "Training accuracy reaches 100% after ~15 epochs, while validation accuracy stays at ~98.4% and validation loss "
    "starts to grow after ~5 epochs: the model keeps getting more confident on the training data (overfitting), "
    "but this does not hurt the accuracy. That is why early stopping watches <code>val_accuracy</code> here "
    "(with <code>val_loss</code> it stopped after 5 epochs at 97.6%). The TensorBoard screenshot (Scalars tab, "
    "smoothing 0.6) shows the same learning curves.")
TEXTS["ACT_TEXT"] = """<ul>
<li><b>Sigmoid &ndash; vanishing gradients.</b> The gradient gets ~5&times; smaller in every layer going back
(the derivative of sigmoid is at most 0.25). In layer 1 it is exactly 0 in float32 and below 10<sup>-18</sup>
in the first ~70 layers, so these layers can't learn at all: accuracy stays at 10% (random guessing).</li>
<li><b>ReLU + He init:</b> the gradient size stays similar through the layers, so it is much better, but the training
is unstable (val accuracy jumps 17% &rarr; 57% &rarr; 40%). Neurons whose input is negative output 0 and get no
gradient (&ldquo;dying ReLUs&rdquo;), and with 100 layers this varies a lot during training.</li>
<li><b>ELU + He init:</b> no vanishing, but the output std grows from 1 to ~6 over the 100 layers and the gradients are
large (~50) &ndash; a mild <i>exploding</i> effect. It still learns (72%) but jumps around in epoch 2.</li>
<li><b>SELU + LeCun init + standardized inputs:</b> self-normalizing &ndash; the outputs keep mean ~0 and std ~1 through
all 100 layers (flat red line), so the signal neither vanishes nor explodes. The gradients still grow towards the first layers (2.4 in layer 100, 97 in layer 1), but it trains the most stably and is the best (77%).</li>
</ul>
<p>So for very deep plain networks the activation function and a matching initialization decide if the net can be
trained at all. 5 epochs with SGD lr 0.001 are few; all nets would improve with more epochs, but the order stays.</p>"""

TEXTS["BN_TEXT"] = """<p><b>Batch Normalization:</b> with BN the best learning rate is ~20&times; higher (1.9e-3 vs 9.6e-5):
BN keeps the inputs of every layer normalized, so bigger steps don't make the 20-layer net unstable. BN reached a
higher accuracy (46.0% vs 44.0% test) and its validation accuracy starts higher (37% vs 33% after epoch 1); the curves are close in epochs 3&ndash;5, then BN stays ahead. But one epoch is
~1.5&times; slower (9.9 vs 6.5 s on this CPU), because of the extra BN computations, and here it also needed more
epochs before early stopping, so in total time it was not faster. Both models overfit after ~6&ndash;8 epochs
(train loss keeps falling, val loss goes up): a dense net on raw pixels can't get much over ~45% on CIFAR-10.
I also tried a different rule for the learning rate (the end of the flat part of the curve instead of the
minimum): it gave much bigger rates (1.7e-3 / 4.6e-2) and worse results (33% / 36%) &ndash; the learning rate
is the most important hyperparameter, and the search curve for CIFAR is very flat, so it is not easy to read.</p>"""
TEXTS["OPT_TEXT"] = """<ul>
<li><b>SGD</b> is the slowest: training loss decreases slowly and after 15 epochs it is still the worst (40%).
Each step only follows the current gradient with a small learning rate.</li>
<li><b>Momentum</b> adds a &ldquo;velocity&rdquo; (keeps 90% of the previous step), so it moves faster through flat
areas: +4.6% over SGD with a similar learning rate. <b>Nesterov</b> calculates the gradient a bit ahead in the direction
of the momentum, which corrects the step earlier &ndash; a bit better than Momentum (46.4%).</li>
<li><b>AdaGrad</b> gives each weight its own learning rate, scaled down by all past squared gradients. It started the
slowest of the adaptive ones and its training loss flattens, because the scaling only grows (the effective learning
rate goes towards 0). <b>RMSProp</b> uses only recent gradients (moving average), so it doesn't slow down and keeps
improving steadily.</li>
<li><b>Adam</b> = momentum + RMSProp; it was among the fastest at the start (best val accuracy after 6 epochs) but
started to overfit, early stopping ended at epoch 12. <b>Nadam</b> = Adam + Nesterov: the lowest training loss and
the best test accuracy (46.9%).</li>
</ul>
<p>In short: Nadam, Nesterov and Adam were the best, RMSProp ended at about Momentum&rsquo;s level; plain SGD needs many more
epochs. The time per epoch is almost the same for all (4&ndash;7 s), because computing the gradient dominates; SGD
is the cheapest per step because it stores no extra values per weight.</p>"""


# ---------------------------------------------------------------- Lab 3 report
import base64

code = load("lab3.ipynb")
I = lambda s, k=0: images_of(code, s)[k]
mnist_sum = summary(code, "def build_mnist_mlp():")
lr_txt = text_of(code, "lr_mnist = find_lr(").strip()
mnist_ep = epochs(code, "history_mnist = mnist_model.fit(").splitlines()
mnist_fit = "\n".join(mnist_ep[:4] + ["..."] + mnist_ep[-4:]) + "\n" + text_of(code, "history_mnist = mnist_model.fit(").strip().splitlines()[-1]
mnist_test = text_of(code, "test_loss, test_acc = mnist_model.evaluate").strip().splitlines()[0]
grad_txt = text_of(code, "def gradient_check(").strip()
act_txt = text_of(code, "histories_act, results_act = {}, {}")
act_table = act_txt[act_txt.index("activation |"):].strip()
plain_txt = text_of(code, "lr_plain = find_lr(")
bn_txt = text_of(code, "lr_bn = find_lr(")
bn_table = bn_txt[bn_txt.index("         | lr"):].strip()
opt_table = text_of(code, 'print("optimizer | lr').strip()
lr_lines = "\n".join(l for l in (plain_txt + bn_txt).splitlines() if "lowest loss at lr" in l)
tb = {k: base64.b64encode(open(os.path.join(HERE, f"tensorboard_{k}.png"), "rb").read()).decode()
      for k in ["mnist", "cifar"] if os.path.exists(os.path.join(HERE, f"tensorboard_{k}.png"))}

body = f"""
<h1>DAU500 Lab 3 &ndash; Learning rates, activation functions and optimizers</h1>
<p>Filip Botlo &middot; Python 3.11, TensorFlow/Keras, CPU</p>

<h2>Task 1 &ndash; Deep MLP on MNIST</h2>
<p>55,000 train / 5,000 validation / 10,000 test images, pixels scaled to 0&ndash;1. Learning-rate search: one
epoch where the learning rate grows exponentially from 0.001 to 10 after every batch; then the learning rate is
set to half of the rate where the loss is lowest.</p>
<div class="cols"><div>
{pre(mnist_sum)}
{pre(lr_txt)}
</div><div>
{img(I("lr_mnist = find_lr("), "88%")}
</div></div>
<div class="cols"><div>
{pre(mnist_fit + chr(10) + mnist_test)}
</div><div>
{img(I("test_loss, test_acc = mnist_model.evaluate"))}
</div></div>
<p>Learning curves in TensorBoard (<code>tensorboard --logdir logs</code>, orange = train, blue = validation):</p>
{img(tb["mnist"], "72%") if "mnist" in tb else ""}
<p>MNIST_TEXT</p>

<h2>Task 2 &ndash; Fashion MNIST, 100 hidden layers: sigmoid, ReLU, ELU, SELU</h2>
<p>4 nets with 100 hidden layers &times; 100 neurons (~1.08M parameters), each with the initialization made for
its activation (Glorot / He / He / LeCun), standardized inputs, SGD lr = 0.001, 5 epochs. Left plot: gradient
size in every layer before training (backward pass), right: spread of the layer outputs (forward pass).</p>
{img(I("def gradient_check("), "92%")}
{pre(grad_txt)}
<div class="cols"><div>
{pre(act_table)}
</div><div>
{img(I("histories_act, results_act = {}, {}"), "80%")}
</div></div>
ACT_TEXT

<h2>Task 3 &ndash; CIFAR-10: 20 hidden layers &times; 100 neurons, He init + ELU, Nadam + early stopping</h2>
<p>45,000 train / 5,000 validation / 10,000 test images, pixels scaled to 0&ndash;1. Early stopping: patience 5,
restore the best weights. The learning rate is searched again for every new model / optimizer.</p>
{pre(lr_lines)}
<div class="cols"><div>
{img(I("lr_plain = find_lr("), "80%")}
</div><div>
{img(I("lr_bn = find_lr("), "80%")}
</div></div>
{pre(bn_table)}
<div class="cols"><div>
{img(I("lr_bn = find_lr(", 1))}
</div><div>
{img(tb["cifar"]) if "cifar" in tb else ""}
<p style="font-size:7pt">TensorBoard: no BN vs with BN (red = train, blue = validation)</p>
</div></div>
BN_TEXT

<h2>Optimizers (same model without BN, own learning-rate search, max 15 epochs)</h2>
{pre(opt_table)}
{img(I('print("optimizer | lr'), "85%")}
OPT_TEXT

"""
for k, v in TEXTS.items():
    body = body.replace(k, v)
write_pdf("DAU500 Lab 3", body, "DAU500_Lab3_report.pdf")
