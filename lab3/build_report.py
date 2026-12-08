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


def fig(b, n, caption, w="100%"):
    return f'<figure>{img(b, w)}<figcaption><b>Figure {n}.</b> {caption}</figcaption></figure>'


def table(head, rows, best=None):
    """HTML results table; row index `best` is highlighted."""
    th = "".join(f"<th>{h}</th>" for h in head)
    tr = "".join(f'<tr{" class=best" if i == best else ""}>' + "".join(f"<td>{c}</td>" for c in r) + "</tr>"
                 for i, r in enumerate(rows))
    return f'<table class="res"><tr>{th}</tr>{tr}</table>'


def pipe_rows(txt):
    """Rows of a printed 'a | b | c' table (header line skipped)."""
    lines = [l for l in txt.strip().splitlines() if "|" in l][1:]
    return [[c.strip() for c in l.split("|")] for l in lines]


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
table.res td, table.res th { white-space: nowrap; }
code { font-family: "DejaVu Sans Mono", monospace; font-size: 7.6pt; }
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


# ---------------------------------------------------------------- numbers from the notebook outputs
import base64

code = load("lab3.ipynb")
I = lambda s, k=0: images_of(code, s)[k]
num = lambda pat, txt: re.search(pat, txt).group(1)

lr_txt = text_of(code, "lr_mnist = find_lr(")
lr_min_mnist, lr_mnist = num(r"lowest loss at lr = ([\d.e-]+)", lr_txt), num(r"use lr = ([\d.e-]+)", lr_txt)
fit_txt = text_of(code, "history_mnist = mnist_model.fit(")
mnist_time, mnist_epochs = re.search(r"training time: (\d+) s, epochs: (\d+)", fit_txt).groups()
val_accs = [float(v) for v in re.findall(r"val_accuracy: ([\d.]+)", fit_txt)]
best_ep = int(max(range(len(val_accs)), key=lambda i: (val_accs[i], -i))) + 1
test_txt = text_of(code, "test_loss, test_acc = mnist_model.evaluate")
mnist_acc = float(num(r"test accuracy: ([\d.]+)", test_txt))
mnist_prec = float(num(r"precision \(macro\): ([\d.]+)", test_txt))

grad_txt = text_of(code, "def gradient_check(")
grad = {m[0]: m[1:] for m in re.findall(
    r"(\w+)\s+grad norm layer 1: (\S+)\s+layer 100: (\S+) \| output std layer 1: (\S+)\s+layer 100: (\S+)", grad_txt)}
n_params_deep = num(r"parameters per net: ([\d,]+)", grad_txt)
act_txt = text_of(code, "histories_act, results_act = {}, {}")
act = {r[0]: r[1:] for r in pipe_rows(act_txt[act_txt.index("activation |"):])}

plain_txt, bn_txt = text_of(code, "lr_plain = find_lr("), text_of(code, "lr_bn = find_lr(")
bn_rows = pipe_rows(bn_txt[bn_txt.index("         | lr"):])
n_bn, n_plain = re.search(r"parameters: ([\d,]+) \(without BN: ([\d,]+)\)", bn_txt).groups()
opt_rows = pipe_rows(text_of(code, 'print("optimizer | lr'))
opt_lr_txt = text_of(code, "OPTIMIZERS = {")
opt_min = dict(re.findall(r"(\w+): lowest loss at lr = ([\d.e-]+)", opt_lr_txt))
best_opt = max(range(len(opt_rows)), key=lambda i: float(opt_rows[i][5]))
pct = lambda x: f"{100 * float(x):.1f}%"

tb = {k: base64.b64encode(open(os.path.join(HERE, f"tensorboard_{k}.png"), "rb").read()).decode()
      for k in ["mnist", "cifar"] if os.path.exists(os.path.join(HERE, f"tensorboard_{k}.png"))}

ACT_NAME = {"sigmoid": "Sigmoid + Glorot", "relu": "ReLU + He", "elu": "ELU + He", "selu": "SELU + LeCun"}
SLOPE = {"sigmoid": "&le; 0.25", "relu": "1 or 0", "elu": "1, or 0&ndash;1 if z&lt;0", "selu": "&asymp;1.05, smooth if z&lt;0"}
act_rows = [[ACT_NAME[a], SLOPE[a], f"{g[0]} / {g[1]}", f"{g[2]} / {g[3]}", act[a][0], act[a][1]]
            for a, g in grad.items()]
best_act = max(range(len(act_rows)), key=lambda i: float(act_rows[i][4]))

# ---------------------------------------------------------------- report body
body = f"""
<div class="head"><h1>DAU500 Lab 3 &mdash; Learning rates, activations &amp; optimizers</h1>
<div class="sub" style="text-align:right">Filip Botlo<br>Python 3.11, TensorFlow/Keras, CPU</div></div>

<div class="keys">
<div class="key"><b>{pct(mnist_acc)}</b><span>MNIST test accuracy (goal &gt; 98%), MLP 300-100, SGD lr {lr_mnist}</span></div>
<div class="key"><b>{pct(act['sigmoid'][0])} &rarr; {pct(act['selu'][0])}</b><span>Fashion MNIST, 100 layers: sigmoid vs SELU + LeCun init</span></div>
<div class="key"><b>{pct(bn_rows[0][5])} &rarr; {pct(bn_rows[1][5])}</b><span>CIFAR-10, 20&times;100 ELU: without vs with Batch Normalization</span></div>
<div class="key"><b>{pct(opt_rows[best_opt][5])}</b><span>best of 7 optimizers on CIFAR-10: {opt_rows[best_opt][0]} (SGD: {pct(opt_rows[0][5])})</span></div>
</div>

<h2>Method &mdash; learning-rate search</h2>
<p>The learning rate (step size) is the most important setting, so it is <b>searched for every model</b>, never guessed.
A fresh model trains for one epoch while a callback multiplies the rate by a constant after every batch
(exponential growth from <code>min_lr</code> to <code>max_lr</code>). The running-mean loss from Keras is turned back into
per-batch losses and smoothed over 25 batches. The rate with the lowest loss is already close to the point where
training diverges, so <b>half of it</b> is used.</p>
<pre>cb = ExponentialLearningRate(factor=(max_lr / min_lr) ** (1 / steps))   # lr *= factor after each batch
smooth = np.convolve(batch_loss, np.ones(25) / 25, mode="valid")          # moving average of 25 batches
best = rates[np.argmin(smooth)] / 2                                       # half of the rate with the lowest loss</pre>

<h2>Task 1 &mdash; Deep MLP on MNIST</h2>
<p>55,000 train / 5,000 validation / 10,000 test images, pixels scaled to 0&ndash;1. Model: Flatten &rarr; Dense(300, ReLU)
&rarr; Dense(100, ReLU) &rarr; Dense(10, softmax), 266,610 parameters, plain SGD. Early stopping watches
<code>val_accuracy</code> (patience 10, best weights restored); a TensorBoard callback logs the curves.</p>
<div class="cols" style="align-items:center"><div style="flex:0.85">
{fig(I("lr_mnist = find_lr("), 1, f"Learning-rate search (SGD, 0.001 &rarr; 10). The loss is lowest at lr = {lr_min_mnist}, "
     "gets noisy above ~0.3 and explodes after ~1. Chosen: <b>lr = " + lr_mnist + "</b>.", "88%")}
</div><div style="flex:1.15">
{fig(tb["mnist"], 2, "TensorBoard, Scalars tab (smoothing 0.6): orange = train, blue = validation. Same curves as Figure 3.", "100%") if "mnist" in tb else ""}
</div></div>
{fig(I("test_loss, test_acc = mnist_model.evaluate"), 3, "Loss and accuracy per epoch (x-axis counted from 0). Training accuracy reaches 1.0 and the train loss goes to ~0; "
     "the validation loss is lowest early and then rises, while the validation accuracy stays flat at ~98.4%: overfitting that does not hurt the accuracy.", "74%")}
<p><b>Result:</b> training stopped after {mnist_epochs} epochs ({mnist_time} s) and restored epoch {best_ep}
(validation accuracy {max(val_accs):.4f}). <b>Test accuracy {mnist_acc:.4f}, macro precision {mnist_prec:.4f} &mdash; the 98% goal is reached.</b>
Early stopping must watch <code>val_accuracy</code>: the validation loss starts to rise after ~5 epochs, and an earlier
run with <code>val_loss</code> stopped after 5 epochs at only 97.6%.</p>

<h2 class="pb">Task 2 &mdash; Fashion MNIST with 100 hidden layers: sigmoid, ReLU, ELU, SELU</h2>
<p>Four nets with 100 hidden layers &times; 100 neurons ({n_params_deep} parameters each); only the activation and its
initializer change. Inputs are standardized (mean 0, std 1). Before training, one batch of 512 images measures the
gradient size of every layer (backward pass) and the std of every layer&rsquo;s output (forward pass). Then each net
trains 5 epochs with SGD, lr = 0.001.</p>
{fig(I("def gradient_check("), 4, "Untrained nets, log scale, layer 1 = next to the input. Left: gradient norm per layer &mdash; sigmoid (blue) falls ~5&times; per layer "
     "and is below 10<sup>&minus;18</sup> from about layer 73 down. Right: output std &mdash; SELU (red) stays at ~1, ELU (green) grows to ~6.", "96%")}
{table(["Activation + init", "Slope f&prime;(z)", "Grad norm layer 1 / 100", "Output std layer 1 / 100", "Test acc (5 ep.)", "Train time"], act_rows, best_act)}
<h3>Why the activation and a matching initialization decide if a deep net can learn</h3>
<ul>
<li><b>Non-linearity:</b> without an activation, 100 dense layers collapse into one linear map (W<sub>2</sub>W<sub>1</sub>x). The activation is what makes depth useful.</li>
<li><b>Chain rule:</b> the gradient of layer 1 is a product of one factor per layer (&asymp; weight size &times; activation slope).
Over 100 layers a factor of 0.8 gives 0.8<sup>100</sup> &asymp; 2&middot;10<sup>&minus;10</sup> (<i>vanishing</i>), 1.2 gives &asymp; 8&middot;10<sup>7</sup> (<i>exploding</i>). It must stay close to 1.</li>
<li><b>Initialization</b> sets the weight variance so the signal keeps its size: a neuron sums fan_in inputs, so Var(w) &asymp; 1/fan_in.
<b>Glorot</b> 2/(fan_in+fan_out) for sigmoid, <b>He</b> 2/fan_in for ReLU (which zeroes half the inputs), <b>LeCun</b> 1/fan_in for SELU.</li>
<li><b>Sigmoid:</b> slope at most 0.25, so the gradient shrinks in every layer; in layer 1 it is exactly 0 in float32.
The net stays at 10% (val loss 2.3026 = ln 10, pure guessing). <b>ReLU + He:</b> slope 1 for active neurons, gradient and std stay nearly constant, but training jumps
(val acc 0.17 &rarr; 0.57 &rarr; 0.41) because of &ldquo;dying&rdquo; neurons with slope 0.</li>
<li><b>ELU + He:</b> no vanishing, but He init is made for ReLU; ELU keeps part of the negative side, so the std grows to ~6 and the gradients
are large (~50): a mild explosion, visible as a drop to 0.27 val accuracy in epoch 2. <b>SELU + LeCun:</b> self-normalizing &mdash;
mean 0 / std 1 is a stable point, so the std stays at 0.97&ndash;1.05 through 100 layers; it trains most smoothly and is best (76.9%).</li>
</ul>
<div class="cols"><div style="flex:0.9">
{fig(I("histories_act, results_act = {}, {}"), 5, "Validation accuracy per epoch. Sigmoid is flat at 0.098, ReLU and ELU jump, SELU is on top in every epoch.", "100%")}
</div><div style="flex:1.1">
<p style="margin-top:2mm">All four nets need about the same time (51&ndash;54 s), so the differences come only from how well the gradient
flows. The order sigmoid &lt; ReLU &lt; ELU &lt; SELU matches the gradient check before training exactly.
5 epochs at lr 0.001 are few &mdash; all nets would improve with more training, but sigmoid would not, because its
first layers receive no gradient at all.</p>
</div></div>

<h2 class="pb">Task 3 &mdash; CIFAR-10: 20 hidden layers &times; 100, He init + ELU, Nadam + early stopping</h2>
<p>45,000 train / 5,000 validation / 10,000 test images, pixels scaled to 0&ndash;1. Early stopping on <code>val_loss</code>
(patience 5, best weights restored). With Batch Normalization (BN) every hidden layer becomes Dense &rarr; BN &rarr; ELU
({n_plain} &rarr; {n_bn} parameters). BN normalizes the input of each layer per mini-batch, so the learning rate is searched again.</p>
<div class="cols"><div>
{fig(I("lr_plain = find_lr("), 6, "Search without BN: a wide, flat valley; explodes above ~1e-2. Chosen lr = 9.6e-05.", "62%")}
</div><div>
{fig(I("lr_bn = find_lr("), 7, "Search with BN: flat up to 0.1, no explosion. Chosen lr = 1.9e-03 (about 20&times; higher).", "62%")}
</div></div>
<div class="cols"><div style="flex:1.35">
{table(["", "lr", "epochs", "best ep.", "val acc", "test acc", "s/epoch"], bn_rows, 1)}
{fig(I("lr_bn = find_lr(", 1), 8, "Without vs with BN (solid = validation, dotted = train). Both overfit after 6&ndash;8 epochs; BN ends higher.", "100%")}
</div><div style="flex:0.65">
<p><b>BN</b> allows a ~20&times; higher learning rate and gives +2 points test accuracy (46.0% vs 44.0%).
It starts higher (0.3722 vs 0.3314 val accuracy after epoch 1); the curves cross in epochs 3&ndash;5, then BN stays ahead.
But one epoch is ~1.5&times; slower (9.9 vs 6.5 s) and it trained 13 instead of 11 epochs, so it was not faster in total.
A dense net on raw pixels overfits early and stays near 45%.</p>
<p>Another rule for reading the search curve (end of the flat part) gave much larger rates (1.7e-3 / 4.6e-2)
and clearly worse results (33% / 36%), so &ldquo;half of the minimum&rdquo; was kept.</p>
</div></div>

<h3>Seven optimizers (same model without BN, own learning-rate search on 15,000 images, max 15 epochs)</h3>
<div class="cols"><div style="flex:1.1">
{table(["Optimizer", "lr", "epochs", "best ep.", "val acc", "test acc", "s/ep."], opt_rows, best_opt)}
</div><div style="flex:0.9">
{fig(I('print("optimizer | lr'), 9, "Training loss (left) and validation accuracy (right) per epoch. SGD (blue) stays clearly behind; "
     "Nadam (pink) and Nesterov (green) end on top.", "100%")}
</div></div>
<ul>
<li><b>SGD</b> is slowest (40.4%) and was still improving after 15 epochs. <b>Momentum</b> gains +4.6 points at almost the same lr, and
<b>Nesterov</b> (46.4%) is better again: the velocity term makes bigger steps in consistent directions.</li>
<li><b>AdaGrad</b> accepts the largest lr (1.1e-03) but slows itself down; <b>RMSProp</b> needs the smallest (2.5e-05). The chosen rates differ by
more than 40&times;, so one shared rate would not be a fair comparison.</li>
<li><b>Adam</b> is fastest early, then overfits (stopped at epoch 12); <b>Nadam</b> has the lowest training loss and the best test accuracy.
Time per epoch is similar (4.3&ndash;6.6 s); SGD is cheapest because it stores no extra values per weight.</li>
</ul>

<div class="note"><b>Conclusion.</b> (1) A learning-rate search per model and optimizer is essential: the good rates ranged
from 2.5e-05 to 0.075. (2) Early stopping must watch the metric that matters (<code>val_accuracy</code> for MNIST: {pct(mnist_acc)}).
(3) In a 100-layer net the activation and a matching initialization decide if it learns at all: sigmoid&rsquo;s
gradient vanishes (10%), SELU + LeCun keeps the signal at std &asymp; 1 and wins (76.9%). (4) BN allows a 20&times; larger rate
and gives higher accuracy at ~1.5&times; the time per epoch. (5) Nadam, Nesterov and Adam beat plain SGD; the dense
model itself limits CIFAR-10 to ~45%, a CNN would be the next step.</div>
"""
write_pdf("DAU500 Lab 3", body, "DAU500_Lab3_report.pdf")
