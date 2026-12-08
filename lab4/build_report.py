"""Build a short A4 PDF report from the outputs saved in lab4.ipynb.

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

fig = lambda b, cap, w="100%": f'<figure>{img(b, w)}<figcaption>{cap}</figcaption></figure>'


def epoch_vals(code, snippet):
    """List of dicts (acc, loss, val_acc, val_loss, secs) for each epoch line of a verbose=2 fit."""
    out = []
    for l in text_of(code, snippet).splitlines():
        if "val_loss" in l and "step - " in l:
            d = {SHORT[k]: float(v) for k, v in re.findall(r"(\w+): ([\d.e+-]+)", l.split("step - ", 1)[1]) if k in SHORT}
            d["secs"] = int(re.search(r"- (\d+)s -", l).group(1))
            out.append(d)
    return out


def table(head, rows, best=None):
    th = "".join(f"<th>{h}</th>" for h in head)
    trs = "".join(f'<tr{" class=best" if k == best else ""}>' + "".join(f"<td>{c}</td>" for c in r) + "</tr>"
                  for k, r in enumerate(rows))
    return f'<table class="res"><tr>{th}</tr>{trs}</table>'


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
code { font-family: "DejaVu Sans Mono", monospace; font-size: 7.6pt; color: #16213A; }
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


# ---------------------------------------------------------------- read results from the notebook
code = load("lab4.ipynb")
I = lambda s, k=0: images_of(code, s)[k]
FM = "fcn = keras.Sequential("

pool = dict(re.findall(r"^(.+?)\s*:\s*(\(.*\))$", text_of(code, "max_pool = keras.layers.MaxPool2D"), re.M))

cmp_txt = text_of(code, FM)
res = {m: (p, int(n), float(s), float(a)) for m, p, n, s, a in
       re.findall(r"^(FCN|CNN)\s+\|\s+([\d,]+)\s+\|\s+(\d+)\s+\|\s+([\d.]+)\s+\|\s+([\d.]+)$", cmp_txt, re.M)}
ep_all = epoch_vals(code, FM)
ep_fcn, ep_cnn = ep_all[:res["FCN"][1]], ep_all[res["FCN"][1]:]
best = {m: min(range(len(e)), key=lambda i: e[i]["val_loss"]) for m, e in (("FCN", ep_fcn), ("CNN", ep_cnn))}
err_ratio = (1 - res["FCN"][3]) / (1 - res["CNN"][3])
recall = [(c, float(a), float(b)) for c, a, b in
          re.findall(r"^(\S+)\s+\|\s+([\d.]+)\s+\|\s+([\d.]+)$", text_of(code, "from sklearn.metrics import recall_score"), re.M)]
cnn_sum = summary(code, FM)

res_plain = [ANSI.sub("", o["data"]["text/plain"]) for o in cell(code, "resnet34 = build_resnet34()").outputs
             if "text/plain" in o.get("data", {})]
res_total = next(re.search(r"Total params: ([\d,]+)", t).group(1) for t in res_plain if "Total params" in t)
res_nontr = next(re.search(r"Non-trainable params: ([\d,]+)", t).group(1) for t in res_plain if "Non-trainable" in t)
units = re.findall(r"residual_unit\S* \(ResidualUnit\)\s*│\s*\(None, (\d+), \d+, (\d+)\)\s*│\s*([\d,]+)",
                   next(t for t in res_plain if "residual_unit" in t))
stages = []
for size, filt, p in units:
    if not stages or stages[-1][1] != filt:
        stages.append([size, filt, 0, p, p])
    stages[-1][2] += 1
    stages[-1][4] = p
res_ep = epoch_vals(code, "small_resnet = build_resnet34(")
res_line = text_of(code, "small_resnet = build_resnet34(").strip().splitlines()[-1]
res_time = int(re.search(r"time: (\d+) s", res_line).group(1))
res_acc = float(re.search(r"([\d.]+)$", res_line).group(1))

split = dict(re.findall(r"(train|valid|test) (\d+)", text_of(code, "class_names = sorted(")))
n_img = re.search(r"images: (\d+)", text_of(code, "class_names = sorted(")).group(1)
xc_plain = [ANSI.sub("", o["data"]["text/plain"]) for o in cell(code, "base_model = keras.applications.Xception(").outputs
            if "text/plain" in o.get("data", {})]
xc_trainable = next(re.search(r"Trainable params: ([\d,]+)", t).group(1) for t in xc_plain if t.strip().startswith("Trainable"))
xc_frozen = next(re.search(r"Non-trainable params: ([\d,]+)", t).group(1) for t in xc_plain if "Non-trainable" in t)
xc_ep = epoch_vals(code, "history_fl = flower_model.fit(")
xc_txt = text_of(code, "history_fl = flower_model.fit(")
xc_acc, xc_loss = map(float, re.search(r"test accuracy: ([\d.]+) \| test loss: ([\d.]+)", xc_txt).groups())
xc_time = int(re.search(r"training time: (\d+) s", xc_txt).group(1))

# ---------------------------------------------------------------- tables
cmp_rows = [[m, res[m][0], res[m][1], f"{res[m][2]:.1f}", f'{e[best[m]]["val_loss"]:.4f} (ep. {best[m] + 1})',
             f"<b>{res[m][3]:.4f}</b>" if m == "CNN" else f"{res[m][3]:.4f}"] for m, e in (("FCN", ep_fcn), ("CNN", ep_cnn))]
gains = sorted(recall, key=lambda r: r[2] - r[1], reverse=True)
rec_rows = [[c, f"{a:.3f}", f"{b:.3f}", f"+{100 * (b - a):.1f}"] for c, a, b in recall]
top = max(range(len(recall)), key=lambda k: recall[k][2] - recall[k][1])
stage_rows = [[k + 1, n, f"{s}&times;{s}&times;{f}", p1, p2] for k, (s, f, n, p1, p2) in enumerate(stages)]
res_rows = [[i + 1, f'{e["acc"]:.4f}', f'{e["loss"]:.4f}', f'{e["val_acc"]:.4f}', f'{e["val_loss"]:.4f}', f'{e["secs"]} s']
            for i, e in enumerate(res_ep)]
xc_rows = [[i + 1, f'{e["acc"]:.4f}', f'{e["loss"]:.4f}', f'{e["val_acc"]:.4f}', f'{e["val_loss"]:.4f}', f'{e["secs"]} s']
           for i, e in enumerate(xc_ep)]
xc_best = max(range(len(xc_ep)), key=lambda i: xc_ep[i]["val_acc"])
EP_HEAD = ["Epoch", "Train acc", "Train loss", "Val acc", "Val loss", "Time"]

body = f"""
<div class="head"><h1>DAU500 Lab 4 &mdash; Convolutional Neural Networks</h1>
<div class="sub">Filip Botlo &middot; Python 3.11, TensorFlow/Keras, CPU only</div></div>

<div class="keys">
<div class="key"><b>{res['CNN'][3]:.2%}</b><span>CNN test accuracy on Fashion MNIST (FCN: {res['FCN'][3]:.2%})</span></div>
<div class="key"><b>{err_ratio:.1f}&times;</b><span>fewer test errors with the CNN than with the fully connected net</span></div>
<div class="key"><b>{res_total}</b><span>parameters in my ResNet-34 (16 residual units)</span></div>
<div class="key"><b>{xc_acc:.2%}</b><span>flower test accuracy with frozen Xception, only {xc_trainable} weights trained</span></div>
</div>

<h2>1 &nbsp;Convolution and pooling by hand</h2>
<p>A <b>convolution</b> slides a small grid of numbers (a <i>filter</i>) over the image. At each position it multiplies
the filter with the pixels under it and adds everything up; the result is a new image, a <b>feature map</b>, that is bright
where the filter&rsquo;s pattern appears. The <b>stride</b> is the step size of the filter (1 = every pixel, 2 = every second
pixel, so half the size). <b>Padding</b> &ldquo;SAME&rdquo; adds zeros around the border so the output keeps the input size;
&ldquo;VALID&rdquo; adds nothing, so the output gets smaller. I made 4 filters of size 7&times;7 by hand and applied them with
<code>tf.nn.conv2d(gray, filters, strides=1, padding="SAME")</code> to two grayscale photos: output <b>{pool['feature maps']}</b>
&ndash; same 427&times;640 size, one channel per filter.</p>
{fig(I("china, flower = load_sample_image"),
     "Figure 1. Two photos (left) and the feature maps of my 4 filters (bright = strong answer). The <b>vertical-line</b> filter "
     "(a column of 1s) keeps the pagoda pillars and smears the roof lines; the <b>horizontal-line</b> filter does the opposite; "
     "<b>blur</b> (all 1/49) averages the window; <b>Sobel</b> is black on flat sky and background and bright only on edges. "
     "Each filter detects one simple pattern &ndash; a CNN layer does the same with learned filters.")}
<div class="cols"><div style="flex:1.9">
{fig(I("max_pool = keras.layers.MaxPool2D"),
     "Figure 2. Columns 1&ndash;3: a 120&times;120 crop of the vertical-line map and the same area after 2&times;2 max and average "
     "pooling (each pixel is now a 2&times;2 block). Max pooling keeps the thin bright lines; average pooling makes them softer. "
     "Column 4: depth-wise max over the 4 maps.")}
</div><div>
<p><b>Pooling</b> also slides a window over the map, but it has no weights: <b>max pooling</b> keeps the largest value of each
2&times;2 block, <b>average pooling</b> the mean. With stride 2 the map gets half as high and wide (4&times; less data), which saves
computation and gives some tolerance to small shifts. <b>Depth-wise pooling</b> (my own <code>DepthMaxPool</code> layer) takes
the max over the channels instead.</p>
{table(["Operation", "Output shape"], [["feature maps", pool["feature maps"]], ["max pool 2&times;2", pool["max pooling 2x2"]],
                                       ["avg pool 2&times;2", pool["avg pooling 2x2"]], ["depth-wise (4&rarr;1)", pool["depth-wise pool 4"]]])}
<p>427 &rarr; 213 because &ldquo;valid&rdquo; pooling drops the last odd row. The depth-wise map looks like a normal photo: the
line filters (sum of 7 pixels) give the biggest values, so they win in almost every pixel.</p>
</div></div>

<h2 class="pb">2 &nbsp;Fashion MNIST: CNN vs fully connected network</h2>
<p>Both nets get the same data (55,000 train / 5,000 validation / 10,000 test images, 28&times;28), the Nadam optimizer and
<code>EarlyStopping(patience=3, restore_best_weights=True)</code>. The <b>FCN</b> (Flatten &rarr; 300 &rarr; 100 &rarr; 10) sees the image
as a flat list of 784 numbers. The <b>CNN</b> uses two blocks Conv&nbsp;3&times;3 &rarr; Conv&nbsp;3&times;3 &rarr; MaxPool (32 and 64 filters,
&ldquo;same&rdquo; padding, 28 &rarr; 14 &rarr; 7), then Dense 128 + Dropout 0.5.</p>
<div class="cols"><div>
{pre("CNN" + chr(10) + cnn_sum)}
</div><div>
{table(["Model", "Params", "Epochs", "s/epoch", "Best val loss", "Test acc"], cmp_rows, best=1)}
<p>The CNN reaches <b>{res['CNN'][3]:.4f}</b> vs {res['FCN'][3]:.4f}: the test error falls from {1 - res['FCN'][3]:.1%} to
{1 - res['CNN'][3]:.1%} ({err_ratio:.1f}&times; fewer mistakes). Its 4 conv layers have only 64,992 weights &ndash; the Dense 128 layer
alone has 401,536 &ndash; because a 3&times;3 filter reuses the same weights at every position (<b>weight sharing</b>). The price is
time: {res['CNN'][2]:.1f} s vs {res['FCN'][2]:.1f} s per epoch (~{res['CNN'][2] / res['FCN'][2]:.0f}&times;), since every filter is computed at
every pixel. Both nets stopped after 10 epochs and restored the epoch-7 weights.</p>
</div></div>
<div class="cols"><div style="flex:1.6">
{fig(I("fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))"),
     "Figure 3. Loss (left) and accuracy (right) per epoch; dotted = training, solid = validation. The CNN validation loss (red) "
     f"stays far below the FCN (orange) in every epoch. The FCN overfits: its training loss keeps falling while its validation loss rises "
     f"again after epoch 7. After one epoch the CNN already has {ep_cnn[0]['val_acc']:.4f} validation accuracy, more than the FCN ever reaches "
     f"({max(e['val_acc'] for e in ep_fcn):.4f}).")}
</div><div>
{table(["Class", "FCN", "CNN", "Gain"], rec_rows, best=top)}
</div></div>
<p><b>Recall per class</b> (share of each class&rsquo;s test images classified correctly): the CNN is better on every class. The biggest
gains are for {gains[0][0]} (+{100 * (gains[0][2] - gains[0][1]):.1f} points) and {gains[1][0]} (+{100 * (gains[1][2] - gains[1][1]):.1f}),
which look like other upper-body clothes and need local details (collar, zip, sleeves). Shirt stays the hardest class for both nets.</p>

<h2>3 &nbsp;ResNet-34 with a custom ResidualUnit</h2>
<div class="cols"><div>
<p>A <b>residual unit</b> has a main path Conv&nbsp;3&times;3 &rarr; BatchNorm &rarr; ReLU &rarr; Conv&nbsp;3&times;3 &rarr; BatchNorm, and a
<b>skip connection</b>: the input is added to the output, <code>relu(F(x) + x)</code>. So the unit only learns the <i>difference</i> to
its input, and during training the gradient can flow straight back through the &ldquo;+&nbsp;x&rdquo; path without fading. That is why
34 layers can be trained. When a new stage starts (stride 2, twice the filters), <i>x</i> and <i>F(x)</i> have different shapes, so the
skip path gets a 1&times;1 conv with stride 2. ResNet-34 = Conv 7&times;7 (stride 2) + MaxPool, 16 units, global average pooling and a
Dense softmax: 1 + 16&times;2 + 1 = 34 layers, <b>{res_total}</b> parameters ({res_nontr} non-trainable BatchNorm statistics).
Two random 224&times;224 images give an output (2, 1000) whose rows sum to 1.</p>
</div><div>
{table(["Stage", "Units", "Output", "1st unit", "Other units"], stage_rows)}
<p>The size halves and the filters double at each stage. The first unit of a stage has fewer weights, because its first conv
gets only half as many input channels.</p>
</div></div>
<p><b>Training check</b> (2 epochs, 10,000 Fashion MNIST images resized to 32&times;32&times;3, Nadam):</p>
{table(EP_HEAD, res_rows)}
<p>The loss falls, so the network learns: test accuracy <b>{res_acc:.4f}</b> on 2,000 images after {res_time} s. The weak validation
score after epoch 1 is probably due to BatchNorm moving averages that had not settled yet. A full training is not practical on a CPU.</p>

<h2 class="pb">4 &nbsp;Transfer learning: frozen Xception on tf_flowers</h2>
<p><b>Transfer learning</b> reuses a network trained on a big dataset. Xception learned general features (edges, textures, shapes) on
ImageNet; I load it without its 1000-class classifier (<code>include_top=False</code>), <b>freeze</b> it (<code>trainable = False</code>)
and add a new head: global average pooling (7&times;7&times;2048 &rarr; 2048) and Dense 5 softmax. Only {xc_trainable} weights are trained;
{xc_frozen} stay fixed. Data: {n_img} photos in 5 classes, shuffled once with seed 42 and split without overlap into
<b>{split['train']} train / {split['valid']} validation / {split['test']} test</b>. Images are resized to 224&times;224 and scaled to [&minus;1, 1] with
<code>xception.preprocess_input</code> (as in the original training); training images are also randomly flipped.</p>
<div class="cols"><div style="flex:0.85">
{table(EP_HEAD, xc_rows, best=xc_best)}
<p>Adam (lr 0.001), 5 epochs, {xc_time} s. Test accuracy <b>{xc_acc:.4f}</b>, test loss <b>{xc_loss:.4f}</b>. Validation accuracy is
{xc_ep[0]['val_acc']:.4f} after one epoch and stays near 0.88 from epoch 3, while training accuracy keeps rising.</p>
</div><div>
{fig(I("fig, ax = plt.subplots(1, 2, figsize=(9, 3))"),
     "Figure 4. Loss and accuracy per epoch (blue = training, orange = validation). Validation flattens after epoch 3; the gap stays "
     "small, so there is no strong overfitting, but the small head has learned most of what it can from the frozen features.")}
</div></div>
{fig(I("fig, ax = plt.subplots(1, 2, figsize=(9, 3))", 1),
     "Figure 5. Eight test photos with the predicted class and its probability (green = correct, red = wrong). 6 of 8 are correct, "
     "mostly with high confidence (daisy 99% and 100%). Both mistakes are pink flowers predicted as tulips (76% and 33%) &ndash; "
     "similar colour and shape, and the 33% shows the model was unsure.")}
{table(["Optimizer (head only)", "Test accuracy", "Test loss", "Comment"],
       [["SGD, lr 0.2, momentum 0.9 (first run)", "0.877", "1.05", "learning rate too high &rarr; over-confident, also when wrong"],
        ["Adam, lr 0.001", f"{xc_acc:.4f}", f"{xc_loss:.4f}", "similar accuracy, much better calibrated"]], best=1)}

<div class="note"><b>Conclusion.</b> A convolution is a small filter slid over the image; padding and stride control the output size,
and pooling shrinks the maps while keeping the strongest (max) or average signal. On Fashion MNIST a CNN clearly beats a fully
connected net ({res['CNN'][3]:.2%} vs {res['FCN'][3]:.2%}) thanks to local filters and weight sharing, at about {res['CNN'][2] / res['FCN'][2]:.0f}&times;
the compute. Skip connections make a 34-layer ResNet trainable, but it is too slow to train fully on a CPU. Transfer learning is the most
efficient: a frozen Xception plus {xc_trainable} new weights reaches {xc_acc:.2%} on 5 flower classes in 5 epochs. The next step would be
fine-tuning the top Xception layers with a small learning rate, which needs a GPU.</div>
"""
write_pdf("DAU500 Lab 4", body, "DAU500_Lab4_report.pdf")
