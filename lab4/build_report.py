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

XC_TEXT = ("Test accuracy {acc:.1%} after 5 epochs, although only ~10k weights (the last Dense layer) are trained "
           "&ndash; the frozen Xception already gives good general features (edges, textures, shapes) learned on ImageNet, "
           "so the new layer only has to learn how to combine them into 5 flower classes. From epoch 3 the validation "
           "accuracy stays at ~88% while training accuracy keeps growing: the head is too small to learn more from these "
           "features. My first run with SGD (lr 0.2, momentum 0.9, no decay) reached a similar accuracy (87.7%) but a test "
           "loss of 1.05: the learning rate was too high, the weights grew and the model became over-confident, also when "
           "wrong. Adam (lr 0.001) gave loss 0.30. Mistakes are mostly roses/tulips (similar color and shape). The next "
           "step would be to unfreeze the top layers and fine-tune with a small learning rate, which is too slow on a CPU "
           "(one epoch with the frozen base already takes ~2.3 min).")


# ---------------------------------------------------------------- Lab 4 report
code = load("lab4.ipynb")
I = lambda s, k=0: images_of(code, s)[k]
pool_shapes = text_of(code, "max_pool = keras.layers.MaxPool2D").strip()
cnn_sum = summary(code, "fcn = keras.Sequential(")
cmp_txt = text_of(code, "fcn = keras.Sequential(")
cmp_table = cmp_txt[cmp_txt.index("model | parameters"):].strip()
fcn_log = epochs(code, "fcn = keras.Sequential(", 0, 10)
all_ep = epochs(code, "fcn = keras.Sequential(").splitlines()
n_fcn = int(re.search(r"FCN\s+\|\s+[\d,]+\s+\|\s+(\d+)", cmp_table).group(1))
renum = lambda ls: "\n".join(re.sub(r"^Ep +\d+", f"Ep {i:2d}", l) for i, l in enumerate(ls, 1))
cnn_log = renum(all_ep[n_fcn:])
fcn_log = renum(all_ep[:n_fcn])
per_class = text_of(code, "from sklearn.metrics import recall_score").strip()
res_sum = summary(code, "resnet34 = build_resnet34()")
res_out = text_of(code, "resnet34 = build_resnet34()").strip()
res_small = epochs(code, "small_resnet = build_resnet34(") + "\n" + text_of(code, "small_resnet = build_resnet34(").strip().splitlines()[-1]
split = text_of(code, "class_names = sorted(").strip()
xc_sum = summary(code, "base_model = keras.applications.Xception(")
xc_txt = text_of(code, "history_fl = flower_model.fit(")
xc_log = epochs(code, "history_fl = flower_model.fit(") + "\n" + "\n".join(
    l for l in xc_txt.splitlines() if l.startswith(("training time", "Xception")))
xc_acc = float(re.search(r"test accuracy: ([\d.]+)", xc_txt).group(1))
acc = {m: float(a) for m, a in re.findall(r"(FCN|CNN)\s+\|.*\|\s+([\d.]+)$", cmp_table, re.M)}

body = f"""
<h1>DAU500 Lab 4 &ndash; Convolutional Neural Networks</h1>
<p>Filip Botlo &middot; Python 3.11, TensorFlow/Keras, CPU</p>

<h2>Task 1 &ndash; Convolution and pooling</h2>
<p>Two photos, converted to grayscale, and 4 hand-made 7&times;7 filters applied with <code>tf.nn.conv2d</code>
(padding SAME, stride 1).</p>
{img(I("china, flower = load_sample_image"))}
<p>The vertical-line filter (a column of 1s) makes vertical structures stronger and blurs horizontal ones
(the pagoda pillars stay sharp, the roof lines get smeared); the horizontal filter does the opposite. The blur
filter averages a 7&times;7 window. The Sobel filter keeps only places where brightness changes from left to
right &ndash; edges; flat areas (sky, background) become black. This is exactly what a CNN layer does, only
there the filter values are learned.</p>
{pre(pool_shapes)}
{img(I("max_pool = keras.layers.MaxPool2D"), "82%")}
<p><b>Max pooling</b> keeps the strongest value in each 2&times;2 block: the image has half the width and height
(4&times; less data), but bright thin lines survive. <b>Average pooling</b> takes the mean, so the result is
smoother and thin details get weaker. <b>Depth-wise pooling</b> takes the max over the 4 feature maps in every
pixel (4 channels &rarr; 1, size stays): the output shows, for each pixel, the strongest of the 4 filters. Here
the line filters win almost everywhere (they sum 7 pixels), so it looks like the line maps. Pooling gives a bit
of invariance to small shifts and reduces computation.</p>

<h2>Task 2 &ndash; Fashion MNIST: CNN vs fully connected network</h2>
<div class="cols"><div>
{pre(cnn_sum)}
</div><div>
{pre("FCN (Flatten-300-100-10)" + chr(10) + fcn_log)}
{pre("CNN" + chr(10) + cnn_log)}
</div></div>
<div class="cols"><div>
{pre(cmp_table)}
{pre(per_class)}
</div><div>
{img(I("fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))"))}
</div></div>
<p>The CNN is clearly better: {acc['CNN']:.1%} vs {acc['FCN']:.1%} test accuracy (~{(1 - acc['FCN']) / (1 - acc['CNN']):.1f}&times; fewer errors).
The FCN starts to overfit early (validation loss goes up while training loss goes down). The CNN uses the 2-D
structure: the same small filters slide over the whole image, so it learns local patterns (edges, collar,
sleeves) and finds them anywhere. The biggest gains are for the classes that look alike: Coat (+14%) and T-shirt (+12%);
Shirt is still the hardest class for both (it looks like T-shirt, Pullover and Coat). The price is speed: ~9&times; longer per epoch on the CPU, although the number of parameters is similar
&ndash; most of the computation is in the convolutions (each filter is applied at every
pixel), not in the weights. (Times are a bit higher than normal, other trainings ran on the CPU at the same time.)</p>

<h2>Task 3 &ndash; ResNet-34</h2>
<div class="cols"><div>
{pre(res_sum)}
</div><div>
{pre(res_out)}
<p>Built as in the book: 7&times;7 conv (stride 2) + max pool, then <b>16 residual units</b> (3&times;64, 4&times;128,
6&times;256, 3&times;512 filters; 33 conv layers + the dense layer = 34). Every unit = 2 conv layers with BN and
ReLU, and a skip connection that adds the input to the output (1&times;1 conv when the size changes). The skip
connections let the gradient flow directly back through the network, so even a very deep net can be trained.</p>
{pre(res_small)}
<p>A quick check (only 2 epochs on 10,000 Fashion MNIST images at 32&times;32, because training ~21M parameters on
a CPU is very slow) shows that the network really learns.</p>
</div></div>

<h2>Task 4 &ndash; Transfer learning: Xception on tf_flowers</h2>
{pre(split)}
<p>Pre-processing: each JPEG is decoded and resized to 224&times;224, then <code>xception.preprocess_input</code>
scales pixels to [-1, 1] (the way Xception was trained on ImageNet). Training images are also randomly flipped.
The base model is loaded without its ImageNet classifier (<code>include_top=False</code>) and <b>frozen</b>
(<code>trainable = False</code>); only the new head (global average pooling + Dense 5 softmax) is trained.</p>
<div class="cols"><div>
{pre(xc_sum)}
</div><div>
{pre(xc_log)}
</div></div>
{img(I("fig, ax = plt.subplots(1, 2, figsize=(9, 3))"), "62%")}
{img(I("fig, ax = plt.subplots(1, 2, figsize=(9, 3))", 1))}
<p>XC_TEXT</p>
"""
body = body.replace("XC_TEXT", XC_TEXT.format(acc=xc_acc))
write_pdf("DAU500 Lab 4", body, "DAU500_Lab4_report.pdf")
