"""Build a short A4 PDF report from the outputs saved in lab2_lora.ipynb and lab2b_lamp_training.ipynb.

Run the notebooks first (Run All, then save), then:  python build_report.py
"""
import html
import os
import re
import shutil
import subprocess

import nbformat

HERE = os.path.dirname(os.path.abspath(__file__))
esc = html.escape


# ---------------------------------------------------------------- helpers
def load(name):
    nb = nbformat.read(os.path.join(HERE, name), as_version=4)
    return [c for c in nb.cells if c.cell_type == "code"]


code_a = load("lab2_lora.ipynb")
code_b = load("lab2b_lamp_training.ipynb")


def cell(code, snippet):
    return next(c for c in code if snippet in c.source)


def text_of(snippet, code=code_a):
    """Printed text of the code cell containing `snippet`."""
    return "".join(o.get("text", "") for o in cell(code, snippet).outputs if o.get("name") == "stdout")


def images_of(snippet):
    return [o["data"]["image/png"] for o in cell(code_a, snippet).outputs if "image/png" in o.get("data", {})]


def train_log(snippet):
    """(step, train loss, val loss) rows of the Trainer table (HTML output)."""
    h = next(o["data"]["text/html"] for o in cell(code_a, snippet).outputs if "text/html" in o.get("data", {}))
    return [(int(s), float(t), float(v)) for s, t, v in
            re.findall(r"<tr>\s*<td>(\d+)</td>\s*<td>([\d.]+)</td>\s*<td>([\d.]+)</td>", h)]


def num(pattern, text, cast=float):
    return cast(re.search(pattern, text).group(1).replace(",", ""))


def qa(text):
    """List of (question, answer) from 'Q: ...' / 'A: ...' lines."""
    return re.findall(r"Q: (.*?)\s*\nA: (.*)", text)


def result_table(snippet):
    """Rows of the 'setting | trainable parameters | training time (s) | accuracy after' table."""
    t = text_of(snippet)
    return [l.split(" | ") for l in t[t.index("setting |"):].splitlines()[1:] if " | " in l]


def img(b64, width):
    return f'<img src="data:image/png;base64,{b64}" style="width:{width}">'


def table(head, rows, best=None, widths=None, cls="res"):
    cols = "".join(f'<col style="width:{w}">' for w in widths) if widths else ""
    th = "".join(f"<th>{h}</th>" for h in head)
    body = "".join(f'<tr{" class=best" if i == best else ""}>' + "".join(f"<td>{c}</td>" for c in r) + "</tr>"
                   for i, r in enumerate(rows))
    return f'<table class="{cls}"><colgroup>{cols}</colgroup><tr>{th}</tr>{body}</table>'


pct = lambda x: f"{100 * x:.1f}&nbsp;%"
short = lambda s, n: esc(s if len(s) <= n else s[:n].rsplit(" ", 1)[0].rstrip(",.") + " …")

# ---------------------------------------------------------------- Lab 2 (lab2_lora.ipynb)
s1 = text_of("my_questions = [")
n_params = num(r"base model: ([\d,]+)", s1, int)
base_qa = qa(s1)

s3 = text_of("acc_before = accuracy(")
acc_before = num(r"BEFORE fine-tuning: ([\d.]+)", s3)
share_pos = num(r"test set: ([\d.]+)", s3)

s4 = text_of("lora_model, info = train_lora(")
trainable = num(r"Trainable parameters: ([\d,]+)", s4, int)
train_s = num(r"Training time: (\d+)", s4, int)
log4 = train_log("lora_model, info = train_lora(")

s5 = text_of("acc_after = accuracy(")
acc_after = num(r"AFTER: ([\d.]+)", s5)
my_reviews = re.findall(r"^(positive|negative) <- (.*)$", s5, re.M)
france_after = qa(s5)[0][1]

s6 = text_of("lora_model.save_pretrained(")
adapter_mb = num(r"disk: ([\d.]+) MB", s6)
acc_reload = num(r"reloaded model: ([\d.]+)", s6)

r7a, r7b = result_table("for r in [1, 8, 64]"), result_table("my_experiment =")
best_a = max(range(len(r7a)), key=lambda i: float(r7a[i][3]))
best_b = max(range(len(r7b)), key=lambda i: float(r7b[i][3]))

facts = text_of("my_pairs = [")
before_txt, after_txt = facts.split("--- AFTER training on my data ---")
f_before, f_after = qa(before_txt), qa(after_txt)

# my comments on the own reviews (same order as my_reviews in the notebook)
review_note = ["", "", "", "", "", "irony: right (&ldquo;fell asleep&rdquo;)",
               '<span class="bad">wrong</span>: negation', "mixed: right", "Slovak: right",
               "not a review"]
base_note = ['<span class="ok">correct</span>', '<span class="ok">correct</span>',
             "good: it cannot know", '<span class="bad">fails</span>: it only repeats the question']
fact_kind = ["training", "training", "training", "new wording", "new wording", "new wording",
             "never given", "unrelated"]
fact_note = ['<span class="ok">correct</span>'] * 4 + [
    '<span class="bad">wrong</span> (Aug 2024)', "half right (the students call it Bubbles)",
    '<span class="bad">made up</span>', '<span class="ok">correct</span>']

# ---------------------------------------------------------------- Lab 2b (lab2b_lamp_training.ipynb)
VERDICT = re.compile(r"(OK|NOT VALID JSON|WRONG, should be [○●]{3})\s*$")


def test_rows(snippet):
    rows = {}
    for line in text_of(snippet, code_b).splitlines():
        m = VERDICT.search(line)
        if line[:1] in "○●" and m and " -> " in line:
            left, got = line[:m.start()].rstrip().split(" -> ", 1)
            rows[left[3:].strip()] = (left[:3], re.sub(r"\s{2,}", "  ", got.strip()), m.group(1))
    return rows


t_before, t_after = test_rows("results_before = run_test("), test_rows("results_after = run_test(")
tot = text_of("results_after = run_test(", code_b)
n_before = num(r"WITHOUT training: (\d+) of", tot, int)
n_after = num(r"WITH training:\s+(\d+) of", tot, int)
n_test = num(r"WITH training:\s+\d+ of (\d+)", tot, int)

b_answer = text_of("SYSTEM_INSTRUCTIONS =", code_b).split("ANSWER:", 1)[1]
b_answer = " ".join(b_answer.split())
b_lora = text_of("TRAIN_NOW = False", code_b)
all_params = num(r"all params: ([\d,]+)", b_lora, int)
adapter_kb = num(r"training: (\d+) kB", b_lora, int)
lamp_params = all_params - n_params

mine = text_of("my_commands = [", code_b).split("WITH training")[1]
mine = re.findall(r"^\s+(.*?)\s+-> ([○●]{3})\s+(.*)$", mine, re.M)
mine_note = {"trun on teh secnd led": '<span class="bad">wrong</span>: LED3, not LED2',
             "turn on led 4": "unchanged, but no &ldquo;Sorry&rdquo;",
             "zapni vsetky svetla": "unchanged, but no &ldquo;Sorry&rdquo;",
             "turn on all leds except led 2": '<span class="bad">wrong</span>: the opposite',
             "it is too dark in here": '<span class="bad">wrong</span>: seen as unclear'}
chat = re.findall(r"You: (.*)\n\s+([○●]{3})\s+(.*)", text_of("USE_TRAINED_MODEL = True", code_b))

compare = ["swap the state of led1", "can you toggle the third led?", "leave only the first one on",
           "kill the second light", "it is too bright, turn off two and three",
           "what is your favourite colour?", "dim the lights"]


def got_cell(r):
    ok = r[2] == "OK"
    v = "OK" if ok else ("not valid JSON" if r[2].startswith("NOT") else "wrong")
    lamps = r[1][:3]
    shown = lamps if all(ch in "○●" for ch in lamps) else ""
    return f'{shown} <span class="{"ok" if ok else "bad"}">{v}</span>'


def correct_lamps(c):
    """The correct lamps: a WRONG verdict names them, and an OK answer has them."""
    for r in (t_before[c], t_after[c]):
        if r[2].startswith("WRONG"):
            return r[2][-3:]
        if r[2] == "OK":
            return r[1][:3]


cmp_rows = [[t_before[c][0], esc(c), correct_lamps(c), got_cell(t_before[c]), got_cell(t_after[c])] for c in compare]

# ---------------------------------------------------------------- HTML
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
/* lab-specific additions */
table.res.sm { font-size: 7.4pt; } table.res.sm td, table.res.sm th { padding: 0.6mm 1.3mm; }
.ok { color: #15803D; font-weight: 700; } .bad { color: #B91C1C; font-weight: 700; }
.formula { text-align: center; font-size: 10pt; margin: 1.2mm 0; color: #16213A; }
.imgrow { display: flex; gap: 1mm; justify-content: center; }
code { font-family: "DejaVu Sans Mono", monospace; font-size: 7.4pt; background: #F4F6FA; padding: 0 0.6mm; }
.cap { font-size: 7.5pt; color: #6B7280; text-align: center; margin: 0.8mm 0; }
"""

base_txt = " &nbsp;&middot;&nbsp; ".join(f"<i>{esc(q)}</i> &rarr; &ldquo;{short(a, 70)}&rdquo; ({n})" for (q, a), n in zip(base_qa, base_note))
log_rows = [[s, f"{t:.3f}", f"{v:.3f}"] for s, t, v in log4]
rev_rows = [[esc(r), p, n] for (p, r), n in zip(my_reviews, review_note)]
a_rows = [[r[0], f"{int(r[1]):,}", r[2], f"{float(r[3]):.3f}"] for r in r7a]
b_rows = [[r[0].replace(" training reviews", ""), f"{int(r[1]):,}", r[2], f"{float(r[3]):.3f}"] for r in r7b]
fact_rows = [[esc(q) + f' <span class="sub">({k})</span>', short(b, 52), short(a, 75), n]
             for (q, b), (_, a), k, n in zip(f_before, f_after, fact_kind, fact_note)]
mine_rows = [[short(t, 50), l, esc(m), mine_note.get(t, '<span class="ok">OK</span>')] for t, l, m in mine]

imgs4 = images_of("lora_model, info = train_lora(")
imgs7a, imgs7b = images_of("for r in [1, 8, 64]"), images_of("my_experiment =")
imgs8 = images_of("my_pairs = [")
gain_1_8 = float(r7a[1][3]) - float(r7a[0][3])
gain_8_64 = float(r7a[2][3]) - float(r7a[1][3])
gain_250_1000 = float(r7b[2][3]) - float(r7b[1][3])
sm = dict(cls="res sm")

doc = f"""<!doctype html><html><head><meta charset="utf-8"><title>DAU500 Lab 2</title><style>{CSS}</style></head><body>
<div class="head"><h1>DAU500 Lab 2 &mdash; Fine-tuning with LoRA</h1>
<div class="sub">Filip Botlo &middot; SmolLM2-135M-Instruct, SST-2, PyTorch + PEFT, CPU</div></div>

<div class="keys">
<div class="key"><b>{pct(acc_before)} &rarr; {pct(acc_after)}</b><span>sentiment accuracy, 300 SST-2 test reviews</span></div>
<div class="key"><b>{trainable:,}</b><span>trainable parameters = {100 * trainable / n_params:.2f}&nbsp;% of {n_params / 1e6:.1f}&nbsp;M</span></div>
<div class="key"><b>{adapter_mb:.2f} MB</b><span>saved adapter (base model ~270&nbsp;MB)</span></div>
<div class="key"><b>{n_before}/{n_test} &rarr; {n_after}/{n_test}</b><span>lamp commands correct (Lab 2b)</span></div>
</div>

<h2>1. Method: LoRA</h2>
<div class="cols"><div style="flex:1.3">
<p>LoRA keeps every weight matrix W of the model <b>frozen</b> and trains two small matrices A and B next to it:</p>
<p class="formula">h = W&middot;x + (&alpha;/r)&middot;B&middot;A&middot;x &nbsp;&nbsp;&nbsp; A: r&times;d<sub>in</sub>, &nbsp;B: d<sub>out</sub>&times;r</p>
<p><b>B starts at zero</b>, so training starts from exactly the base model. Settings: r = 8, &alpha; = 16 (scale 2),
dropout 0.05, adapters on <code>q_proj</code> and <code>v_proj</code> in all 30 layers. Training: learning rate 5e-4,
batch 16, 1 epoch on 1,000 reviews = 63 steps. The prompt tokens get the label &minus;100, so the loss counts only the answer word. (v_proj is smaller because of grouped-query attention.)</p>
</div><div>
{table(["matrix", "d_in &times; d_out", "r&middot;(d_in + d_out)"],
       [["q_proj", "576 &times; 576", "8&middot;1152 = 9,216"], ["v_proj", "576 &times; 192", "8&middot;768 = 6,144"],
        ["per layer", "", "15,360"], ["&times; 30 layers", "", f"<b>{trainable:,}</b>"]], widths=["30%", "30%", "40%"])}
</div></div>

<h2>2. Base model (before fine-tuning)</h2>
<p>{n_params:,} parameters. My questions: {base_txt}.</p>
<p>The model knows simple English facts, but hardly any Slovak. On the sentiment task it reaches <b>{pct(acc_before)}</b>: it answers &ldquo;negative&rdquo; for almost every review. This is worse
than always answering &ldquo;positive&rdquo; ({pct(share_pos)} of the test set). The prediction compares only the scores of the tokens
&ldquo;negative&rdquo; and &ldquo;positive&rdquo; after the prompt.</p>

<h2>3. Fine-tuning with LoRA (r = 8)</h2>
<div class="cols"><div style="flex:1.15">
<p>{trainable:,} of {n_params:,} weights are trained ({100 * trainable / n_params:.2f}&nbsp;%). One epoch took {train_s}&nbsp;s
on the CPU. The loss (how wrong the model is on the answer word) at the logged steps:</p>
{table(["step"] + [str(r[0]) for r in log4], [["train loss"] + [f"{r[1]:.3f}" for r in log4],
                                               ["val loss"] + [f"{r[2]:.3f}" for r in log4]], **sm)}
<p>The loss falls fastest in the first ~20 steps. The training loss jumps a little, because each value comes from only a few
batches. The validation loss (100 reviews never used for training) keeps falling slowly and never rises: <b>no overfitting</b>.</p>
</div><div style="flex:0.85">
<figure>{img(imgs4[0], "78%")}<figcaption>Figure 1. Training (blue) and validation (orange) loss, r = 8.</figcaption></figure>
</div></div>

<h2>4. After fine-tuning</h2>
<div class="cols"><div style="flex:1.6">
{table(["my review", "answer", "comment"], rev_rows, widths=["62%", "13%", "25%"], **sm)}
</div><div>
<p><b>Accuracy {pct(acc_before)} &rarr; {pct(acc_after)}</b> on the same 300 test reviews.</p>
<p>The adapter is <b>{adapter_mb:.2f}&nbsp;MB</b> ({trainable:,} &times; 4 bytes + config). Loaded again on a fresh base
model it gives the same accuracy, {acc_reload:.3f}.</p>
<p>Clear reviews are correct, also the Slovak one. The negation &ldquo;not boring&rdquo; fools the model (&ldquo;boring&rdquo; wins),
and a sentence that is not a review still gets one of the two labels.</p>
<p>&ldquo;What is the capital of France?&rdquo; still gives &ldquo;{esc(france_after)}&rdquo; General knowledge is not forgotten.</p>
</div></div>

<h2 class="pb">5. Experiments: rank r and number of training reviews</h2>
<div class="cols"><div>
<h3>7a &ndash; rank r (&alpha; = 2r, so the scale stays 2)</h3>
{table(["r", "trainable params", "time (s)", "accuracy"], a_rows, best=best_a)}
</div><div>
<h3>7b &ndash; number of training reviews (r = 8)</h3>
{table(["reviews", "trainable params", "time (s)", "accuracy"], b_rows, best=best_b)}
</div></div>
<figure style="margin-top:1mm"><div class="imgrow">{"".join(img(b, "20%") for b in imgs7a)}</div>
<div class="imgrow">{"".join(img(b, "20%") for b in imgs7b)}</div></figure>
<p class="cap">Figure 2. Loss curves of the six runs (blue = training, orange = validation). Top row: r = 1, 8, 64.
Bottom row: 100, 250, 1000 reviews (7, 16 and 63 steps). A larger r starts lower and ends lower; with 100 reviews both curves are still falling when training stops.</p>
<ul>
<li><b>Rank:</b> r = 1 &rarr; 8 gives +{100 * gain_1_8:.1f} points, but r = 8 &rarr; 64 (8&times; more parameters) only
+{100 * gain_8_64:.1f}. The gain gets smaller and smaller. The time hardly changes, because most of the work is in the
frozen base model. r = 8 is a good compromise.</li>
<li><b>Data:</b> 100 reviews (7 steps) are too few: the accuracy stays at the start level. 250 &rarr; 1,000 reviews gives
+{100 * gain_250_1000:.1f} points, so <b>the amount of data matters more than the rank</b>.</li>
<li><b>Noise:</b> the same setting (r = 8, 1,000 reviews) gave {acc_after:.3f}, {float(r7a[1][3]):.3f} and {float(r7b[2][3]):.3f}
in three runs, so differences of about 1 point are run-to-run noise.</li>
</ul>

<h2>6. Teaching the model new facts (invented dishwashing robot VASK-3)</h2>
<p>22 question&ndash;answer pairs, r = 16, &alpha; = 32, adapters on q/k/v/o, learning rate 1e-3, 30 epochs (180 steps).</p>
<div class="cols"><div style="flex:2.7">
{table(["question", "before training", "after training", "verdict"], fact_rows, widths=["27%", "30%", "29%", "14%"], **sm)}
</div><div>
<figure>{img(imgs8[0], "100%")}<figcaption>Figure 3. The loss on the 22 pairs falls to almost 0 by step 50: the answers are
memorised. The &ldquo;val loss&rdquo; uses the same pairs, so it says nothing about new questions.</figcaption></figure>
</div></div>
<p>Before training the model invents a different answer every time. After training it repeats the training answers word for
word, but only one of three reworded questions is fully right, and it <b>makes up a price</b> that was never given instead of
saying &ldquo;I don't know&rdquo;. It mostly memorised sentences, not facts. Paris is still correct.</p>

<h2 class="pb">7. Lab 2b &ndash; the lamp assistant</h2>
<div class="keys">
<div class="key"><b>{n_before} / {n_test}</b><span>correct without training (same prompt)</span></div>
<div class="key"><b>{n_after} / {n_test}</b><span>correct with LoRA training</span></div>
<div class="key"><b>{lamp_params:,}</b><span>adapter parameters (r = 16 on q/k/v/o)</span></div>
<div class="key"><b>{adapter_kb:,} kB</b><span>adapter file (float16), model ~270&nbsp;MB</span></div>
</div>
<p>The prompt from <code>llm_main.py</code> (answer only with JSON: led1&ndash;led3 + message) is given to SmolLM2-135M. For
&ldquo;turn on led 2&rdquo; with all lamps off the base model answers <code>{esc(b_answer)}</code>: valid JSON, but all lamps on and
the template message copied. An answer is correct only if it is valid JSON <b>and</b> all three lamps are right
({n_test} commands: 20 written by hand with new words, 15 from the generator; &#9679; = on, &#9675; = off).</p>

<h3>Training data generated by code, and the training</h3>
<div class="cols"><div>
<ul>
<li><code>random_example()</code> picks a <b>random LED state</b>, then one of 6 kinds of command with weights:
one LED 30, two LEDs 20, all 12, toggle 12, only one 12, unclear 14.</li>
<li>The words come from lists: 8 names per lamp (<code>NAMES</code>), 7 <code>ON</code> / 7 <code>OFF</code> templates,
9 <code>WRAP</code> frames (&ldquo;please &hellip;&rdquo;, &ldquo;can you &hellip;?&rdquo;).</li>
<li>The code <b>calculates the correct new state</b> and the JSON target with a fixed message, so all 2,000 answers are right.
The (state, command) pairs of the test are excluded.</li>
</ul>
</div><div>
<ul>
<li>LoRA r = 16, &alpha; = 32 on <code>q/k/v/o_proj</code>: 61,440 per layer &times; 30 = {lamp_params:,} parameters
(= {all_params:,} &minus; {n_params:,}). Only A and B are trained.</li>
<li>The prompt tokens get the label &minus;100: <b>the loss is only on the JSON answer</b>.</li>
<li>3 epochs, batch 8, learning rate 5e-4 = 750 steps. The notebook loads the finished adapter from <code>lamp_adapter.zip</code>.</li>
</ul>
</div></div>

<h3>Same commands, without and with training ({len(compare)} of the {n_test})</h3>
{table(["before", "command", "correct", "without training", "with training"], cmp_rows,
       widths=["9%", "43%", "10%", "20%", "18%"], **sm)}
<p>Without training the model copies the template message and ignores the current state; its {n_before} correct answers are
mostly luck. With training all {n_after} are correct, also state-dependent commands and hand-written ones with new words.</p>

<h3>My own commands (trained model, lamps carried over from line to line)</h3>
{table(["command", "lamps", "message", "verdict"], mine_rows, widths=["38%", "6%", "35%", "21%"], **sm)}

<h3>Chat with the lamp board (Step 7, trained model)</h3>
<p>{" &nbsp;&middot;&nbsp; ".join(f"&ldquo;{esc(t)}&rdquo; &rarr; {l}" for t, l, m in chat)}</p>
<p>All {len(chat)} are correct; &ldquo;toggle led 1&rdquo; uses the state read from the board. In the saved run a helper cell typed
the commands. To chat yourself, skip that cell and type in the VS Code input box at the top (an empty line stops).</p>

<div class="note"><b>Conclusion.</b> Training only {100 * trainable / n_params:.2f}&nbsp;% of the weights ({adapter_mb:.2f}&nbsp;MB) raises the
sentiment accuracy from {pct(acc_before)} to {pct(acc_after)}; more data helps more than a larger rank, and a few invented facts are
memorised rather than learned. For the lamp assistant, code-generated data and a {adapter_kb:,}&nbsp;kB adapter lift the same prompt
from {n_before} to {n_after} of {n_test}. Outside the generator's patterns (typos, &ldquo;except&rdquo;, &ldquo;too dark&rdquo;) the model
guesses, so such examples should be added to the generator.</div>
</body></html>"""

html_path = os.path.join(HERE, "_report.html")
pdf_path = os.path.join(HERE, "DAU500_Lab2_report.pdf")
with open(html_path, "w", encoding="utf-8") as f:
    f.write(doc)
chrome = shutil.which("google-chrome") or shutil.which("chromium")
subprocess.run([chrome, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                f"--print-to-pdf={pdf_path}", "file://" + html_path],
               check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
os.remove(html_path)
print("Report written:", pdf_path)
