"""Build a short A4 PDF report from the outputs saved in lab2_lora.ipynb.

Run the notebook first (Run All, then save), then:  python build_report.py
"""
import html
import os
import re
import shutil
import subprocess

import nbformat

HERE = os.path.dirname(os.path.abspath(__file__))
nb = nbformat.read(os.path.join(HERE, "lab2_lora.ipynb"), as_version=4)
code = [c for c in nb.cells if c.cell_type == "code"]


def cell(snippet):
    return next(c for c in code if snippet in c.source)


def text_of(snippet):
    """Printed text of the code cell containing `snippet`."""
    return "".join(o.get("text", "") for o in cell(snippet).outputs if o.get("name") == "stdout")


def images_of(snippet):
    return [o["data"]["image/png"] for o in cell(snippet).outputs if "image/png" in o.get("data", {})]


def train_log(snippet):
    """Step / training loss / validation loss table printed by the Trainer (HTML output)."""
    h = next(o["data"]["text/html"] for o in cell(snippet).outputs if "text/html" in o.get("data", {}))
    rows = re.findall(r"<tr>\s*<td>(\d+)</td>\s*<td>([\d.]+)</td>\s*<td>([\d.]+)</td>", h)
    return "Step  train loss  val loss\n" + "\n".join(f"{s:>4}  {float(t):10.3f}  {float(v):8.3f}" for s, t, v in rows)


def table(snippet):
    t = text_of(snippet)
    return t[t.index("setting |"):].strip()


img = lambda b, w="31%": f'<img src="data:image/png;base64,{b}" style="width:{w}">'
pre = lambda t: f"<pre>{html.escape(t.strip())}</pre>"

step1 = text_of("my_questions = [").replace("\n\n", "\n")
step3 = text_of("acc_before = accuracy(")
step4 = text_of("lora_model, info = train_lora(")
step5 = text_of("acc_after = accuracy(").replace("\n\n", "\n")
step6 = text_of("lora_model.save_pretrained(")
t7a, t7b = table("for r in [1, 8, 64]"), table("my_experiment =")
facts = text_of("my_pairs = [")
before, after = facts.split("--- AFTER training on my data ---")
before = before.replace("--- BEFORE training on my data ---", "").strip()
short = lambda t: "\n".join(l[:115] + (" ..." if len(l) > 115 else "") for l in t.splitlines() if l.strip())

# ---- Lab 2b: the lamp assistant (lab2b_lamp_training.ipynb) ----
nb_b = nbformat.read(os.path.join(HERE, "lab2b_lamp_training.ipynb"), as_version=4)
code_b = [c for c in nb_b.cells if c.cell_type == "code"]


def text_b(snippet):
    c = next(c for c in code_b if snippet in c.source)
    return "".join(o.get("text", "") for o in c.outputs if o.get("name") == "stdout")


def test_lines(snippet, n=9):
    """First n result lines of a test + the summary line (lines shortened to fit the page)."""
    lines = [l for l in text_b(snippet).splitlines() if l.strip()]
    rows = [l for l in lines if l[:1] in "○●"]
    total = [l for l in lines if "correct" in l and l[:1] not in "○●"]
    cut = lambda l: re.sub(r"[ \t]{2,}", "  ", l)
    return "\n".join([cut(l) for l in rows[:n]] + ["...", *total[-1:]])


b_answer = text_b("SYSTEM_INSTRUCTIONS =").split("ANSWER:", 1)[1].strip()
b_before = test_lines("results_before = run_test(")
b_after_txt = text_b("results_after = run_test(")
b_after = test_lines("results_after = run_test(")
b_totals = "\n".join([l for l in b_after_txt.splitlines() if l.startswith(("WITHOUT", "WITH training:"))][-2:])
b_mine = re.sub(r"[ \t]{2,}", "  ", text_b("my_commands = [").strip())
b_mine = b_mine.replace("would you be so kind as to switch on the first and the third lamp, thank you very much",
                        "would you be so kind as to switch on the first and the third lamp, thank you ...")
b_chat = "\n".join(l for l in text_b("USE_TRAINED_MODEL = True").splitlines() if l.startswith(("You:", "     ")))
b_lora = text_b("TRAIN_NOW = False").strip()

doc = f"""<!doctype html><html><head><meta charset="utf-8"><title>DAU500 Lab 2</title><style>
@page {{ size: A4; margin: 11mm 13mm; }}
body {{ font-family: Arial, sans-serif; font-size: 9pt; margin: 0; line-height: 1.3; }}
h1 {{ font-size: 13pt; margin: 0 0 1mm; }} h2 {{ font-size: 10pt; margin: 2.4mm 0 0.8mm; }}
p {{ margin: 0.6mm 0; }}
pre {{ font-size: 6.8pt; background: #f3f3f3; padding: 1.5mm 2mm; margin: 0.8mm 0; white-space: pre-wrap; line-height: 1.2; }}
.cols {{ display: flex; gap: 3mm; }} .cols > div {{ flex: 1; min-width: 0; }}
.imgs {{ text-align: center; }}
</style></head><body>
<h1>DAU500 Lab 2 &ndash; Fine-tuning a language model with LoRA</h1>
<p>Filip Botlo &middot; SmolLM2-135M-Instruct, SST-2, PyTorch + PEFT, CPU</p>

<h2>1. Base model</h2>
{pre(step1)}
<p>134.5 M parameters. Simple facts are correct (Paris, Jupiter). For the football match it says it cannot know.
The Slovak question was not answered &ndash; the model only repeated it, so it hardly understands Slovak.</p>

<h2>2. Before fine-tuning</h2>
{pre(step3)}
<p>47.7 % is worse than always answering &ldquo;positive&rdquo; (52.3 %). The small model does not follow the instruction reliably.</p>

<h2>3. Fine-tuning with LoRA (r = 8, 1 epoch, 1000 reviews)</h2>
<div class="cols"><div>
{pre(step4 + chr(10) + train_log("lora_model, info = train_lora("))}
</div><div class="imgs">{img(images_of("lora_model, info = train_lora(")[0], "78%")}</div></div>
<p>Only 0.34 % of the weights are trained, the rest is frozen. The loss falls fastest in the first ~20 steps, later slowly.
The validation loss is still a little lower at the end and is not going up, so there is no overfitting.</p>

<h2>4. After fine-tuning + my own reviews</h2>
<div class="cols"><div>{pre(step5)}</div><div>{pre(step6)}
<p><b>Accuracy 47.7 % &rarr; 83.3 %.</b> The adapter is only 1.9 MB (the base model ~270 MB) and the reloaded
model gives the same accuracy. Clear reviews (also the two from Lab 1 and the Slovak one) are correct.
The ironic review (&ldquo;masterpiece &hellip; fell asleep twice&rdquo;) is correctly negative, probably thanks to &ldquo;fell asleep&rdquo;, but the negation &ldquo;not boring&rdquo; fools the model.
&ldquo;The bus leaves at eight.&rdquo; gets &ldquo;positive&rdquo; &ndash; it can only choose one of the two labels.
It still knows that Paris is the capital of France, so it has not forgotten this.</p></div></div>

<h2>5. Experiments: rank r (left) and number of training reviews (right)</h2>
<div class="cols"><div>{pre(t7a)}</div><div>{pre(t7b)}</div></div>
<div class="imgs">{"".join(img(b, "15.5%") for b in images_of("for r in [1, 8, 64]") + images_of("my_experiment ="))}</div>
<p><b>Rank (left, plots 1&ndash;3):</b> r = 1 &rarr; 8 gives +9 %, but r = 8 &rarr; 64 (8&times; more parameters) only +2.7 %.
The training time stays the same, because most of the work is in the frozen base model. r = 8 is a good compromise.
<b>Number of training reviews (right, plots 4&ndash;6):</b> 100 reviews (7 steps) are not enough &ndash; the model learns
nothing (48 %). 250 give 68 %, 1000 give 83 %. The amount of data matters more than the rank.</p>

<h2>6. Teaching the model new facts (invented dishwashing robot VASK-3, 22 pairs, 30 epochs)</h2>
<div class="cols"><div>{pre(short(before))}</div><div>{pre(short(after))}</div></div>
<div class="cols"><div class="imgs">{img(images_of("my_pairs = [")[0], "70%")}</div><div>
<p>Before training the model invents something different for every question (a viral vector, a vampire, a particle
accelerator). After training it answers the training questions word for word. Of the new questions, &ldquo;who takes care
of&rdquo; is answered correctly, the year is wrong (&ldquo;year 2&rdquo;) and the nickname is only half right &ndash; the model
mostly memorised the sentences, it did not really learn the facts. The price was never given, but the model still
makes one up (200 euros) &ndash; it hallucinates instead of saying &ldquo;I don't know&rdquo;. The unrelated question (Paris) is
still correct. The training loss goes almost to 0 (memorisation; the &ldquo;val loss&rdquo; here is the same training pairs).</p>
</div></div>

<h2 style="break-before: page">7. Lab 2b &ndash; the lamp assistant (LoRA r = 16 on q/k/v/o, 2,000 generated commands, 3 epochs)</h2>
<p>The same prompt as in <code>llm_main.py</code> (answer only with JSON: led1&ndash;led3 + message). 35 test commands that are not in the
training data; an answer is correct only if it is valid JSON <b>and</b> all three lamps are right. &#9679; = on, &#9675; = off.</p>
<div class="cols"><div>
<p><b>Base model, prompt &ldquo;turn on led 2&rdquo; with all lamps off:</b></p>{pre(b_answer)}
</div><div>
<p><b>Loaded adapter:</b></p>{pre(b_lora)}
<p>The adapter is 3.6 MB, the model ~270 MB. &ldquo;trainable params: 0&rdquo; because the adapter is loaded only for inference.</p>
</div></div>
<div class="cols"><div><p><b>Without training (first 9 of 35)</b></p>{pre(b_before)}</div>
<div><p><b>With LoRA training (first 9 of 35)</b></p>{pre(b_after)}</div></div>
{pre(b_totals)}
<p><b>Without training</b> the model copies the JSON template from the prompt: the message is literally &ldquo;short message to the user&rdquo;
or the command repeated, and it mostly turns everything on or leaves the lamps as they were. It does not use the current LED state
(toggle, &ldquo;only&rdquo;, &ldquo;the others&rdquo; all fail). The 8 correct answers are mostly luck (the lamps were already right, or &ldquo;all on&rdquo;).
<b>With training</b> all 35 are correct, also the hand-written ones with words that are not in the training lists (&ldquo;kill the second light&rdquo;,
&ldquo;shut everything down&rdquo;, &ldquo;swap the state of led1&rdquo;). The messages come exactly from <code>message_for()</code> in the training data.</p>

<div class="cols"><div><p><b>My own commands (lamps carried over from line to line)</b></p>{pre(b_mine)}</div>
<div><p><b>Chat with the lamp board (trained model)</b></p>{pre(b_chat)}
<p>The commands were typed automatically for the saved run; the lamp board window showed the same lamps.</p></div></div>
<p><b>What still goes wrong (trained model):</b> a typo (&ldquo;trun on teh secnd led&rdquo;) turns on LED3 instead of LED2;
&ldquo;all leds except led 2&rdquo; gives the opposite (only LED2), because &ldquo;except&rdquo; never appears in the training data;
&ldquo;led 4&rdquo; and the Slovak command leave the lamps unchanged (correct), but without the &ldquo;Sorry&rdquo; message;
&ldquo;it is too dark in here&rdquo; is treated as unclear. The model learned the patterns of the generator very well, but
outside them it guesses. <b>Fix:</b> add training examples with &ldquo;except / all but&rdquo;, typos, indirect wishes (&ldquo;too dark&rdquo;)
and more non-existing lamps. Compared with the prompt-only approach, a tiny 135M model + 3.6 MB of LoRA is now more reliable
for this narrow task than a prompt alone.</p>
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
