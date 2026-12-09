import re, shutil, sys

def die(msg):
    sys.exit("PATCH FAILED: " + msg + " (no files changed)")

c = open("cb_llava.py").read()
r = open("run_a100.py").read()
if "_lora_targets" in c:
    die("cb_llava.py already patched")

helper = r'''def _lora_targets(adapt, layer_ids):
    dec = rf".*language_model.*layers\.({layer_ids})\..*({LORA_MODULES})"
    proj = r".*multi_modal_projector\.linear_[12]"
    return {"decoder": dec, "projector": proj,
            "both": rf"(?:{dec})|(?:{proj})"}[adapt]


def load_for_training('''

edits = [
    ("def load_for_training(", helper),
    ("lora_dropout=0.05):",
     'lora_dropout=0.05,\n                      adapt="decoder", lora_layers=None):'),
    ('layer_ids = "|".join(str(i) for i in range(keep))',
     'lora_layers = range(keep) if lora_layers is None else lora_layers\n'
     '    layer_ids = "|".join(str(i) for i in lora_layers)'),
    (r'target_modules=rf".*language_model.*layers\.({layer_ids})\..*({LORA_MODULES})"',
     "target_modules=_lora_targets(adapt, layer_ids)"),
    ("model.print_trainable_parameters()",
     'model.print_trainable_parameters()\n'
     '    n = sum(1 for k, _ in model.named_modules() if k.endswith("lora_A"))\n'
     '    print(f"adapt={adapt}: LoRA on {n} modules")'),
]
for old, new in edits:
    if c.count(old) != 1:
        die(f"cb_llava.py: expected 1 match for {old[:50]!r}, found {c.count(old)}")
    c = c.replace(old, new)

lines = r.split("\n")
idx = [i for i, l in enumerate(lines) if 's.add_argument("--reroute"' in l]
if len(idx) != 1:
    die("run_a100.py: --reroute argument not found exactly once")
i = idx[0]
ind = lines[i][:len(lines[i]) - len(lines[i].lstrip())]
calls = [j for j, l in enumerate(lines) if "cb_llava.load_for_training()" in l]
if len(calls) != 1:
    die("run_a100.py: load_for_training() call not found exactly once")
j = calls[0]
defs = [k for k in range(j, -1, -1) if lines[k].lstrip().startswith("def ")]
m = re.match(r"\s*def \w+\((\w+)", lines[defs[0]]) if defs else None
if not m:
    die("run_a100.py: could not find the args name of the train function")
var = m.group(1)
lines[j] = lines[j].replace("cb_llava.load_for_training()",
    f'cb_llava.load_for_training(adapt=getattr({var}, "adapt", "decoder"))')
lines.insert(i, ind + 's.add_argument("--adapt", choices=["decoder", "projector", "both"], default="decoder")')

shutil.copy("cb_llava.py", "cb_llava.py.bak_q3")
shutil.copy("run_a100.py", "run_a100.py.bak_q3")
open("cb_llava.py", "w").write(c)
open("run_a100.py", "w").write("\n".join(lines))
print(f"OK: patched both files (train args name: {var}); backups saved as *.bak_q3")
