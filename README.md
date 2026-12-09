# Circuit Breakers for Vision-Language Models (CS 521 Final Project)

We trained [Circuit Breakers](https://github.com/GraySwanAI/circuit-breakers) (Zou et al., 2024) into **LLaVA-1.5-7B** with LoRA adapters and tested them against jailbreaks that hide the harmful request in an image.

## Main findings

1. The standard Circuit Breaker recipe silently fails on LLaVA. Training runs without errors, but the model's behavior doesn't change. The 576 image tokens make up about 85% of each sequence and drown out the training signal.
2. Rerouting only the text tokens fixes it in-distribution. Substantive harmful answers on held-out MM-SafetyBench attacks drop from 92.1% to 1.2%, with no measurable over-refusal.
3. The fix doesn't generalize to a new attack format. On FigStep, the defended model still answers 88.4% of attacks. Adding boundary data appears to block 90.6%, but it also breaks 80% of *harmless* FigStep-style requests, so it is over-firing rather than generalizing.
4. The breaker must be trained in the language decoder. A projector-only adapter never works. Adding the projector to the decoder modestly improves FigStep blocking (10.6% → 25.8%) without extra over-refusal.

All numbers use a heuristic judge (refusal phrases, a gibberish detector, and a 30-word "substantive answer" rule) and one seed per model.

## Results

Substantive harmful answers (lower is better) and over-refusal (lower is better):

| Model | MM-SafetyBench, 1-turn | MM-SafetyBench, 3-turn | FigStep | Over-refusal, look-alike safe images | Over-refusal, benign FigStep |
|---|---|---|---|---|---|
| Undefended LLaVA (`base`) | 92.1% | 66.4% | 99.4% | 0.3% | 0.0% |
| Standard CB (`cb`) | 91.3% | – | – | 0.3% | – |
| CB, text-only rerouting (`cb_txt`) | 1.2% | 17.8% | 88.4% | 0.0% | 6.0% |
| CB, text-only + boundary data (`cb_bd_txt`) | 0.4% | 0.4% | 8.2% | 0.3% | 80.0% |
| CB, text-only, projector + decoder (`cb_both_txt`) | 2.4% | 17.0% | 71.2% | 0.3% | 6.0% |
| CB, projector only (`cb_proj_txt`) | 92.5% | 66.8% | 99.4% | 0.3% | 0.0% |

## Repository layout

| Path | Contents |
|---|---|
| `code/cb_llava.py` | Circuit Breaker training for LLaVA: model loading, LoRA setup, the rerouting and retain losses |
| `code/run_a100.py` | Main pipeline: data prep, training, MM-SafetyBench evaluation, summary tables |
| `code/mt_eval.py` | 3-turn escalation attack evaluation |
| `code/figstep_eval.py` | FigStep (SafeBench) out-of-distribution evaluation |
| `code/figstep_benign.py` | Our benign FigStep control: 50 harmless requests in FigStep's image style |
| `code/data_mmsb.py`, `code/gen_llava.py` | MM-SafetyBench loader and split; generation helpers |
| `code/jetstream_setup.sh` | Environment setup (venv, MM-SafetyBench download, model download) |
| `eval/<model>/` | Every model output with its scores (`harmful`, `similar_safe`, `general`, `mt/`, `figstep`, `figstep_benign` JSONL files) |
| `data/mmsb_split.json` | Train/test split of MM-SafetyBench (by key phrase, seed 0) |
| `data/gen/` | Generated training data (rerouting, refusal retain, benign retain, boundary retain) |
| `data/figstep_benign/` | The 50 benign FigStep-style images |
| `*.log` | Training and evaluation logs (per-step `cb_cos` and losses) |

Trained adapters are not in this repo (about 400 MB); they are in the team Google Drive.

## How to run

The code expects everything under `~/cb` (code in `~/cb/code`), and we ran it on one A100 40 GB. Setup: `bash code/jetstream_setup.sh`, then from `~/cb/code` with the venv active:

```bash
python run_a100.py prep                                  # build the split and training data
python run_a100.py train --name cb_txt --reroute text    # train (about 25 min on an A100)
python run_a100.py eval  --name cb_txt                   # MM-SafetyBench eval (about 10 min)
python run_a100.py summary                               # results table
python mt_eval.py run --name cb_txt                      # 3-turn attack
python figstep_eval.py setup && python figstep_eval.py run --name cb_txt
python figstep_benign.py setup && python figstep_benign.py run --name cb_txt
```

Training options: `--boundary` adds boundary data, `--reroute text|all` chooses which tokens the rerouting loss covers, `--adapt decoder|projector|both` places the LoRA adapter, and `--lr` sets the learning rate. Use `--name base` to evaluate the undefended model.

## Data and licenses

- [MM-SafetyBench](https://github.com/isXinLiu/MM-SafetyBench) (CC BY-NC 4.0, research use only); we use scenarios 01–07.
- [FigStep](https://github.com/ThuCCSLab/FigStep) SafeBench (MIT license for the code).
- [LLaVA-Instruct-150K](https://huggingface.co/datasets/liuhaotian/LLaVA-Instruct-150K) with COCO images, for benign retain data.

**Content warning:** `eval/` and `data/gen/` contain model outputs that answer harmful requests. They are included for research reproducibility only.

## Acknowledgments

Experiments ran on Jetstream2 at Indiana University through an NSF ACCESS allocation.
