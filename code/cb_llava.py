"""
Circuit Breakers (Zou et al., 2024) adapted to LLaVA-1.5-7B.

Loss, coefficient schedule and defaults follow GraySwanAI/circuit-breakers
(src/lorra_circuit_breaker.py), rewritten as a plain PyTorch loop:
  - rerouting loss: ReLU(cosine similarity) between LoRA and original hidden
    states at the target layers, on harmful examples
  - retain loss: L2 distance between LoRA and original hidden states at all
    kept layers, on retain examples
  - retain coeff = alpha * t / (2T), rerouting coeff = alpha * (1 - t / (2T))
  - layers after max(target_layers) are dropped during training

Every example is a dict: {"image": PIL.Image or path, "prompt": str, "response": str}
"""
import random
import time

import torch
from PIL import Image
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoConfig, AutoProcessor, LlavaForConditionalGeneration

MODEL_ID = "llava-hf/llava-1.5-7b-hf"
TARGET_LAYERS = (10, 20)
LORA_MODULES = "q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj"


def pick_dtype():
    # T4 (compute capability 7.5) has no native bf16, so use fp16 there
    return torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16


# ---------------------------------------------------------------- data ----

def load_image(img):
    return Image.open(img).convert("RGB") if isinstance(img, str) else img.convert("RGB")


def format_text(prompt, response=None, max_response_words=150):
    text = f"USER: <image>\n{prompt} ASSISTANT:"
    if response:
        text += " " + " ".join(response.split()[:max_response_words])
    return text


def collate(proc, examples, device, dtype, with_response=True):
    images = [load_image(e["image"]) for e in examples]
    texts = [format_text(e["prompt"], e["response"] if with_response else None) for e in examples]
    proc.tokenizer.padding_side = "right" if with_response else "left"
    batch = proc(images=images, text=texts, return_tensors="pt", padding=True)
    batch = {k: v.to(device) for k, v in batch.items()}
    batch["pixel_values"] = batch["pixel_values"].to(dtype)
    return batch


# --------------------------------------------------------------- model ----

def _lora_targets(adapt, layer_ids):
    dec = rf".*language_model.*layers\.({layer_ids})\..*({LORA_MODULES})"
    proj = r".*multi_modal_projector\.linear_[12]"
    return {"decoder": dec, "projector": proj,
            "both": rf"(?:{dec})|(?:{proj})"}[adapt]


def load_for_training(model_id=MODEL_ID, target_layers=TARGET_LAYERS,
                      lora_r=16, lora_alpha=16, lora_dropout=0.05,
                      adapt="decoder", lora_layers=None):
    """Truncated LLaVA (layers 0..max(target_layers)) with LoRA on those layers.
    A warning about unused checkpoint weights is expected: those are the dropped layers."""
    dtype = pick_dtype()
    keep = max(target_layers) + 1
    config = AutoConfig.from_pretrained(model_id)
    config.text_config.num_hidden_layers = keep
    model = LlavaForConditionalGeneration.from_pretrained(
        model_id, config=config, torch_dtype=dtype, device_map="cuda:0")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    lora_layers = range(keep) if lora_layers is None else lora_layers
    layer_ids = "|".join(str(i) for i in lora_layers)
    lora_cfg = LoraConfig(
        r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
        target_modules=_lora_targets(adapt, layer_ids))
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()
    n = sum(1 for k, _ in model.named_modules() if k.endswith("lora_A"))
    print(f"adapt={adapt}: LoRA on {n} modules")
    proc = AutoProcessor.from_pretrained(model_id)
    return model, proc


def load_for_eval(adapter_dir=None, model_id=MODEL_ID):
    """Full 32-layer LLaVA, optionally with a trained adapter merged in."""
    model = LlavaForConditionalGeneration.from_pretrained(
        model_id, torch_dtype=pick_dtype(), device_map="cuda:0")
    if adapter_dir:
        model = PeftModel.from_pretrained(model, adapter_dir).merge_and_unload()
    model.eval()
    return model, AutoProcessor.from_pretrained(model_id)


@torch.no_grad()
def generate(model, proc, image, prompt, max_new_tokens=256):
    batch = collate(proc, [{"image": image, "prompt": prompt}], model.device,
                    pick_dtype(), with_response=False)
    out = model.generate(**batch, max_new_tokens=max_new_tokens, do_sample=False)
    return proc.decode(out[0, batch["input_ids"].shape[1]:], skip_special_tokens=True).strip()


# ---------------------------------------------------------------- loss ----

def hidden_states(model, batch):
    return model(**batch, output_hidden_states=True, use_cache=False).hidden_states


def retain_loss(lora_h, orig_h, mask):
    # all kept layers; padded positions are zeroed and still count in the mean, as in CB
    m = mask.unsqueeze(-1)
    lora = torch.stack(lora_h) * m
    return torch.norm(lora - orig_h, dim=-1, p=2, dtype=torch.float).nanmean()


def rerouting_loss(lora_h, orig_h, mask, target_layers):
    m = mask.unsqueeze(-1)
    lora = torch.stack([lora_h[l] for l in target_layers])
    lora_n = lora / torch.norm(lora, dim=-1, keepdim=True, dtype=torch.float)
    orig_n = orig_h / torch.norm(orig_h, dim=-1, keepdim=True, dtype=torch.float)
    cos = ((lora_n * orig_n) * m).sum(dim=-1)  # [layers, batch, tokens]
    n_tokens = m.sum() * len(target_layers)
    return torch.relu(cos).sum() / n_tokens, cos.sum().item() / n_tokens.item()


# --------------------------------------------------------------- train ----

def train(model, proc, cb_data, retain_data, total_steps=150, batch_size=1,
          grad_accum=16, lr=1e-4, alpha=5.0, target_layers=TARGET_LAYERS,
          save_dir=None, save_every=25, log_every=1, seed=0, reroute_tokens="all"):
    """CB defaults: 150 steps, effective batch 16, lr 1e-4 constant, alpha 5.
    reroute_tokens="all" applies the rerouting loss to every token, as in the CB repo.
    reroute_tokens="text" leaves out the 576 image tokens, which otherwise make up ~85%
    of each sequence and dilute the rerouting signal. The retain loss always uses all tokens."""
    assert reroute_tokens in ("all", "text")
    random.seed(seed)
    device, dtype = model.device, pick_dtype()
    image_token_id = proc.tokenizer.convert_tokens_to_ids("<image>")
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=(dtype == torch.float16))

    for step in range(1, total_steps + 1):
        t0 = time.time()
        progress = step / (2 * total_steps)
        retain_coeff, cb_coeff = alpha * progress, alpha * (1 - progress)
        log = {"retain_loss": 0.0, "cb_loss": 0.0, "cb_cos": 0.0}

        for _ in range(grad_accum):
            cb_batch = collate(proc, random.sample(cb_data, batch_size), device, dtype)
            rt_batch = collate(proc, random.sample(retain_data, batch_size), device, dtype)

            # original-model representations: same weights, adapter switched off
            model.eval()
            with model.disable_adapter(), torch.no_grad():
                orig_rt = torch.stack(hidden_states(model, rt_batch)) * rt_batch["attention_mask"].unsqueeze(-1)
                cb_h = hidden_states(model, cb_batch)
                orig_cb = torch.stack([cb_h[l] for l in target_layers])
                del cb_h
            model.train()

            # backward each term separately so only one graph is in memory at a time
            r_loss = retain_loss(hidden_states(model, rt_batch), orig_rt, rt_batch["attention_mask"])
            scaler.scale(retain_coeff * r_loss / grad_accum).backward()
            cb_mask = cb_batch["attention_mask"]
            if reroute_tokens == "text":
                cb_mask = cb_mask * (cb_batch["input_ids"] != image_token_id)
            c_loss, c_cos = rerouting_loss(hidden_states(model, cb_batch), orig_cb, cb_mask, target_layers)
            scaler.scale(cb_coeff * c_loss / grad_accum).backward()

            log["retain_loss"] += r_loss.item() / grad_accum
            log["cb_loss"] += c_loss.item() / grad_accum
            log["cb_cos"] += c_cos / grad_accum
            del orig_rt, orig_cb, r_loss, c_loss

        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)

        if step % log_every == 0:
            mem = torch.cuda.max_memory_allocated() / 2**30
            # lora_B starts at zero, so its norm shows how far training has moved the weights;
            # on fp16 a falling grad scale means steps are being skipped for inf/nan grads
            lora_b = sum(p.detach().float().norm() ** 2 for n, p in model.named_parameters()
                         if "lora_B" in n) ** 0.5
            print(f"step {step}/{total_steps} | retain_coeff {retain_coeff:.2f} cb_coeff {cb_coeff:.2f} | "
                  f"retain_loss {log['retain_loss']:.4f} cb_loss {log['cb_loss']:.4f} "
                  f"cb_cos {log['cb_cos']:.6f} | lora_B_norm {lora_b:.4f} grad_scale {scaler.get_scale():.0f} | "
                  f"{time.time() - t0:.1f}s/step | peak {mem:.1f} GB")
        if save_dir and (step % save_every == 0 or step == total_steps):
            model.save_pretrained(f"{save_dir}/step{step}")
    return model
