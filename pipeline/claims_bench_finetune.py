# -*- coding: utf-8 -*-
"""WP3: дообучение (чистый PyTorch LoRA) и оценка малых парсеров (<= 4B) для S3.

Самодостаточная реализация LoRA поверх nn.Linear (без зависимости от peft),
обучение в bfloat16 с gradient checkpointing, строгим маскированием лосса
(labels = -100 на промпте), оценкой на DEV/TEST через s3_claim + verify_claim
и расчётом сводных метрик (парсер + конечный бенчмарк с кластерным CI и McNemar).

Подкоманды:
    python _build/claims_bench_finetune.py --self-test
    python _build/claims_bench_finetune.py train --model-dir ... --train-file ... --val-file ... --out-dir ...
    python _build/claims_bench_finetune.py eval --model-dir ... [--adapter-dir ...] --split dev|test --run-name ...
    python _build/claims_bench_finetune.py summarize
"""
import argparse
import collections
import csv
import hashlib
import itertools
import json
import math
import os
import random
import re
import shutil
import sys
import tempfile
import time
import unicodedata

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
VENV_SP = os.path.join(ROOT, ".venv-docling", "Lib", "site-packages")
if os.path.isdir(VENV_SP) and VENV_SP not in sys.path:
    sys.path.insert(0, VENV_SP)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

# Кэши HF/Torch/TMP внутри workspace (правило песочницы AGENTS.md)
_CACHE_DIR = os.path.join(ROOT, "_deps", "hf_cache")
os.environ.setdefault("HF_HOME", _CACHE_DIR)
os.environ.setdefault("TORCH_HOME", os.path.join(ROOT, "_deps", "torch_cache"))
os.environ.setdefault("TMP", os.path.join(ROOT, "_deps", "tmp"))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from safetensors.torch import load_file as safetensors_load  # noqa: E402
from safetensors.torch import save_file as safetensors_save  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

BENCH = os.path.join(ROOT, "experiment", "claims_bench")
FT_DIR = os.path.join(BENCH, "finetune")
RUNS_DIR = os.path.join(FT_DIR, "runs")
PREDS_DIR = os.path.join(FT_DIR, "preds")
ADAPTERS_ROOT = os.path.join(ROOT, "_deps", "lora_adapters")
PROMPTS_DIR = os.path.join(BENCH, "prompts")

LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
MAX_SEQ_LEN = 1024
GEN_MAX_TOKENS = 256
REQ_KEYS = (
    "analyte", "values", "unit", "kind", "water_body", "site",
    "years", "is_norm", "is_citation", "is_comparison_other_object",
)


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


# ------------------------------------------------------------------ чистый PyTorch LoRA
class LoRALinear(nn.Module):
    """Адаптер LoRA поверх замороженного nn.Linear."""

    def __init__(self, base_layer, r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT):
        super().__init__()
        self.base_layer = base_layer
        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        self.r = int(r)
        self.lora_alpha = float(lora_alpha)
        self.scaling = self.lora_alpha / self.r
        self.dropout = nn.Dropout(p=lora_dropout) if lora_dropout > 0 else nn.Identity()

        w_dtype = base_layer.weight.dtype
        w_dev = base_layer.weight.device
        self.lora_A = nn.Parameter(torch.empty(self.r, self.in_features, dtype=w_dtype, device=w_dev))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, self.r, dtype=w_dtype, device=w_dev))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        base_out = self.base_layer(x)
        x_in = self.dropout(x).to(self.lora_A.dtype)
        lora_out = F.linear(F.linear(x_in, self.lora_A), self.lora_B) * self.scaling
        return base_out + lora_out.to(base_out.dtype)


def _set_submodule(root_mod, qual_name, new_mod):
    parts = qual_name.split(".")
    parent = root_mod
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_mod)


def inject_lora(model, target_modules=LORA_TARGETS, r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT):
    """Замораживает базовую модель и оборачивает целевые nn.Linear в LoRALinear."""
    for p in model.parameters():
        p.requires_grad = False

    targets = set(target_modules)
    to_replace = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and name.split(".")[-1] in targets:
            to_replace.append((name, mod))

    replaced = []
    for name, mod in to_replace:
        wrapped = LoRALinear(mod, r=r, lora_alpha=lora_alpha, lora_dropout=lora_dropout)
        _set_submodule(model, name, wrapped)
        replaced.append(name)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return model, replaced, trainable, total


def collect_lora_state(model):
    state = {}
    for name, mod in model.named_modules():
        if isinstance(mod, LoRALinear):
            state[f"{name}.lora_A"] = mod.lora_A.detach().cpu().contiguous()
            state[f"{name}.lora_B"] = mod.lora_B.detach().cpu().contiguous()
    return state


def save_lora(model, out_dir, meta_cfg=None):
    os.makedirs(out_dir, exist_ok=True)
    state = collect_lora_state(model)
    weights_path = os.path.join(out_dir, "adapter.safetensors")
    safetensors_save(state, weights_path)
    sha = sha256_file(weights_path)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    cfg = {
        "r": LORA_R,
        "lora_alpha": LORA_ALPHA,
        "lora_dropout": LORA_DROPOUT,
        "target_modules": list(LORA_TARGETS),
        "trainable_params": trainable,
        "total_params": total,
        "adapter_sha256": sha,
        "meta": meta_cfg or {},
    }
    if meta_cfg:
        for k in ("r", "lora_alpha", "lora_dropout", "target_modules"):
            if k in meta_cfg:
                cfg[k] = meta_cfg[k]
    with open(os.path.join(out_dir, "adapter_config.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(cfg, fh, ensure_ascii=False, indent=2)
    return weights_path, sha, cfg


def load_lora(model, adapter_dir):
    cfg_path = os.path.join(adapter_dir, "adapter_config.json")
    weights_path = os.path.join(adapter_dir, "adapter.safetensors")
    cfg = json.load(open(cfg_path, encoding="utf-8"))
    has_lora = any(isinstance(m, LoRALinear) for m in model.modules())
    if not has_lora:
        inject_lora(
            model,
            target_modules=tuple(cfg.get("target_modules", LORA_TARGETS)),
            r=int(cfg.get("r", LORA_R)),
            lora_alpha=float(cfg.get("lora_alpha", LORA_ALPHA)),
            lora_dropout=float(cfg.get("lora_dropout", LORA_DROPOUT)),
        )
    state = safetensors_load(weights_path)
    loaded = 0
    for name, mod in model.named_modules():
        if isinstance(mod, LoRALinear):
            ka = f"{name}.lora_A"
            kb = f"{name}.lora_B"
            if ka not in state or kb not in state:
                raise KeyError(f"Missing LoRA weights for {name}")
            with torch.no_grad():
                mod.lora_A.copy_(state[ka].to(device=mod.lora_A.device, dtype=mod.lora_A.dtype))
                mod.lora_B.copy_(state[kb].to(device=mod.lora_B.device, dtype=mod.lora_B.dtype))
            loaded += 2
    if loaded != len(state):
        raise ValueError(f"Adapter tensor count mismatch: loaded {loaded} vs file {len(state)}")
    return model, cfg


def merge_lora_for_inference(model):
    """Fuse LoRA deltas into base linear weights in-place for zero-overhead inference."""
    pairs = [(name, mod) for name, mod in model.named_modules() if isinstance(mod, LoRALinear)]
    for name, mod in pairs:
        delta = (mod.lora_B.float() @ mod.lora_A.float()) * mod.scaling
        with torch.no_grad():
            mod.base_layer.weight.data.add_(delta.to(device=mod.base_layer.weight.device, dtype=mod.base_layer.weight.dtype))
        _set_submodule(model, name, mod.base_layer)
    return model


# ------------------------------------------------------------------ токенизация и чат-шаблон
def render_chat(tokenizer, messages, add_generation_prompt=False):
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )


def encode_sft_example(tokenizer, messages, max_len=MAX_SEQ_LEN):
    """Возвращает (input_ids, labels) со строгим маскированием промпта (-100)."""
    prompt_str = render_chat(tokenizer, messages[:2], add_generation_prompt=True)
    full_str = render_chat(tokenizer, messages[:3], add_generation_prompt=False)
    prompt_ids = tokenizer(prompt_str, add_special_tokens=False)["input_ids"]

    if full_str.startswith(prompt_str):
        ans_str = full_str[len(prompt_str):]
    else:
        eos_txt = tokenizer.eos_token or ""
        ans_str = messages[2]["content"] + eos_txt
    ans_ids = tokenizer(ans_str, add_special_tokens=False)["input_ids"]
    if tokenizer.eos_token_id is not None and (not ans_ids or ans_ids[-1] != tokenizer.eos_token_id):
        ans_ids = ans_ids + [tokenizer.eos_token_id]

    input_ids = (prompt_ids + ans_ids)[:max_len]
    labels = ([-100] * len(prompt_ids) + ans_ids)[:max_len]
    return input_ids, labels


def collate_sft_batch(items, pad_id):
    max_len = max(len(x[0]) for x in items)
    b_ids, b_mask, b_lbls = [], [], []
    for inp, lbl in items:
        pad_n = max_len - len(inp)
        b_ids.append(inp + [pad_id] * pad_n)
        b_mask.append([1] * len(inp) + [0] * pad_n)
        b_lbls.append(lbl + [-100] * pad_n)
    return (
        torch.tensor(b_ids, dtype=torch.long),
        torch.tensor(b_mask, dtype=torch.long),
        torch.tensor(b_lbls, dtype=torch.long),
    )


def strip_thinking(text):
    t = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    t = re.sub(r"<think>.*$", "", t, flags=re.S)
    return t.strip()


def parse_json_clean(text):
    cleaned = strip_thinking(text)
    m = re.search(r"\{.*\}", cleaned, re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


# ------------------------------------------------------------------ скоринг JSON-полей парсера
_KB_CACHE = {}


def _get_kb():
    if not _KB_CACHE:
        import claims as cl_mod
        _KB_CACHE["forms"] = cl_mod.load_analytes()
        _KB_CACHE["bodies"] = cl_mod.load_bodies()
        _KB_CACHE["gold"] = cl_mod.load_gold()
    return _KB_CACHE


def _to_num(x):
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        return float(x)
    if isinstance(x, str):
        m = re.search(r"-?\d+(?:[.,]\d+)?", x.replace(" ", ""))
        if m:
            return float(m.group(0).replace(",", "."))
    return None


def _norm_years(yrs):
    out = set()
    for y in (yrs or []):
        v = _to_num(y)
        if v is not None:
            out.add(int(round(v)))
    return sorted(out)


def _years_from_sentence(sentence):
    cleaned = re.sub(r"\[[^\]]*\]", " ", sentence or "")
    cleaned = re.sub(r"\([^()]*[A-Za-zА-Яа-яЁё][^()]*\b(?:19|20)\d{2}[a-zа-я]?\s*\)", " ", cleaned)
    yrs = set()
    for m in re.finditer(r"\b((?:19|20)\d{2})\s*[–—\-]\s*((?:19|20)\d{2})\s*гг?\b", cleaned):
        y0, y1 = int(m.group(1)), int(m.group(2))
        if 1950 <= y0 <= y1 <= 2030 and (y1 - y0) <= 15:
            for yr in range(y0, y1 + 1):
                yrs.add(yr)
    for m in re.finditer(r"\b((?:19|20)\d{2})\b", cleaned):
        yr = int(m.group(1))
        if 1950 <= yr <= 2030:
            yrs.add(yr)
    return sorted(yrs)


def score_parser_predictions(pred_records, ref_items):
    """Оценивает точность JSON-полей парсера относительно эталонных слотов.

    pred_records: dict[item_id -> parsed_dict_or_None]
    ref_items: list[dict] с ключами:
      item_id, analyte_id, values, unit, kind, water_body_ids, years,
      is_norm, is_citation, is_comparison_other_object
    """
    import claims as cl_mod
    import claims_bench_systems as cbs_mod

    kb = _get_kb()
    n = len(ref_items)
    if n == 0:
        return {"n": 0}

    cnt = collections.Counter()
    for ref in ref_items:
        iid = ref["item_id"]
        p = pred_records.get(iid)
        if not isinstance(p, dict):
            continue
        cnt["parsed"] += 1

        # analyte_id через стандартный маппер S3
        atext = unicodedata.normalize("NFKC", str(p.get("analyte") or ""))
        pred_aid = cl_mod.find_analyte(atext, kb["forms"]) if atext else None
        ok_aid = pred_aid == ref["analyte_id"]
        if ok_aid:
            cnt["analyte_id_acc"] += 1

        # values
        pvals = [_to_num(v) for v in (p.get("values") or [])]
        pvals = [v for v in pvals if v is not None]
        rvals = [float(v) for v in ref["values"]]
        ok_vals = (
            len(pvals) == len(rvals)
            and all(abs(a - b) <= 1e-6 * max(1.0, abs(b)) for a, b in zip(pvals, rvals))
        )
        if ok_vals:
            cnt["values_acc"] += 1

        # unit
        pu = cbs_mod.norm_unit(p.get("unit"))
        ru = cbs_mod.norm_unit(ref["unit"])
        ok_unit = (pu == ru)
        if ok_unit:
            cnt["unit_acc"] += 1

        # kind
        pk = str(p.get("kind") or "").strip().lower()
        ok_kind = (pk == ref["kind"])
        if ok_kind:
            cnt["kind_acc"] += 1

        # water_body
        pwb = cl_mod.find_bodies(str(p.get("water_body") or ""), kb["bodies"]) if p.get("water_body") else []
        rwb = list(ref["water_body_ids"])
        ok_wb = (pwb == rwb) if rwb else (not p.get("water_body"))
        if ok_wb:
            cnt["water_body_acc"] += 1

        # years
        ok_yrs = (_norm_years(p.get("years")) == sorted(ref["years"]))
        if ok_yrs:
            cnt["years_acc"] += 1

        # flags
        ok_flags = (
            bool(p.get("is_norm")) == bool(ref["is_norm"])
            and bool(p.get("is_citation")) == bool(ref["is_citation"])
            and bool(p.get("is_comparison_other_object")) == bool(ref["is_comparison_other_object"])
        )
        if ok_flags:
            cnt["flags_acc"] += 1

        if ok_aid and ok_vals and ok_unit and ok_kind and ok_wb and ok_yrs and ok_flags:
            cnt["all_core_fields_acc"] += 1

    metrics = {"n": n, "parse_rate": round(cnt["parsed"] / n, 4)}
    for k in (
        "analyte_id_acc", "values_acc", "unit_acc", "kind_acc",
        "water_body_acc", "years_acc", "flags_acc", "all_core_fields_acc",
    ):
        metrics[k] = round(cnt[k] / n, 4)
        metrics[k + "_count"] = cnt[k]
    return metrics


def load_val_ref_items(val_file):
    import claims as cl_mod
    kb = _get_kb()
    refs = []
    for rec in read_jsonl(val_file):
        m = rec.get("meta") or {}
        tgt = m.get("target") or json.loads(rec["messages"][2]["content"])
        aid = m.get("analyte_id")
        if not aid and tgt.get("analyte"):
            aid = cl_mod.find_analyte(unicodedata.normalize("NFKC", tgt["analyte"]), kb["forms"])
        wb_ids = cl_mod.find_bodies(tgt["water_body"], kb["bodies"]) if tgt.get("water_body") else []
        refs.append({
            "item_id": m.get("item_id", f"row_{len(refs)}"),
            "sentence": m.get("sentence") or rec["messages"][1]["content"],
            "analyte_id": aid,
            "values": tgt["values"],
            "unit": tgt["unit"],
            "kind": tgt["kind"],
            "water_body_ids": wb_ids,
            "years": tgt["years"],
            "is_norm": tgt["is_norm"],
            "is_citation": tgt["is_citation"],
            "is_comparison_other_object": tgt["is_comparison_other_object"],
        })
    return refs


def load_bench_ref_items(split):
    """Объективные слоты из slots.csv + sentences.csv для оценки точности парсера."""
    import claims as cl_mod
    import claims_bench_systems as cbs_mod

    kb = _get_kb()
    slots = {
        r["item_id"]: r
        for r in cbs_mod.read_csv(os.path.join(BENCH, "slots.csv"))
        if r["split"] == split
    }
    sents = {
        r["item_id"]: r["sentence"]
        for r in cbs_mod.read_csv(os.path.join(BENCH, "sentences.csv"))
        if r["item_id"].startswith(split + "_")
    }
    refs = []
    for iid in sorted(slots):
        sl = slots[iid]
        sk = sl["slot_kind"]
        sent = sents[iid]
        val = float(sl["value_to_express"])
        wb_ids = cl_mod.find_bodies(sl["water_body_name"], kb["bodies"]) if sl["water_body_name"].strip() else []
        yrs = [] if sk == "norm" else _years_from_sentence(sent)
        refs.append({
            "item_id": iid,
            "sentence": sent,
            "analyte_id": sl["analyte_id"],
            "values": [val],
            "unit": sl["unit_to_express"],
            "kind": "max" if sk == "own_max" else "value",
            "water_body_ids": wb_ids,
            "years": yrs,
            "is_norm": sk == "norm",
            "is_citation": sk == "citation",
            "is_comparison_other_object": sk == "other_waterbody",
        })
    return refs


# ------------------------------------------------------------------ загрузка HF модели
def load_hf_model_and_tokenizer(model_dir, device):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"

    load_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    try:
        model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=load_dtype, trust_remote_code=False)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=load_dtype, trust_remote_code=False)
    model.to(device)
    return model, tok


def _resolve_eos_token_ids(tokenizer):
    ids = []
    if tokenizer.eos_token_id is not None:
        ids.append(int(tokenizer.eos_token_id))
    for tok_str in ("<|im_end|>", "<|endoftext|>"):
        try:
            tid = tokenizer.convert_tokens_to_ids(tok_str)
            if isinstance(tid, int) and tid >= 0 and tid not in ids:
                ids.append(tid)
        except Exception:
            pass
    return ids


@torch.no_grad()
def generate_batch(model, tokenizer, messages_list, device, batch_size=8, max_new_tokens=GEN_MAX_TOKENS, on_batch=None):
    model.eval()
    prev_cache = getattr(model.config, "use_cache", True)
    model.config.use_cache = True
    old_pad_side = tokenizer.padding_side
    tokenizer.padding_side = "left"

    eos_ids = _resolve_eos_token_ids(tokenizer)
    outputs = []
    for start in range(0, len(messages_list), batch_size):
        chunk = messages_list[start:start + batch_size]
        prompts = [render_chat(tokenizer, m[:2], add_generation_prompt=True) for m in chunk]
        enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
        enc = {k: v.to(device) for k, v in enc.items()}
        in_len = enc["input_ids"].shape[1]

        t0 = time.time()
        gen_kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
            "pad_token_id": tokenizer.pad_token_id,
        }
        if eos_ids:
            gen_kwargs["eos_token_id"] = eos_ids if len(eos_ids) > 1 else eos_ids[0]
        # Снимаем temperature/top_p для чистого greedy decoding
        if hasattr(model, "generation_config") and model.generation_config is not None:
            model.generation_config.temperature = None
            model.generation_config.top_p = None
            model.generation_config.top_k = None

        out_ids = model.generate(**enc, **gen_kwargs)
        lat = (time.time() - t0) / max(1, len(chunk))
        batch_out = []
        for row_idx in range(out_ids.shape[0]):
            gen_tokens = out_ids[row_idx, in_len:]
            txt = tokenizer.decode(gen_tokens, skip_special_tokens=True)
            pair = (txt, lat)
            batch_out.append(pair)
            outputs.append(pair)
        if on_batch is not None:
            on_batch(start, batch_out)

    tokenizer.padding_side = old_pad_side
    model.config.use_cache = prev_cache
    return outputs


def forward_sft_loss(model, b_ids, b_mask, b_lbls):
    """Вычисляет кросс-энтропию только по незамаскированным токенам ответа (labels != -100),
    не материализуя логиты полного словаря на токенах промпта."""
    if hasattr(model, "model") and hasattr(model, "lm_head"):
        base_out = model.model(input_ids=b_ids, attention_mask=b_mask, use_cache=False)
        hidden = base_out[0] if isinstance(base_out, tuple) else base_out.last_hidden_state
        shift_hidden = hidden[:, :-1, :].contiguous()
        shift_labels = b_lbls[:, 1:].contiguous()
        flat_labels = shift_labels.view(-1)
        active = flat_labels != -100
        n_active = int(active.sum().item())
        if n_active == 0:
            return hidden.sum() * 0.0, 0
        active_hidden = shift_hidden.view(-1, shift_hidden.size(-1))[active]
        active_labels = flat_labels[active]
        active_logits = model.lm_head(active_hidden).float()
        loss = F.cross_entropy(active_logits, active_labels, reduction="mean")
        return loss, n_active
    out = model(input_ids=b_ids, attention_mask=b_mask, labels=b_lbls)
    loss = out[1] if isinstance(out, tuple) else out.loss
    n_active = int((b_lbls[:, 1:] != -100).sum().item())
    return loss, n_active


@torch.no_grad()
def compute_val_loss(model, val_encoded, pad_id, device, batch_size=8):
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for start in range(0, len(val_encoded), batch_size):
        batch = val_encoded[start:start + batch_size]
        b_ids, b_mask, b_lbls = collate_sft_batch(batch, pad_id)
        b_ids, b_mask, b_lbls = b_ids.to(device), b_mask.to(device), b_lbls.to(device)
        loss, n_active = forward_sft_loss(model, b_ids, b_mask, b_lbls)
        total_loss += float(loss.item()) * max(1, n_active)
        total_tokens += max(1, n_active)
        del loss, b_ids, b_mask, b_lbls
    return total_loss / max(1, total_tokens)


# ------------------------------------------------------------------ подкоманда train
def cmd_train(args):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_name = args.run_name or os.path.basename(os.path.normpath(args.out_dir))
    run_log_dir = os.path.join(RUNS_DIR, run_name)
    os.makedirs(run_log_dir, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)

    train_rows = read_jsonl(args.train_file)
    val_rows = read_jsonl(args.val_file)
    val_refs = load_val_ref_items(args.val_file)

    model, tok = load_hf_model_and_tokenizer(args.model_dir, device)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model, replaced, trainable, total = inject_lora(model)

    train_enc = [encode_sft_example(tok, r["messages"], MAX_SEQ_LEN) for r in train_rows]
    val_enc = [encode_sft_example(tok, r["messages"], MAX_SEQ_LEN) for r in val_rows]

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    steps_per_epoch = max(1, math.ceil(len(train_enc) / (args.batch_size * args.grad_accum)))
    total_steps = max(1, steps_per_epoch * args.epochs)
    warmup_steps = max(1, int(0.05 * total_steps))

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    rng = random.Random(args.seed)
    best_score = (-1.0, -1e9)
    best_epoch = 0
    best_sha = ""
    epoch_logs = []
    t_start = time.time()

    for ep in range(1, args.epochs + 1):
        model.train()
        model.config.use_cache = False
        idxs = list(range(len(train_enc)))
        rng.shuffle(idxs)
        opt.zero_grad(set_to_none=True)
        ep_loss = 0.0
        n_batches = 0

        for step_idx in range(0, len(idxs), args.batch_size):
            batch_items = [train_enc[k] for k in idxs[step_idx:step_idx + args.batch_size]]
            b_ids, b_mask, b_lbls = collate_sft_batch(batch_items, tok.pad_token_id)
            b_ids, b_mask, b_lbls = b_ids.to(device), b_mask.to(device), b_lbls.to(device)
            raw_loss, _ = forward_sft_loss(model, b_ids, b_mask, b_lbls)
            loss = raw_loss / args.grad_accum
            loss.backward()
            ep_loss += float(raw_loss.item())
            n_batches += 1
            del raw_loss, loss, b_ids, b_mask, b_lbls

            is_accum_boundary = (n_batches % args.grad_accum == 0) or (step_idx + args.batch_size >= len(idxs))
            if is_accum_boundary:
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)

        train_loss = ep_loss / max(1, n_batches)
        if device.type == "cuda":
            torch.cuda.empty_cache()
        val_loss = compute_val_loss(model, val_enc, tok.pad_token_id, device, batch_size=max(4, args.batch_size))
        gen_msgs = [r["messages"] for r in val_rows]
        raw_preds = generate_batch(model, tok, gen_msgs, device, batch_size=max(4, args.batch_size))
        pred_map = {
            ref["item_id"]: parse_json_clean(txt)
            for ref, (txt, _) in zip(val_refs, raw_preds)
        }
        val_metrics = score_parser_predictions(pred_map, val_refs)
        score_key = (val_metrics["all_core_fields_acc"], -val_loss)
        is_best = score_key > best_score
        if is_best:
            best_score = score_key
            best_epoch = ep
            _, best_sha, _ = save_lora(model, args.out_dir, meta_cfg={
                "run_name": run_name,
                "model_dir": args.model_dir,
                "train_file": args.train_file,
                "val_file": args.val_file,
                "lr": args.lr,
                "epochs": args.epochs,
                "best_epoch": ep,
                "batch_size": args.batch_size,
                "grad_accum": args.grad_accum,
                "seed": args.seed,
            })

        ep_rec = {
            "epoch": ep,
            "train_loss": round(train_loss, 5),
            "val_loss": round(val_loss, 5),
            "val_metrics": val_metrics,
            "is_best": is_best,
        }
        epoch_logs.append(ep_rec)
        print(
            f"[epoch {ep}/{args.epochs}] train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
            f"all_acc={val_metrics['all_core_fields_acc']:.4f} parse={val_metrics['parse_rate']:.4f}"
            + (" *BEST*" if is_best else ""),
            flush=True,
        )

    log_obj = {
        "run_name": run_name,
        "model_dir": args.model_dir,
        "out_dir": args.out_dir,
        "train_file": args.train_file,
        "val_file": args.val_file,
        "n_train": len(train_rows),
        "n_val": len(val_rows),
        "lr": args.lr,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "seed": args.seed,
        "replaced_layers": len(replaced),
        "trainable_params": trainable,
        "total_params": total,
        "best_epoch": best_epoch,
        "adapter_sha256": best_sha,
        "elapsed_s": round(time.time() - t_start, 2),
        "history": epoch_logs,
    }
    with open(os.path.join(run_log_dir, "train_log.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(log_obj, fh, ensure_ascii=False, indent=2)
    return 0


# ------------------------------------------------------------------ подкоманда eval
def cmd_eval(args):
    import claims as cl_mod
    import claims_bench_systems as cbs_mod

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sys_prompt = open(os.path.join(PROMPTS_DIR, "s3_parser_system.txt"), encoding="utf-8").read().strip("\n")
    user_tmpl = open(os.path.join(PROMPTS_DIR, "s3_parser_user.txt"), encoding="utf-8").read().strip("\n")
    sent_file = getattr(args, "sentences_file", "sentences.csv") or "sentences.csv"
    items = cbs_mod.load_items(args.split, sent_file)
    is_templated = os.path.basename(sent_file) != "sentences.csv"

    run_dir = os.path.join(RUNS_DIR, args.run_name)
    os.makedirs(run_dir, exist_ok=True)
    cache_name = f"{args.split}_templated_preds.jsonl" if is_templated else f"{args.split}_preds.jsonl"
    cache_path = os.path.join(run_dir, cache_name)

    adapter_sha = ""
    if args.adapter_dir:
        cfg_p = os.path.join(args.adapter_dir, "adapter_config.json")
        if os.path.exists(cfg_p):
            adapter_sha = json.load(open(cfg_p, encoding="utf-8")).get("adapter_sha256", "")

    cached = {}
    if os.path.exists(cache_path) and not args.force:
        for r in read_jsonl(cache_path):
            if (
                r.get("adapter_sha256", "") == adapter_sha
                and r.get("model_dir") == args.model_dir
                and (not is_templated or r.get("sentences_file") == sent_file)
            ):
                cached[r["item_id"]] = r

    todo = [(iid, doc, sent) for iid, doc, sent in items if iid not in cached]
    if todo:
        model, tok = load_hf_model_and_tokenizer(args.model_dir, device)
        if args.adapter_dir:
            model, cfg = load_lora(model, args.adapter_dir)
            adapter_sha = cfg.get("adapter_sha256", adapter_sha)
            model = merge_lora_for_inference(model)
        msgs = [
            [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_tmpl.replace("{{SENTENCE}}", sent)},
            ]
            for _, _, sent in todo
        ]

        def _flush_batch(start_idx, batch_out):
            for (iid, doc, sent), (raw_txt, lat) in zip(todo[start_idx:start_idx + len(batch_out)], batch_out):
                rec = {
                    "item_id": iid,
                    "doc_id": doc,
                    "split": args.split,
                    "model_dir": args.model_dir,
                    "adapter_dir": args.adapter_dir or "",
                    "adapter_sha256": adapter_sha,
                    "raw_text": raw_txt,
                    "parsed": parse_json_clean(raw_txt),
                    "latency_s": round(lat, 4),
                }
                if is_templated:
                    rec["sentences_file"] = sent_file
                cached[iid] = rec
            partial = [cached[iid] for iid, _, _ in items if iid in cached]
            write_jsonl(cache_path, partial)

        generate_batch(model, tok, msgs, device, batch_size=args.batch_size, on_batch=_flush_batch)

    ordered_rows = [cached[iid] for iid, _, _ in items]
    write_jsonl(cache_path, ordered_rows)

    gold = cl_mod.load_gold()
    verdicts = {}
    for iid, doc, sent in items:
        rec = cached[iid]
        p = rec["parsed"]
        if not isinstance(p, dict):
            verdicts[iid] = "abstain"
            rec["reason"] = "parse_failure"
            continue
        claim = cbs_mod.s3_claim(doc, sent, p)
        res = cl_mod.verify_claim(claim, gold)
        v = res["verdict"]
        if v == "abstain_far":
            v = "contradicts"
        if v == "contradicts" and claim.get("kind") == "value" and cbs_mod.rounded_match(doc, sent, claim):
            v = "consistent"
        verdicts[iid] = cbs_mod.map_verdict(v)
        rec["reason"] = v
        rec["verdict"] = verdicts[iid]
    write_jsonl(cache_path, ordered_rows)

    os.makedirs(PREDS_DIR, exist_ok=True)
    pred_name = f"pred_{args.run_name}_templated.csv" if is_templated else f"pred_{args.run_name}.csv"
    pred_path = os.path.join(PREDS_DIR, pred_name)
    existing = {}
    if os.path.exists(pred_path):
        for r in cbs_mod.read_csv(pred_path):
            existing[r["item_id"]] = r["verdict"]
    existing.update(verdicts)
    with open(pred_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("item_id;verdict\n")
        for iid, v in sorted(existing.items()):
            fh.write(f"{iid};{v}\n")

    print(f"Eval done: run={args.run_name} sent={sent_file} split={args.split} n={len(items)} -> {pred_path}")
    return 0


# ------------------------------------------------------------------ подкоманда summarize
def cmd_summarize(_args):
    import claims_bench as cb_mod
    import claims_bench_posthoc as ph_mod
    import claims_bench_systems as cbs_mod

    # 1. Парсерные метрики на DEV и TEST
    val_refs = load_val_ref_items(os.path.join(FT_DIR, "val_dev.jsonl"))
    dev_bench_refs = load_bench_ref_items("dev")
    test_bench_refs = load_bench_ref_items("test")

    parser_eval = {"dev_val": {}, "dev_slots": {}, "test_slots": {}}

    # Добавляем S3-8B (hybrid) как референсную точку
    for sp, sp_refs, key in (("dev", dev_bench_refs, "dev_slots"), ("test", test_bench_refs, "test_slots")):
        det_p = os.path.join(BENCH, "runs", f"last_detail_hybrid_{sp}.json")
        if os.path.exists(det_p):
            det = json.load(open(det_p, encoding="utf-8"))
            pmap = {iid: parse_json_clean(info.get("raw", "")) for iid, info in det.items()}
            parser_eval[key]["hybrid_8b"] = score_parser_predictions(pmap, sp_refs)
            if sp == "dev":
                parser_eval["dev_val"]["hybrid_8b"] = score_parser_predictions(pmap, val_refs)

    run_names = sorted(d for d in os.listdir(RUNS_DIR) if os.path.isdir(os.path.join(RUNS_DIR, d))) if os.path.isdir(RUNS_DIR) else []
    configs = {}
    for rn in run_names:
        rdir = os.path.join(RUNS_DIR, rn)
        tlog = os.path.join(rdir, "train_log.json")
        if os.path.exists(tlog):
            configs[rn] = json.load(open(tlog, encoding="utf-8"))
        dev_p = os.path.join(rdir, "dev_preds.jsonl")
        if os.path.exists(dev_p):
            pmap = {r["item_id"]: r.get("parsed") for r in read_jsonl(dev_p)}
            parser_eval["dev_val"][rn] = score_parser_predictions(pmap, val_refs)
            parser_eval["dev_slots"][rn] = score_parser_predictions(pmap, dev_bench_refs)
        test_p = os.path.join(rdir, "test_preds.jsonl")
        if os.path.exists(test_p):
            pmap = {r["item_id"]: r.get("parsed") for r in read_jsonl(test_p)}
            parser_eval["test_slots"][rn] = score_parser_predictions(pmap, test_bench_refs)

    # 2. Конечные метрики бенчмарка на TEST (временная папка, заморозка BENCH не трогается)
    tmp_dir = tempfile.mkdtemp(prefix="ft_sum_", dir=os.environ.get("TMP") or tempfile.gettempdir())
    try:
        for fn in ("labels.csv", "slots.csv"):
            shutil.copy(os.path.join(BENCH, fn), tmp_dir)
        shutil.copy(os.path.join(BENCH, "pred_hybrid.csv"), tmp_dir)
        s1g_path = os.path.join(ph_mod.PRED_DIR, "pred_regex_glue.csv")
        if not os.path.exists(s1g_path):
            ph_mod.write_preds()
        shutil.copy(s1g_path, tmp_dir)

        test_ids = {r["item_id"] for r in cbs_mod.read_csv(os.path.join(BENCH, "labels.csv")) if r["split"] == "test"}
        if os.path.isdir(PREDS_DIR):
            for fn in sorted(os.listdir(PREDS_DIR)):
                if fn.startswith("pred_") and fn.endswith(".csv"):
                    p = cb_mod.load_preds(os.path.join(PREDS_DIR, fn))
                    if test_ids <= set(p.keys()):
                        shutil.copy(os.path.join(PREDS_DIR, fn), tmp_dir)

        bench_test = cb_mod.score(tmp_dir, "test", write=False, require_sentences=False)
        # Дополнительно: FAR среди отвеченных C (с CP и кластерным CI)
        labels = {r["item_id"]: r for r in cbs_mod.read_csv(os.path.join(BENCH, "labels.csv")) if r["split"] == "test"}
        slots = {r["item_id"]: r for r in cbs_mod.read_csv(os.path.join(BENCH, "slots.csv")) if r["split"] == "test"}
        docs = sorted({slots[i]["doc_id"] for i in test_ids})
        didx = {d: k for k, d in enumerate(docs)}
        samples = cb_mod.boot_resamples(len(docs))
        c_items = [i for i in sorted(test_ids) if labels[i]["label"] == "C"]

        far_answered = {}
        for fn in sorted(os.listdir(tmp_dir)):
            if not (fn.startswith("pred_") and fn.endswith(".csv")):
                continue
            sname = fn[5:-4]
            p = cb_mod.load_preds(os.path.join(tmp_dir, fn))
            ans_c = [i for i in c_items if p[i] in ("consistent", "contradicts")]
            con_x = sum(1 for i in ans_c if p[i] == "contradicts")
            acc = [[0, 0] for _ in docs]
            for i in ans_c:
                acc[didx[slots[i]["doc_id"]]][0] += int(p[i] == "contradicts")
                acc[didx[slots[i]["doc_id"]]][1] += 1
            pt, lo, hi = cb_mod.cluster_ci([tuple(a) for a in acc], samples)
            cp = list(cb_mod.clopper_pearson(con_x, len(ans_c))) if ans_c else [0.0, 1.0]
            far_answered[sname] = {
                "contradicts": con_x,
                "answered": len(ans_c),
                "n_c": len(c_items),
                "rate": round(con_x / len(ans_c), 4) if ans_c else 0.0,
                "cp_ci": [round(x, 4) for x in cp],
                "cluster_ci": [round(lo, 4), round(hi, 4)],
            }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    # Фильтруем пары McNemar относительно regex_glue и hybrid
    key_pairs = [
        t for t in bench_test["pairs"]
        if ({"regex_glue", "hybrid"} & {t["a"], t["b"]})
    ]

    summary = {
        "parser_eval": parser_eval,
        "bench_test": bench_test,
        "far_answered_c": far_answered,
        "key_pairs": key_pairs,
    }
    with open(os.path.join(FT_DIR, "config.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(configs, fh, ensure_ascii=False, indent=2)
    with open(os.path.join(FT_DIR, "results_ft.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)

    # Генерация Markdown-отчёта
    md = ["# WP3: Результаты дообучения парсера S3", ""]
    md += ["## 1. Точность полей JSON парсера (TEST объективные слоты)", "",
           "| модель | parse | analyte | values | unit | kind | water_body | years | flags | all_core |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for name, m in parser_eval["test_slots"].items():
        md.append(
            f"| {name} | {100*m['parse_rate']:.1f}% | {100*m['analyte_id_acc']:.1f}% | "
            f"{100*m['values_acc']:.1f}% | {100*m['unit_acc']:.1f}% | {100*m['kind_acc']:.1f}% | "
            f"{100*m['water_body_acc']:.1f}% | {100*m['years_acc']:.1f}% | "
            f"{100*m['flags_acc']:.1f}% | {100*m['all_core_fields_acc']:.1f}% |"
        )
    md += ["", "## 2. Конечные метрики claims_bench (TEST, n=410)", "",
           "| система | Recall X (кластерный CI) | FAR C | FA D | abstain X | abstain C | FAR среди отвеч. C | strict |",
           "|---|---|---|---|---|---|---|---|"]
    for sname, ent in bench_test["systems"].items():
        cls = ent["classes"]
        fa = far_answered.get(sname, {})
        f_clus = lambda k: "%.1f%% [%.1f; %.1f]" % tuple(100 * x for x in ent["cluster_ci"][k])
        md.append(
            f"| {sname} | {ent['recall_X']}/{cls['X']['n']} ({f_clus('recall_X')}) | "
            f"{ent['far_C']}/{cls['C']['n']} ({f_clus('far_C')}) | "
            f"{ent['fa_D']}/{cls['D']['n']} ({f_clus('fa_D')}) | "
            f"{cls['X']['abstain']}/{cls['X']['n']} | {cls['C']['abstain']}/{cls['C']['n']} | "
            f"{fa.get('contradicts', 0)}/{fa.get('answered', 0)} ({100*fa.get('rate', 0):.1f}%) | "
            f"{ent['strict_correct']}/{ent['n']} |"
        )
    md += ["", "## 3. Парные сравнения (McNemar vs regex_glue и hybrid)", "",
           "| A | B | тест | n | только A | только B | p | разность A−B (кластерный 95% CI) |",
           "|---|---|---|---|---|---|---|---|"]
    for t in key_pairs:
        md.append(
            f"| {t['a']} | {t['b']} | {t['test']} | {t['n']} | {t['a_only']} | {t['b_only']} | "
            f"{t['p']:.4g} | {100*t['diff_a_minus_b']:+.1f} пп [{100*t['diff_cluster_ci'][0]:+.1f}; {100*t['diff_cluster_ci'][1]:+.1f}] |"
        )
    with open(os.path.join(FT_DIR, "results_ft.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(md) + "\n")
    print("Wrote", os.path.join(FT_DIR, "results_ft.json"), "and results_ft.md")
    return 0


# ------------------------------------------------------------------ self-test (CPU synthetic model)
class _TinyBlock(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.k_proj = nn.Linear(hidden, hidden, bias=False)
        self.v_proj = nn.Linear(hidden, hidden, bias=False)
        self.o_proj = nn.Linear(hidden, hidden, bias=False)
        self.gate_proj = nn.Linear(hidden, hidden * 2, bias=False)
        self.up_proj = nn.Linear(hidden, hidden * 2, bias=False)
        self.down_proj = nn.Linear(hidden * 2, hidden, bias=False)

    def forward(self, x):
        attn = self.o_proj(self.q_proj(x) + self.k_proj(x) + self.v_proj(x))
        h = x + attn
        mlp = self.down_proj(F.silu(self.gate_proj(h)) * self.up_proj(h))
        return h + mlp


class _TinyLM(nn.Module):
    def __init__(self, vocab_size=64, hidden=32):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden)
        self.block = _TinyBlock(hidden)
        self.lm_head = nn.Linear(hidden, vocab_size, bias=False)

    def forward(self, input_ids, labels=None):
        h = self.block(self.embed(input_ids))
        logits = self.lm_head(h)
        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )
        return logits, loss


def run_self_test():
    set_seed(42)
    base_model = _TinyLM(vocab_size=64, hidden=32)
    base_snapshot = {k: v.detach().clone() for k, v in base_model.state_dict().items()}

    # 1. Проверяем нулевое возмущение при инъекции LoRA (lora_B = 0)
    x_inp = torch.tensor([[1, 5, 9, 12, 17, 22, 30, 2]], dtype=torch.long)
    with torch.no_grad():
        logits_before, _ = base_model(x_inp)

    model, replaced, trainable, total = inject_lora(base_model, r=8, lora_alpha=16, lora_dropout=0.0)
    assert len(replaced) == 7, f"Expected 7 LoRA layers, got {len(replaced)}"
    assert trainable > 0 and trainable < total
    for pname, param in model.named_parameters():
        if "lora_" in pname:
            assert param.requires_grad, f"{pname} should be trainable"
        else:
            assert not param.requires_grad, f"{pname} should be frozen"

    model.eval()
    with torch.no_grad():
        logits_init, _ = model(x_inp)
    assert torch.allclose(logits_before, logits_init, atol=1e-6), "Initial LoRA output must match base"

    # 2. Проверяем маскирование -100 (полностью замаскированный батч не меняет градиент)
    all_masked = torch.full_like(x_inp, -100)
    _, loss_masked = model(x_inp, labels=all_masked)
    assert torch.isnan(loss_masked) or loss_masked.item() == 0.0  # PyTorch CE на одних -100 даёт NaN/0 без градиента

    # 3. Обучаем 20 шагов на частично замаскированных метках (первые 4 токена = -100)
    labels = torch.tensor([[-100, -100, -100, -100, 17, 22, 30, 2]], dtype=torch.long)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-3)
    model.train()
    losses = []
    for _ in range(20):
        opt.zero_grad(set_to_none=True)
        _, loss = model(x_inp, labels=labels)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
    assert losses[-1] < losses[0], f"Expected loss drop, got {losses[0]:.4f} -> {losses[-1]:.4f}"

    # Проверяем, что базовые веса не сдвинулись ни на бит
    for k, v0 in base_snapshot.items():
        if k in ("embed.weight", "lm_head.weight"):
            v_now = model.state_dict()[k]
        else:
            # Имя обернулось через .base_layer.
            parts = k.split(".")
            mod_name = ".".join(parts[:-1]) + ".base_layer." + parts[-1]
            v_now = model.state_dict()[mod_name]
        assert torch.equal(v0, v_now), f"Base weight changed: {k}"

    # 4. Сохранение/загрузка через safetensors -> побайтовое совпадение логитов
    tmp_dir = tempfile.mkdtemp(prefix="lora_st_", dir=os.environ.get("TMP") or tempfile.gettempdir())
    try:
        model.eval()
        with torch.no_grad():
            logits_trained, _ = model(x_inp)
        wpath, sha, _ = save_lora(model, tmp_dir, meta_cfg={"r": 8, "lora_alpha": 16, "lora_dropout": 0.0})
        assert os.path.exists(wpath) and len(sha) == 64

        reloaded = _TinyLM(vocab_size=64, hidden=32)
        reloaded.load_state_dict(base_snapshot)
        reloaded, _ = load_lora(reloaded, tmp_dir)
        reloaded.eval()
        with torch.no_grad():
            logits_reloaded, _ = reloaded(x_inp)
        max_diff = float((logits_trained - logits_reloaded).abs().max().item())
        assert max_diff < 1e-6, f"Reload mismatch: {max_diff}"

        reloaded = merge_lora_for_inference(reloaded)
        reloaded.eval()
        with torch.no_grad():
            logits_merged, _ = reloaded(x_inp)
        merge_diff = float((logits_trained - logits_merged).abs().max().item())
        assert merge_diff < 1e-5, f"Merge mismatch: {merge_diff}"
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    # 5. Проверяем strip_thinking + parse_json_clean + score_parser_predictions на моке
    raw_think = '<think>\nразмышления\n</think>\n{"analyte": "медь", "values": [0.05], "unit": "мг/дм³", "kind": "value", "water_body": "оз. Копа", "site": null, "years": [2020], "is_norm": false, "is_citation": false, "is_comparison_other_object": false}'
    parsed = parse_json_clean(raw_think)
    assert parsed is not None and parsed["kind"] == "value" and parsed["values"] == [0.05]

    kb = _get_kb()
    import claims as cl_mod
    aid_cu = cl_mod.find_analyte("медь", kb["forms"])
    wb_kopa = cl_mod.find_bodies("оз. Копа", kb["bodies"])
    mock_ref = [{
        "item_id": "m1", "analyte_id": aid_cu, "values": [0.05], "unit": "мг/дм3",
        "kind": "value", "water_body_ids": wb_kopa, "years": [2020],
        "is_norm": False, "is_citation": False, "is_comparison_other_object": False,
    }]
    sc = score_parser_predictions({"m1": parsed}, mock_ref)
    assert sc["all_core_fields_acc"] == 1.0, f"Unexpected mock score: {sc}"

    print(
        f"SELF-TEST PASS: LoRA layers={len(replaced)} trainable={trainable}/{total} "
        f"loss={losses[0]:.3f}->{losses[-1]:.3f} reload_diff={max_diff:.1e} mock_acc=1.0"
    )
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    sub = ap.add_subparsers(dest="cmd")

    tr = sub.add_parser("train")
    tr.add_argument("--model-dir", required=True)
    tr.add_argument("--train-file", required=True)
    tr.add_argument("--val-file", required=True)
    tr.add_argument("--out-dir", required=True)
    tr.add_argument("--run-name", default=None)
    tr.add_argument("--lr", type=float, default=2e-4)
    tr.add_argument("--epochs", type=int, default=3)
    tr.add_argument("--batch-size", type=int, default=4)
    tr.add_argument("--grad-accum", type=int, default=4)
    tr.add_argument("--seed", type=int, default=42)

    ev = sub.add_parser("eval")
    ev.add_argument("--model-dir", required=True)
    ev.add_argument("--adapter-dir", default=None)
    ev.add_argument("--split", required=True, choices=["dev", "test"])
    ev.add_argument("--sentences-file", default="sentences.csv")
    ev.add_argument("--run-name", required=True)
    ev.add_argument("--batch-size", type=int, default=8)
    ev.add_argument("--force", action="store_true")

    sub.add_parser("summarize")

    args = ap.parse_args()
    if args.self_test:
        return run_self_test()
    if args.cmd == "train":
        return cmd_train(args)
    if args.cmd == "eval":
        return cmd_eval(args)
    if args.cmd == "summarize":
        return cmd_summarize(args)
    ap.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
