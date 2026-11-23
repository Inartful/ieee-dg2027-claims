# -*- coding: utf-8 -*-
"""WP1: сетка масштаба и семейств моделей (S2 судья и S3 парсер) через llama-server.exe.

Проверяет SHA-256 замороженных промптов (FROZEN.json), управляет жизненным циклом
llama-server.exe, сохраняет ответы и logprobs в кэш runs/scaling/, вырезает блоки
<think>...</think> единым детерминированным парсером и считает сводные метрики
(включая FAR среди отвеченных, кластерный бутстрап и McNemar с поправкой Холма).

Запуск:
    python _build/claims_bench_scaling.py --self-test
    python _build/claims_bench_scaling.py run --model <key|all> --role s2|s3|both --split dev|test
    python _build/claims_bench_scaling.py summarize --split dev|test
"""
import argparse
import collections
import csv
import ctypes
import hashlib
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import claims as cl_mod  # noqa: E402
import claims_bench as cb_mod  # noqa: E402
import claims_bench_posthoc as ph_mod  # noqa: E402
import claims_bench_systems as cbs_mod  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

BENCH = os.path.join(ROOT, "experiment", "claims_bench")
PROMPTS_DIR = os.path.join(BENCH, "prompts")
FROZEN_PATH = os.path.join(PROMPTS_DIR, "FROZEN.json")
SCALING_DIR = os.path.join(BENCH, "scaling")
MODELS_CSV = os.path.join(SCALING_DIR, "models.csv")
RUNS_SCALING = os.path.join(BENCH, "runs", "scaling")
LLAMA_DIR = os.path.join(ROOT, "_deps", "llama.cpp")
SERVER_EXE = os.path.join(LLAMA_DIR, "llama-server.exe")
PREREG_V3_PATH = os.path.join(BENCH, "PREREGISTRATION_v3.md")

CTX_SIZE = 32768
MAX_TOKENS = 512
TOP_LOGPROBS = 20
SERVER_WAIT_S = 120


def sha256_str(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------ FROZEN.json gate
def verify_frozen_prompts(prompts_dir=PROMPTS_DIR, frozen_path=FROZEN_PATH):
    """Жёсткая проверка SHA-256 всех 4 замороженных промптов перед инференсом."""
    if not os.path.exists(frozen_path):
        raise SystemExit(f"ОТКАЗ: не найден {frozen_path}")
    cfg = json.load(open(frozen_path, encoding="utf-8"))
    expected = cfg.get("prompts") or {}
    required = ("s2_judge_system.txt", "s2_judge_user.txt", "s3_parser_system.txt", "s3_parser_user.txt")
    for fname in required:
        if fname not in expected:
            raise SystemExit(f"ОТКАЗ: {fname} отсутствует в FROZEN.json")
        fpath = os.path.join(prompts_dir, fname)
        if not os.path.exists(fpath):
            raise SystemExit(f"ОТКАЗ: не найден файл промпта {fpath}")
        actual = sha256_file(fpath)
        if actual != expected[fname]:
            raise SystemExit(f"ОТКАЗ: SHA-256 промпта {fname} изменён ({actual} != {expected[fname]})")
    return expected


# ------------------------------------------------------------------ models.csv & сервер
def load_models_csv(path=MODELS_CSV):
    if not os.path.exists(path):
        raise SystemExit(f"ОТКАЗ: не найден {path}")
    with open(path, encoding="utf-8-sig", newline="") as fh:
        head = fh.readline()
    delim = ";" if head.count(";") >= head.count(",") else ","
    rows = []
    with open(path, encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh, delimiter=delim):
            clean = {k.strip(): (v or "").strip() for k, v in r.items() if k}
            if clean.get("model_key"):
                rows.append(clean)
    return rows


def resolve_gguf_path(raw_path):
    if os.path.isabs(raw_path):
        return raw_path
    return os.path.normpath(os.path.join(ROOT, raw_path))


def server_supports_reasoning(server_exe=SERVER_EXE):
    if not os.path.exists(server_exe):
        return True
    try:
        res = subprocess.run([server_exe, "--help"], capture_output=True, text=True, timeout=15)
        txt = (res.stdout or "") + (res.stderr or "")
        return "--reasoning" in txt
    except Exception:
        return True


def build_server_cmd(gguf_path, port, model_key, server_exe=SERVER_EXE, ctx=CTX_SIZE, ngl=99, use_reasoning_off=True):
    cmd = [
        sys.executable,
        os.path.abspath(__file__),
        "_serve-cuda",
        "-m", gguf_path,
        "--port", str(port),
        "-c", str(ctx),
        "-np", "1",
        "-ngl", str(ngl),
        "--device", "CUDA0",
        "--temp", "0",
        "--seed", "42",
    ]
    if use_reasoning_off:
        cmd.extend(["--reasoning", "off", "--reasoning-budget", "0"])
    low_key = (model_key or "").lower()
    low_base = os.path.basename(gguf_path).lower()
    if "vl" in low_key or "vl" in low_base:
        cmd.append("--no-mmproj")
    return cmd


def _serve_cuda_entry(server_args):
    """Запускает llama-server-impl.dll с предварительной инициализацией nvcuda.cuInit(0),
    чтобы обойти конфликт драйвера CUDA 13.4 и cudart64_12.dll (тихий откат на CPU)."""
    os.environ["PATH"] = LLAMA_DIR + os.pathsep + os.environ.get("PATH", "")
    if hasattr(os, "add_dll_directory"):
        os.add_dll_directory(LLAMA_DIR)
    rc_init = ctypes.WinDLL("nvcuda.dll").cuInit(0)
    if rc_init != 0:
        raise RuntimeError(f"cuInit(0) failed with code {rc_init}")
    ggml = ctypes.CDLL(os.path.join(LLAMA_DIR, "ggml.dll"))
    ggml.ggml_backend_load_all_from_path.argtypes = [ctypes.c_char_p]
    ggml.ggml_backend_load_all_from_path(LLAMA_DIR.encode("utf-8"))
    dll = ctypes.CDLL(os.path.join(LLAMA_DIR, "llama-server-impl.dll"))
    fn = getattr(dll, "?llama_server@@YAHHPEAPEAD@Z")
    fn.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
    fn.restype = ctypes.c_int
    raw_args = [b"llama-server"] + [a.encode("utf-8") for a in server_args]
    argv_arr = (ctypes.c_char_p * len(raw_args))(*raw_args)
    return int(fn(len(raw_args), argv_arr))


class LlamaServer:
    """Контекстный менеджер запуска и гарантированного завершения llama-server на GPU."""

    def __init__(self, cmd, port, log_path, wait_s=SERVER_WAIT_S):
        self.cmd = cmd
        self.port = int(port)
        self.log_path = log_path
        self.wait_s = wait_s
        self.proc = None
        self._log_fh = None

    def __enter__(self):
        os.makedirs(os.path.dirname(self.log_path), exist_ok=True)
        self._log_fh = open(self.log_path, "w", encoding="utf-8", errors="replace")
        env = dict(os.environ)
        env["PATH"] = LLAMA_DIR + os.pathsep + env.get("PATH", "")
        self.proc = subprocess.Popen(
            self.cmd,
            stdout=self._log_fh,
            stderr=subprocess.STDOUT,
            cwd=ROOT,
            env=env,
        )
        health_url = f"http://127.0.0.1:{self.port}/health"
        deadline = time.time() + self.wait_s
        try:
            while time.time() < deadline:
                if self.proc.poll() is not None:
                    raise RuntimeError(
                        f"llama-server завершился преждевременно (rc={self.proc.returncode}); лог: {self.log_path}"
                    )
                try:
                    with urllib.request.urlopen(health_url, timeout=2) as resp:
                        if resp.status == 200:
                            self._log_fh.flush()
                            log_txt = open(self.log_path, encoding="utf-8", errors="replace").read()
                            if "loaded CUDA backend" not in log_txt or "failed to initialize CUDA" in log_txt:
                                raise RuntimeError(f"CUDA backend не активен в логе сервера: {self.log_path}")
                            return self
                except RuntimeError:
                    raise
                except Exception:
                    pass
                time.sleep(0.5)
            raise TimeoutError(f"llama-server не стал healthy за {self.wait_s}s; лог: {self.log_path}")
        except Exception:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, exc_type, exc_val, exc_tb):
        try:
            if self.proc is not None and self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=5)
        finally:
            if self._log_fh is not None:
                self._log_fh.close()
        return False


# ------------------------------------------------------------------ очистка и парсинг ответа
def strip_thinking(text):
    """Единый детерминированный адаптер: вырезает <think>...</think> и незакрытый <think>."""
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


def extract_s2_verdict(response_text):
    obj = parse_json_clean(response_text)
    if obj is None:
        return "abstain", True
    v = str(obj.get("verdict", "")).strip().lower()
    if v not in ("consistent", "contradicts", "abstain"):
        return "abstain", True
    return v, False


def extract_s3_verdict(doc, sentence, response_text, kb):
    p = parse_json_clean(response_text)
    if p is None:
        return "abstain", {"parse_failure": True, "reason": "parse_failure"}
    claim = cbs_mod.s3_claim(doc, sentence, p)
    res = cl_mod.verify_claim(claim, kb["gold"])
    v = res["verdict"]
    if v == "abstain_far":
        v = "contradicts"
    if v == "contradicts" and claim.get("kind") == "value" and cbs_mod.rounded_match(doc, sentence, claim):
        v = "consistent"
    return cbs_mod.map_verdict(v), {"parse_failure": False, "reason": v, "claim": claim}


# ------------------------------------------------------------------ HTTP-запрос и кэш
def query_llm_cached(url, model_key, role, split, item_id, messages, allow_no_logprobs=False):
    req = {
        "model": model_key,
        "messages": messages,
        "temperature": 0,
        "seed": 42,
        "max_tokens": MAX_TOKENS,
        "logprobs": True,
        "top_logprobs": TOP_LOGPROBS,
    }
    req_sha = sha256_str(json.dumps(req, ensure_ascii=False, sort_keys=True))
    cache_dir = os.path.join(RUNS_SCALING, f"{role}_{model_key}", split)
    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(cache_dir, f"{item_id}.json")

    if os.path.exists(cache_path):
        rec = json.load(open(cache_path, encoding="utf-8"))
        if rec.get("request_sha256") == req_sha and rec.get("response_text") is not None:
            if allow_no_logprobs or rec.get("logprobs") is not None or rec.get("finish_reason") == "error":
                return rec

    delay = 3
    deadline = time.time() + 1800
    while True:
        t0 = time.time()
        try:
            q = urllib.request.Request(
                url,
                data=json.dumps(req).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(q, timeout=600) as resp_fh:
                resp = json.loads(resp_fh.read().decode("utf-8"))
            lat = time.time() - t0
            break
        except urllib.error.HTTPError as err:
            lat = time.time() - t0
            if err.code == 400:
                body = err.read().decode("utf-8", "replace")
                rec = {
                    "item_id": item_id,
                    "model_key": model_key,
                    "role": role,
                    "request_sha256": req_sha,
                    "response_text": "",
                    "reasoning_content": None,
                    "logprobs": None,
                    "finish_reason": "error",
                    "error": body[:500],
                    "usage": None,
                    "latency_s": round(lat, 4),
                }
                with open(cache_path, "w", encoding="utf-8", newline="\n") as fh:
                    json.dump(rec, fh, ensure_ascii=False, indent=1)
                return rec
            if time.time() > deadline:
                raise
            time.sleep(delay)
            delay = min(delay * 2, 120)
        except Exception as exc:
            if time.time() > deadline:
                raise
            print(f"LLM retry ({exc}); wait {delay}s", flush=True)
            time.sleep(delay)
            delay = min(delay * 2, 120)

    ch = resp["choices"][0]
    msg = ch.get("message") or {}
    rec = {
        "item_id": item_id,
        "model_key": model_key,
        "role": role,
        "request_sha256": req_sha,
        "response_text": msg.get("content") or "",
        "reasoning_content": msg.get("reasoning_content"),
        "logprobs": ch.get("logprobs"),
        "finish_reason": ch.get("finish_reason"),
        "usage": resp.get("usage"),
        "latency_s": round(lat, 4),
    }
    with open(cache_path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(rec, fh, ensure_ascii=False, indent=1)
    return rec


def write_scaling_preds(role, model_key, items_verdicts):
    os.makedirs(SCALING_DIR, exist_ok=True)
    path = os.path.join(SCALING_DIR, f"preds_{role}_{model_key}.csv")
    existing = {}
    if os.path.exists(path):
        existing = cb_mod.load_preds(path)
    existing.update(dict(items_verdicts))
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("item_id;verdict\n")
        for iid, v in sorted(existing.items()):
            fh.write(f"{iid};{v}\n")
    return path


def verify_anchor_agreement(role, model_key, split, preds_dict):
    """Сверяет предсказания якоря qwen3-vl-8b с замороженным pred_llm_judge.csv / pred_hybrid.csv."""
    if model_key != "qwen3-vl-8b":
        return None
    anchor_file = "pred_llm_judge.csv" if role == "s2" else "pred_hybrid.csv"
    anchor_path = os.path.join(BENCH, anchor_file)
    if not os.path.exists(anchor_path):
        return None
    frozen = cb_mod.load_preds(anchor_path)
    common = sorted(i for i in preds_dict if i in frozen)
    matches = sum(1 for i in common if preds_dict[i] == frozen[i])
    diffs = [(i, frozen[i], preds_dict[i]) for i in common if preds_dict[i] != frozen[i]]
    print(f"Anchor check ({role}_{model_key} {split} vs {anchor_file}): {matches}/{len(common)} exact match", flush=True)
    if diffs:
        print("  Anchor diffs (first 5):", diffs[:5], flush=True)
    return {"anchor_file": anchor_file, "n": len(common), "matches": matches, "diffs": diffs[:20]}


# ------------------------------------------------------------------ подкоманда run
def run_role_for_model(url, model_key, role, split, limit=None):
    items = cbs_mod.load_items(split, "sentences.csv")
    if limit is not None and limit > 0:
        items = items[:limit]

    kb = cbs_mod._kb()
    sys_prompt = cbs_mod.prompt_text("s2_judge_system.txt" if role == "s2" else "s3_parser_system.txt")
    user_tmpl = cbs_mod.prompt_text("s2_judge_user.txt" if role == "s2" else "s3_parser_user.txt")

    verdicts = {}
    parse_failures = 0
    lats = []

    for idx, (iid, doc, sent) in enumerate(items, 1):
        if role == "s2":
            ctx = json.load(open(os.path.join(BENCH, "context", f"{iid}.json"), encoding="utf-8"))
            ctx = {k: v for k, v in ctx.items() if k in ("analyte_id", "analyte_name_ru", "doc_id", "analyte_rows", "tables")}
            user_msg = user_tmpl.replace("{{SENTENCE}}", sent).replace("{{CONTEXT}}", json.dumps(ctx, ensure_ascii=False))
        else:
            user_msg = user_tmpl.replace("{{SENTENCE}}", sent)

        msgs = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_msg}]
        rec = query_llm_cached(url, model_key, role, split, iid, msgs)
        lats.append(float(rec.get("latency_s") or 0.0))

        if role == "s2":
            v, pf = extract_s2_verdict(rec["response_text"])
        else:
            v, info = extract_s3_verdict(doc, sent, rec["response_text"], kb)
            pf = bool(info.get("parse_failure"))
        if pf:
            parse_failures += 1
        verdicts[iid] = v
        if idx % 50 == 0 or idx == len(items):
            print(f"[{role}_{model_key} {split}] {idx}/{len(items)} pf={parse_failures}", flush=True)

    pred_path = write_scaling_preds(role, model_key, verdicts.items())
    verify_anchor_agreement(role, model_key, split, verdicts)
    mean_lat = sum(lats) / len(lats) if lats else 0.0
    print(f"Saved {pred_path} (mean_lat={mean_lat:.2f}s, parse_failures={parse_failures}/{len(items)})")
    return pred_path


def cmd_run(args):
    verify_frozen_prompts()
    models = load_models_csv()
    by_key = {m["model_key"]: m for m in models}
    if args.model == "all":
        selected = models
    else:
        if args.model not in by_key:
            raise SystemExit(f"Неизвестный model_key={args.model!r} (нет в {MODELS_CSV})")
        selected = [by_key[args.model]]

    roles = ["s2", "s3"] if args.role == "both" else [args.role]
    url = f"http://127.0.0.1:{args.port}/v1/chat/completions"

    for mrow in selected:
        mkey = mrow["model_key"]
        if args.use_frozen_preds and mkey == "qwen3-vl-8b":
            items = cbs_mod.load_items(args.split, "sentences.csv")
            want_ids = {iid for iid, _, _ in items[:args.limit] if True}
            for role in roles:
                src_name = "pred_llm_judge.csv" if role == "s2" else "pred_hybrid.csv"
                frozen = cb_mod.load_preds(os.path.join(BENCH, src_name))
                sub = [(iid, frozen[iid]) for iid in sorted(want_ids) if iid in frozen]
                p = write_scaling_preds(role, mkey, sub)
                print(f"Copied frozen anchor {src_name} ({len(sub)}) -> {p}")
            continue

        if args.no_server:
            for role in roles:
                run_role_for_model(url, mkey, role, args.split, limit=args.limit)
        else:
            gguf = resolve_gguf_path(mrow["gguf_path"])
            if not os.path.exists(gguf):
                raise SystemExit(f"Не найден GGUF для {mkey}: {gguf}")
            use_rea = server_supports_reasoning(SERVER_EXE)
            cmd = build_server_cmd(gguf, args.port, mkey, use_reasoning_off=use_rea)
            log_path = os.path.join(RUNS_SCALING, f"_server_{mkey}.log")
            with LlamaServer(cmd, args.port, log_path):
                for role in roles:
                    run_role_for_model(url, mkey, role, args.split, limit=args.limit)
    return 0


# ------------------------------------------------------------------ статистика и summarize
def _per_doc_pairs(items, docof, docs, didx, num_fn, den_fn=None):
    acc = [[0, 0] for _ in docs]
    for iid in items:
        k = didx[docof[iid]]
        acc[k][0] += int(num_fn(iid))
        acc[k][1] += int(den_fn(iid)) if den_fn is not None else 1
    return [tuple(a) for a in acc]


def _ci_pack(k, n, per_doc, samples):
    cp_lo, cp_hi = cb_mod.clopper_pearson(k, n) if n else (0.0, 1.0)
    pt, cl_lo, cl_hi = cb_mod.cluster_ci(per_doc, samples)
    return {
        "k": k,
        "n": n,
        "rate": round(k / n, 4) if n else 0.0,
        "cp_ci": [round(cp_lo, 4), round(cp_hi, 4)],
        "cluster_ci": [round(cl_lo, 4), round(cl_hi, 4)],
        "cluster_point": round(pt, 4) if pt == pt else 0.0,
    }


def _collect_run_diagnostics(sysname, split, ids):
    """Читает parse_failure_rate и latency_s из кэша runs/scaling/ или runs/."""
    lats = []
    pf = 0
    total = 0

    m = re.match(r"^(s2|s3)_(.+)$", sysname)
    if m:
        rdir = os.path.join(RUNS_SCALING, sysname, split)
        role = m.group(1)
        if os.path.isdir(rdir):
            for iid in ids:
                fp = os.path.join(rdir, f"{iid}.json")
                if not os.path.exists(fp):
                    continue
                rec = json.load(open(fp, encoding="utf-8"))
                total += 1
                if rec.get("latency_s") is not None:
                    lats.append(float(rec["latency_s"]))
                txt = rec.get("response_text") or ""
                if role == "s2":
                    _, is_pf = extract_s2_verdict(txt)
                else:
                    is_pf = parse_json_clean(txt) is None
                if is_pf:
                    pf += 1
    elif sysname in ("llm_judge", "hybrid"):
        rdir = os.path.join(BENCH, "runs", sysname, split)
        if os.path.isdir(rdir):
            for iid in ids:
                fp = os.path.join(rdir, f"{iid}.json")
                if not os.path.exists(fp):
                    continue
                rec = json.load(open(fp, encoding="utf-8"))
                total += 1
                if rec.get("latency_s") is not None:
                    lats.append(float(rec["latency_s"]))
                txt = rec.get("response_text") or ""
                if sysname == "llm_judge":
                    _, is_pf = extract_s2_verdict(txt)
                else:
                    is_pf = parse_json_clean(txt) is None
                if is_pf:
                    pf += 1

    return {
        "n_cached": total,
        "parse_failures": pf,
        "parse_failure_rate": round(pf / total, 4) if total else None,
        "mean_latency_s": round(sum(lats) / len(lats), 4) if lats else None,
        "median_latency_s": round(statistics.median(lats), 4) if lats else None,
    }


def compute_scaling_metrics(preds_map, labels, slots, split, meta_by_sys=None, diag_by_sys=None):
    """Полный расчёт метрик WP1 + кластерный CI + FAR среди отвеченных + McNemar/Holm."""
    ids = sorted(i for i, l in labels.items() if l["split"] == split)
    exp = {"C": "consistent", "X": "contradicts", "D": "abstain"}
    docof = {i: slots[i]["doc_id"] for i in ids}
    docs = sorted({docof[i] for i in ids})
    didx = {d: k for k, d in enumerate(docs)}
    samples = cb_mod.boot_resamples(len(docs))

    x_ids = [i for i in ids if labels[i]["label"] == "X"]
    c_ids = [i for i in ids if labels[i]["label"] == "C"]
    d_ids = [i for i in ids if labels[i]["label"] == "D"]

    systems = {}
    for sname, p in sorted(preds_map.items()):
        sub = {i: p[i] for i in ids}
        rec_k = sum(1 for i in x_ids if sub[i] == "contradicts")
        far_k = sum(1 for i in c_ids if sub[i] == "contradicts")
        fad_k = sum(1 for i in d_ids if sub[i] == "contradicts")
        abs_x = sum(1 for i in x_ids if sub[i] == "abstain")
        abs_c = sum(1 for i in c_ids if sub[i] == "abstain")
        abs_d = sum(1 for i in d_ids if sub[i] == "abstain")
        ans_c_ids = [i for i in c_ids if sub[i] in ("consistent", "contradicts")]
        ans_far_k = sum(1 for i in ans_c_ids if sub[i] == "contradicts")
        strict_k = sum(1 for i in ids if sub[i] == exp[labels[i]["label"]])

        ent = {
            "n": len(ids),
            "meta": (meta_by_sys or {}).get(sname, {}),
            "diagnostics": (diag_by_sys or {}).get(sname, {}),
            "recall_X": _ci_pack(rec_k, len(x_ids), _per_doc_pairs(x_ids, docof, docs, didx, lambda i: sub[i] == "contradicts"), samples),
            "far_C": _ci_pack(far_k, len(c_ids), _per_doc_pairs(c_ids, docof, docs, didx, lambda i: sub[i] == "contradicts"), samples),
            "fa_D": _ci_pack(fad_k, len(d_ids), _per_doc_pairs(d_ids, docof, docs, didx, lambda i: sub[i] == "contradicts"), samples),
            "abstain_X": _ci_pack(abs_x, len(x_ids), _per_doc_pairs(x_ids, docof, docs, didx, lambda i: sub[i] == "abstain"), samples),
            "abstain_C": _ci_pack(abs_c, len(c_ids), _per_doc_pairs(c_ids, docof, docs, didx, lambda i: sub[i] == "abstain"), samples),
            "abstain_D": _ci_pack(abs_d, len(d_ids), _per_doc_pairs(d_ids, docof, docs, didx, lambda i: sub[i] == "abstain"), samples),
            "answered_C": len(ans_c_ids),
            "far_answered_C": _ci_pack(
                ans_far_k,
                len(ans_c_ids),
                _per_doc_pairs(
                    c_ids, docof, docs, didx,
                    lambda i: sub[i] == "contradicts",
                    lambda i: sub[i] in ("consistent", "contradicts"),
                ),
                samples,
            ),
            "strict_correct": _ci_pack(strict_k, len(ids), _per_doc_pairs(ids, docof, docs, didx, lambda i: sub[i] == exp[labels[i]["label"]]), samples),
        }
        systems[sname] = ent

    # Парные тесты Мак-Немара: (1) каждый s2_/s3_ против hybrid; (2) s2_<m> против s3_<m>
    pair_specs = []
    if "hybrid" in preds_map:
        for sname in sorted(preds_map):
            if sname.startswith("s2_") or sname.startswith("s3_"):
                pair_specs.append((sname, "hybrid", "vs_hybrid"))
    for sname in sorted(preds_map):
        if sname.startswith("s2_"):
            mkey = sname[3:]
            s3_name = f"s3_{mkey}"
            if s3_name in preds_map:
                pair_specs.append((sname, s3_name, "s2_vs_s3_same_model"))

    pairs = []
    cd_ids = [i for i in ids if labels[i]["label"] in ("C", "D")]
    for a_name, b_name, group_tag in pair_specs:
        pa, pb = preds_map[a_name], preds_map[b_name]
        family_a = (meta_by_sys or {}).get(a_name, {}).get("family", "")
        for tname, sel, pred_fn in (
            ("detect_X", x_ids, lambda v: v == "contradicts"),
            ("false_alarm_C_or_D", cd_ids, lambda v: v == "contradicts"),
            ("strict_correct", ids, None),
        ):
            if pred_fn is None:
                ya = {i: pa[i] == exp[labels[i]["label"]] for i in sel}
                yb = {i: pb[i] == exp[labels[i]["label"]] for i in sel}
            else:
                ya = {i: pred_fn(pa[i]) for i in sel}
                yb = {i: pred_fn(pb[i]) for i in sel}
            a_only = sum(1 for i in sel if ya[i] and not yb[i])
            b_only = sum(1 for i in sel if yb[i] and not ya[i])
            dci = cb_mod.cluster_ci(_per_doc_pairs(sel, docof, docs, didx, lambda i: int(ya[i]) - int(yb[i])), samples)
            pairs.append({
                "a": a_name,
                "b": b_name,
                "pair_group": group_tag,
                "family_a": family_a,
                "test": tname,
                "primary": tname != "strict_correct",
                "n": len(sel),
                "a_only": a_only,
                "b_only": b_only,
                "p": cb_mod.mcnemar_exact(a_only, b_only),
                "diff_a_minus_b": round(dci[0], 4),
                "diff_cluster_ci": [round(dci[1], 4), round(dci[2], 4)],
            })

    # Поправка Холма: отдельно внутри семейства qwen3 и по всей сетке
    prim_all = [t for t in pairs if t["primary"]]
    if prim_all:
        for t, padj in zip(prim_all, cb_mod.holm([t["p"] for t in prim_all])):
            t["p_holm_all"] = padj
    prim_qwen3 = [t for t in pairs if t["primary"] and t.get("family_a", "").lower() == "qwen3"]
    if prim_qwen3:
        for t, padj in zip(prim_qwen3, cb_mod.holm([t["p"] for t in prim_qwen3])):
            t["p_holm_qwen3"] = padj

    return {
        "split": split,
        "cluster": {"iters": cb_mod.BOOT_ITERS, "seed": cb_mod.BOOT_SEED, "n_docs": len(docs), "docs": docs},
        "systems": systems,
        "pairs": pairs,
    }


def cmd_summarize(args):
    if args.split == "test" and not os.path.exists(PREREG_V3_PATH):
        raise SystemExit(
            f"ОТКАЗ: оценка TEST запрещена без пререгистрации {PREREG_V3_PATH} (ТЗ §2.1)"
        )

    labels = {r["item_id"]: r for r in cbs_mod.read_csv(os.path.join(BENCH, "labels.csv"))}
    slots = {r["item_id"]: r for r in cbs_mod.read_csv(os.path.join(BENCH, "slots.csv"))}
    split_ids = {i for i, l in labels.items() if l["split"] == args.split}

    models_info = {m["model_key"]: m for m in load_models_csv()} if os.path.exists(MODELS_CSV) else {}
    preds_map = {}
    meta_by_sys = {}
    diag_by_sys = {}

    # Якоря
    anchor_files = {
        "regex": os.path.join(BENCH, "pred_regex.csv"),
        "llm_judge": os.path.join(BENCH, "pred_llm_judge.csv"),
        "hybrid": os.path.join(BENCH, "pred_hybrid.csv"),
    }
    s1g_path = os.path.join(ph_mod.PRED_DIR, "pred_regex_glue.csv")
    if not os.path.exists(s1g_path):
        ph_mod.write_preds()
    anchor_files["regex_glue"] = s1g_path

    for sname, fpath in anchor_files.items():
        if os.path.exists(fpath):
            p = cb_mod.load_preds(fpath)
            if split_ids <= set(p.keys()):
                preds_map[sname] = p
                role = "s2" if sname == "llm_judge" else ("s3" if sname == "hybrid" else "symbolic")
                mkey = "qwen3-vl-8b" if sname in ("llm_judge", "hybrid") else sname
                meta_by_sys[sname] = {
                    "role": role, "model_key": mkey,
                    "family": "qwen3-vl" if mkey == "qwen3-vl-8b" else "symbolic",
                    "params_b": "8" if mkey == "qwen3-vl-8b" else "0",
                    "quant": "Q8_0" if mkey == "qwen3-vl-8b" else "-",
                }
                diag_by_sys[sname] = _collect_run_diagnostics(sname, args.split, sorted(split_ids))

    # Предсказания WP1 из experiment/claims_bench/scaling/
    if os.path.isdir(SCALING_DIR):
        for fn in sorted(os.listdir(SCALING_DIR)):
            m = re.match(r"^preds_(s2|s3)_(.+)\.csv$", fn)
            if not m:
                continue
            role, mkey = m.group(1), m.group(2)
            sname = f"{role}_{mkey}"
            p = cb_mod.load_preds(os.path.join(SCALING_DIR, fn))
            if split_ids <= set(p.keys()):
                preds_map[sname] = p
                mi = models_info.get(mkey, {})
                meta_by_sys[sname] = {
                    "role": role,
                    "model_key": mkey,
                    "family": mi.get("family", ""),
                    "params_b": mi.get("params_b", ""),
                    "quant": mi.get("quant", ""),
                }
                diag_by_sys[sname] = _collect_run_diagnostics(sname, args.split, sorted(split_ids))

    res = compute_scaling_metrics(preds_map, labels, slots, args.split, meta_by_sys, diag_by_sys)

    # Запись JSON + MD + scaling_curve_data.csv
    os.makedirs(SCALING_DIR, exist_ok=True)
    out_json = os.path.join(SCALING_DIR, f"results_scaling_{args.split}.json")
    out_md = os.path.join(SCALING_DIR, f"results_scaling_{args.split}.md")
    with open(out_json, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=2)

    md_lines = format_scaling_md(res)
    with open(out_md, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(md_lines)

    if args.split == "test":
        with open(os.path.join(SCALING_DIR, "results_scaling.json"), "w", encoding="utf-8", newline="\n") as fh:
            json.dump(res, fh, ensure_ascii=False, indent=2)
        with open(os.path.join(SCALING_DIR, "results_scaling.md"), "w", encoding="utf-8", newline="\n") as fh:
            fh.write(md_lines)

    curve_path = os.path.join(SCALING_DIR, "scaling_curve_data.csv")
    curve_cols = [
        "system", "role", "model_key", "family", "params_b", "quant", "n",
        "recall_X", "recall_X_lo", "recall_X_hi",
        "far_C", "far_C_lo", "far_C_hi",
        "fa_D", "fa_D_lo", "fa_D_hi",
        "answered_C", "far_answered_C", "far_answered_C_lo", "far_answered_C_hi",
        "strict_correct", "parse_failure_rate", "mean_latency_s", "median_latency_s",
    ]
    with open(curve_path, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=curve_cols, delimiter=";", lineterminator="\n")
        w.writeheader()
        for sname, ent in res["systems"].items():
            m = ent["meta"]
            d = ent["diagnostics"]
            w.writerow({
                "system": sname,
                "role": m.get("role", ""),
                "model_key": m.get("model_key", ""),
                "family": m.get("family", ""),
                "params_b": m.get("params_b", ""),
                "quant": m.get("quant", ""),
                "n": ent["n"],
                "recall_X": ent["recall_X"]["rate"],
                "recall_X_lo": ent["recall_X"]["cluster_ci"][0],
                "recall_X_hi": ent["recall_X"]["cluster_ci"][1],
                "far_C": ent["far_C"]["rate"],
                "far_C_lo": ent["far_C"]["cluster_ci"][0],
                "far_C_hi": ent["far_C"]["cluster_ci"][1],
                "fa_D": ent["fa_D"]["rate"],
                "fa_D_lo": ent["fa_D"]["cluster_ci"][0],
                "fa_D_hi": ent["fa_D"]["cluster_ci"][1],
                "answered_C": ent["answered_C"],
                "far_answered_C": ent["far_answered_C"]["rate"],
                "far_answered_C_lo": ent["far_answered_C"]["cluster_ci"][0],
                "far_answered_C_hi": ent["far_answered_C"]["cluster_ci"][1],
                "strict_correct": ent["strict_correct"]["rate"],
                "parse_failure_rate": d.get("parse_failure_rate") if d.get("parse_failure_rate") is not None else "",
                "mean_latency_s": d.get("mean_latency_s") if d.get("mean_latency_s") is not None else "",
                "median_latency_s": d.get("median_latency_s") if d.get("median_latency_s") is not None else "",
            })

    print(f"Summarize {args.split}: {len(res['systems'])} systems -> {out_json}, {curve_path}")
    return 0


def format_scaling_md(res):
    f_cl = lambda blk: f"{blk['k']}/{blk['n']} = {100*blk['rate']:.1f}% [{100*blk['cluster_ci'][0]:.1f}; {100*blk['cluster_ci'][1]:.1f}]"
    lines = [
        f"# WP1: Масштаб и семейства моделей (`{res['split'].upper()}`)",
        "",
        f"Кластерный бутстрап по {res['cluster']['n_docs']} документам ({res['cluster']['iters']} итераций, seed={res['cluster']['seed']}).",
        "",
        "| система | семья | B | Recall X (кластерный CI) | FAR C (кластерный CI) | FA D | отвеч. C | FAR среди отвеч. C | strict | parse fail | med lat (s) |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for sname, ent in res["systems"].items():
        m = ent["meta"]
        d = ent["diagnostics"]
        pf_s = f"{100*d['parse_failure_rate']:.1f}%" if d.get("parse_failure_rate") is not None else "-"
        lat_s = f"{d['median_latency_s']:.2f}" if d.get("median_latency_s") is not None else "-"
        lines.append(
            f"| {sname} | {m.get('family', '')} | {m.get('params_b', '')} | {f_cl(ent['recall_X'])} | "
            f"{f_cl(ent['far_C'])} | {f_cl(ent['fa_D'])} | {ent['answered_C']}/{ent['far_C']['n']} | "
            f"{f_cl(ent['far_answered_C'])} | {ent['strict_correct']['k']}/{ent['n']} | {pf_s} | {lat_s} |"
        )
    lines += [
        "",
        "## Парные сравнения (точный Мак-Немар, разность с кластерным 95% CI)",
        "",
        "| A | B | группа | тест | n | только A | только B | p | p_holm_qwen3 | p_holm_all | разность A−B (кластерный CI) |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for t in res["pairs"]:
        phq = f"{t['p_holm_qwen3']:.4g}" if "p_holm_qwen3" in t else "-"
        pha = f"{t['p_holm_all']:.4g}" if "p_holm_all" in t else "-"
        lines.append(
            f"| {t['a']} | {t['b']} | {t['pair_group']} | {t['test']} | {t['n']} | {t['a_only']} | {t['b_only']} | "
            f"{t['p']:.4g} | {phq} | {pha} | "
            f"{100*t['diff_a_minus_b']:+.1f} пп [{100*t['diff_cluster_ci'][0]:+.1f}; {100*t['diff_cluster_ci'][1]:+.1f}] |"
        )
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ paired quantization control (Q8_0 vs Q4_K_M)
def cmd_quant_control(args):
    """Run and summarize paired Q8_0 vs Q4_K_M control on TEST without altering frozen WP1 scaling files."""
    import claims_bench_linker_ablation as lnk_mod

    verify_frozen_prompts()
    split = "test"
    items = cbs_mod.load_items(split, "sentences.csv")
    if args.limit is not None and args.limit > 0:
        items = items[:args.limit]
    kb = cbs_mod._kb()
    cfg = lnk_mod.load_linker_config()
    gold_v2 = lnk_mod.load_gold_v2(cfg)
    labels = {r["item_id"]: r for r in cbs_mod.read_csv(os.path.join(BENCH, "labels.csv"))}
    slots = {r["item_id"]: r for r in cbs_mod.read_csv(os.path.join(BENCH, "slots.csv"))}
    exp = {"C": "consistent", "X": "contradicts", "D": "abstain"}

    pairs_cfg = [
        ("qwen3-4b", "qwen3-4b-q4km", os.path.join(ROOT, "_deps", "models", "Qwen3-4B-Q4_K_M.gguf")),
        ("qwen3-8b", "qwen3-8b-q4km", os.path.join(ROOT, "_deps", "models", "Qwen3-8B-Q4_K_M.gguf")),
    ]
    sys_prompt_s2 = cbs_mod.prompt_text("s2_judge_system.txt")
    user_tmpl_s2 = cbs_mod.prompt_text("s2_judge_user.txt")
    sys_prompt_s3 = cbs_mod.prompt_text("s3_parser_system.txt")
    user_tmpl_s3 = cbs_mod.prompt_text("s3_parser_user.txt")
    url = f"http://127.0.0.1:{args.port}/v1/chat/completions"

    if not args.score_only:
        qc_pred_dir = os.path.join(SCALING_DIR, "quant_control")
        os.makedirs(qc_pred_dir, exist_ok=True)
        for _base_key, q4_key, gguf in pairs_cfg:
            if not os.path.exists(gguf):
                raise SystemExit(f"GGUF not found for quant control: {gguf}")
            use_rea = server_supports_reasoning(SERVER_EXE)
            cmd = build_server_cmd(gguf, args.port, q4_key, use_reasoning_off=use_rea)
            log_path = os.path.join(RUNS_SCALING, f"_server_{q4_key}.log")
            with LlamaServer(cmd, args.port, log_path):
                for role in ("s2", "s3"):
                    sp = sys_prompt_s2 if role == "s2" else sys_prompt_s3
                    ut = user_tmpl_s2 if role == "s2" else user_tmpl_s3
                    verdicts = {}
                    for idx, (iid, doc, sent) in enumerate(items, 1):
                        if role == "s2":
                            ctx = json.load(open(os.path.join(BENCH, "context", f"{iid}.json"), encoding="utf-8"))
                            ctx = {k: v for k, v in ctx.items() if k in ("analyte_id", "analyte_name_ru", "doc_id", "analyte_rows", "tables")}
                            um = ut.replace("{{SENTENCE}}", sent).replace("{{CONTEXT}}", json.dumps(ctx, ensure_ascii=False))
                        else:
                            um = ut.replace("{{SENTENCE}}", sent)
                        msgs = [{"role": "system", "content": sp}, {"role": "user", "content": um}]
                        rec = query_llm_cached(url, q4_key, role, split, iid, msgs)
                        if role == "s2":
                            v, _ = extract_s2_verdict(rec["response_text"])
                        else:
                            v, _ = extract_s3_verdict(doc, sent, rec["response_text"], kb)
                        verdicts[iid] = v
                        if idx % 100 == 0 or idx == len(items):
                            print(f"[quant-control {role}_{q4_key}] {idx}/{len(items)}", flush=True)
                    pfile = os.path.join(qc_pred_dir, f"preds_{role}_{q4_key}.csv")
                    with open(pfile, "w", encoding="utf-8", newline="\n") as fh:
                        fh.write("item_id;verdict\n")
                        for iid in sorted(verdicts):
                            fh.write(f"{iid};{verdicts[iid]}\n")

    all_keys = [("qwen3-4b", "Q8_0", "4"), ("qwen3-4b-q4km", "Q4_K_M", "4"), ("qwen3-8b", "Q8_0", "8"), ("qwen3-8b-q4km", "Q4_K_M", "8")]
    preds_map, meta_by_sys, diag_by_sys = {}, {}, {}
    ids = [iid for iid, _, _ in items]
    for mkey, qname, pb in all_keys:
        s2_dir = os.path.join(RUNS_SCALING, f"s2_{mkey}", split)
        p_s2 = {}
        for iid, _, _ in items:
            rec = json.load(open(os.path.join(s2_dir, f"{iid}.json"), encoding="utf-8"))
            p_s2[iid] = extract_s2_verdict(rec.get("response_text") or "")[0]
        sname_s2 = f"s2_{mkey}"
        preds_map[sname_s2] = p_s2
        meta_by_sys[sname_s2] = {"role": "s2", "model_key": mkey, "family": "Qwen3", "params_b": pb, "quant": qname}
        diag_by_sys[sname_s2] = _collect_run_diagnostics(sname_s2, split, ids)

        s3_dir = os.path.join(RUNS_SCALING, f"s3_{mkey}", split)
        p_strict, p_norm = {}, {}
        for iid, doc, sent in items:
            rec = json.load(open(os.path.join(s3_dir, f"{iid}.json"), encoding="utf-8"))
            parsed = parse_json_clean(rec.get("response_text") or "")
            p_strict[iid] = lnk_mod.score_item_strict(doc, sent, parsed, kb["gold"])[0]
            p_norm[iid] = lnk_mod.score_item_normalized(doc, sent, parsed, gold_v2, kb, cfg)[0]
        for suffix, pmap in (("strict", p_strict), ("norm", p_norm)):
            sn = f"s3_{mkey}_{suffix}"
            preds_map[sn] = pmap
            meta_by_sys[sn] = {"role": f"s3_{suffix}", "model_key": mkey, "family": "Qwen3", "params_b": pb, "quant": qname}
            diag_by_sys[sn] = _collect_run_diagnostics(f"s3_{mkey}", split, ids)

    metrics = compute_scaling_metrics(preds_map, labels, slots, split, meta_by_sys, diag_by_sys)
    docof = {i: slots[i]["doc_id"] for i in ids}
    docs = sorted({docof[i] for i in ids})
    didx = {d: k for k, d in enumerate(docs)}
    samples = cb_mod.boot_resamples(len(docs))
    x_ids = [i for i in ids if labels[i]["label"] == "X"]
    cd_ids = [i for i in ids if labels[i]["label"] in ("C", "D")]
    qc_pairs = []
    for base_k, q4_k, _ in pairs_cfg:
        for role_sfx in ("s2", "s3_strict", "s3_norm"):
            a_name = f"{role_sfx.split('_')[0]}_{base_k}" + (f"_{role_sfx.split('_')[1]}" if "_" in role_sfx else "")
            b_name = f"{role_sfx.split('_')[0]}_{q4_k}" + (f"_{role_sfx.split('_')[1]}" if "_" in role_sfx else "")
            pa, pb = preds_map[a_name], preds_map[b_name]
            agree = sum(1 for i in ids if pa[i] == pb[i])
            for tname, sel, fn in (
                ("detect_X", x_ids, lambda i, p: p[i] == "contradicts"),
                ("false_alarm_C_or_D", cd_ids, lambda i, p: p[i] == "contradicts"),
                ("strict_correct", ids, lambda i, p: p[i] == exp[labels[i]["label"]]),
            ):
                ya = {i: fn(i, pa) for i in sel}
                yb = {i: fn(i, pb) for i in sel}
                ao = sum(1 for i in sel if ya[i] and not yb[i])
                bo = sum(1 for i in sel if yb[i] and not ya[i])
                dci = cb_mod.cluster_ci(_per_doc_pairs(sel, docof, docs, didx, lambda i: int(ya[i]) - int(yb[i])), samples)
                qc_pairs.append({
                    "a": a_name, "b": b_name, "role": role_sfx, "test": tname,
                    "n": len(sel), "agree_all_410": agree,
                    "a_only": ao, "b_only": bo,
                    "p": cb_mod.mcnemar_exact(ao, bo),
                    "diff_a_minus_b": round(dci[0], 4),
                    "diff_cluster_ci": [round(dci[1], 4), round(dci[2], 4)],
                })

    out = {"split": split, "n": len(items), "cluster": metrics["cluster"], "systems": metrics["systems"], "quant_pairs": qc_pairs}
    out_json = os.path.join(SCALING_DIR, "results_quant_control.json")
    out_md = os.path.join(SCALING_DIR, "results_quant_control.md")
    with open(out_json, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)

    f_cl = lambda blk: f"{blk['k']}/{blk['n']} = {100*blk['rate']:.1f}% [{100*blk['cluster_ci'][0]:.1f}; {100*blk['cluster_ci'][1]:.1f}]"
    md = [
        "# Paired Quantization Control (`Q8_0` vs `Q4_K_M` on `Qwen3-4B` and `Qwen3-8B`, TEST n=410)",
        "",
        "| System | Quant | Role | Recall X | FAR C | FA D | Strict Acc | Parse Fail | Med Lat (s) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for sname, ent in out["systems"].items():
        m, d = ent["meta"], ent["diagnostics"]
        pf = f"{100*d['parse_failure_rate']:.1f}%" if d.get("parse_failure_rate") is not None else "-"
        lt = f"{d['median_latency_s']:.2f}" if d.get("median_latency_s") is not None else "-"
        md.append(
            f"| {sname} | {m.get('quant')} | {m.get('role')} | {f_cl(ent['recall_X'])} | "
            f"{f_cl(ent['far_C'])} | {f_cl(ent['fa_D'])} | {f_cl(ent['strict_correct'])} | {pf} | {lt} |"
        )
    md += ["", "## Paired Q8_0 vs Q4_K_M Comparisons", "",
           "| A (Q8_0) | B (Q4_K_M) | Test | n | Agree/410 | A only | B only | Diff | Exact p |", "|---|---|---|---|---|---|---|---|---|"]
    for t in qc_pairs:
        md.append(f"| {t['a']} | {t['b']} | {t['test']} | {t['n']} | {t['agree_all_410']}/{len(items)} | {t['a_only']} | {t['b_only']} | {100*t['diff_a_minus_b']:+.1f} pp | {t['p']:.4g} |")
    with open(out_md, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(md) + "\n")
    print(f"Wrote {out_json} and {out_md}")
    return 0


# ------------------------------------------------------------------ self-test
def run_self_test():
    # 1. FROZEN.json: реальная проверка + проверка отказа при порче SHA-256
    exp = verify_frozen_prompts()
    assert len(exp) == 4
    tmp = tempfile.mkdtemp(prefix="scl_st_", dir=os.environ.get("TMP") or tempfile.gettempdir())
    try:
        bad_frozen = os.path.join(tmp, "FROZEN.json")
        with open(bad_frozen, "w", encoding="utf-8") as fh:
            json.dump({"prompts": dict(exp, s2_judge_system_txt="0" * 64, **{"s2_judge_system.txt": "0" * 64})}, fh)
        caught = False
        try:
            verify_frozen_prompts(PROMPTS_DIR, bad_frozen)
        except SystemExit:
            caught = True
        assert caught, "FROZEN.json tamper must raise SystemExit"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    # 2. parse_json_clean с <think>...</think> и незакрытым <think>
    p1 = parse_json_clean('<think>шаг 1\nшаг 2</think>\n```json\n{"verdict": "contradicts"}\n```')
    assert p1 == {"verdict": "contradicts"}
    p2 = parse_json_clean('{"verdict": "consistent"}')
    assert p2 == {"verdict": "consistent"}
    p3 = parse_json_clean('<think>обрыв без закрытия')
    assert p3 is None
    v2, pf2 = extract_s2_verdict('<think>ok</think>{"verdict": "abstain"}')
    assert v2 == "abstain" and not pf2

    # 3. build_server_cmd для обычной и VL-модели
    cmd_txt = build_server_cmd("m.gguf", 18080, "qwen3-4b")
    assert "--no-mmproj" not in cmd_txt and "--reasoning" in cmd_txt and "32768" in cmd_txt
    assert "--device" in cmd_txt and "CUDA0" in cmd_txt and "-np" in cmd_txt
    cmd_vl = build_server_cmd("Qwen3VL-8B.gguf", 18080, "qwen3-vl-8b")
    assert "--no-mmproj" in cmd_vl

    # 4. compute_scaling_metrics: far_answered_C, cluster_ci, mcnemar, holm
    labels, slots = {}, {}
    docs = ["d1", "d2", "d3", "d4"]
    p_hyb, p_s2 = {}, {}
    for idx in range(24):
        iid = f"dev_{idx:04d}"
        lbl = "X" if idx < 8 else ("C" if idx < 16 else "D")
        labels[iid] = {"item_id": iid, "split": "dev", "label": lbl}
        slots[iid] = {"item_id": iid, "split": "dev", "doc_id": docs[idx % 4]}
        p_hyb[iid] = "contradicts" if lbl == "X" else ("abstain" if idx in (8, 9) else "consistent")
        p_s2[iid] = "contradicts" if (lbl == "X" or idx in (10, 11)) else ("consistent" if lbl == "C" else "abstain")
    p_s2["dev_0000"] = "consistent"  # 7/8 X, 2/8 C (8/8 answered C -> FAR_answered = 0.25)

    res = compute_scaling_metrics(
        {"hybrid": p_hyb, "s2_qwen3-4b": p_s2, "s3_qwen3-4b": p_hyb},
        labels, slots, "dev",
        meta_by_sys={
            "hybrid": {"family": "qwen3-vl", "params_b": "8"},
            "s2_qwen3-4b": {"family": "qwen3", "params_b": "4"},
            "s3_qwen3-4b": {"family": "qwen3", "params_b": "4"},
        },
    )
    s2_ent = res["systems"]["s2_qwen3-4b"]
    assert s2_ent["recall_X"]["k"] == 7 and s2_ent["recall_X"]["n"] == 8
    assert s2_ent["answered_C"] == 8 and s2_ent["far_answered_C"]["rate"] == 0.25
    assert res["systems"]["hybrid"]["answered_C"] == 6 and res["systems"]["hybrid"]["far_answered_C"]["k"] == 0
    assert any("p_holm_qwen3" in t for t in res["pairs"]) and any("p_holm_all" in t for t in res["pairs"])

    print("SELF-TEST PASS: FROZEN gate=OK, think-strip=OK, server-cmd=OK, scaling-metrics+Holm=OK")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    sub = ap.add_subparsers(dest="cmd")

    rn = sub.add_parser("run")
    rn.add_argument("--model", required=True, help="model_key из models.csv или all")
    rn.add_argument("--role", required=True, choices=["s2", "s3", "both"])
    rn.add_argument("--split", required=True, choices=["dev", "test"])
    rn.add_argument("--port", type=int, default=18080)
    rn.add_argument("--limit", type=int, default=None)
    rn.add_argument("--no-server", action="store_true")
    rn.add_argument("--use-frozen-preds", action="store_true")

    sm = sub.add_parser("summarize")
    sm.add_argument("--split", required=True, choices=["dev", "test"])

    qc = sub.add_parser("quant-control")
    qc.add_argument("--port", type=int, default=18080)
    qc.add_argument("--limit", type=int, default=None)
    qc.add_argument("--score-only", action="store_true")

    args = ap.parse_args()
    if args.self_test:
        return run_self_test()
    if args.cmd == "run":
        return cmd_run(args)
    if args.cmd == "summarize":
        return cmd_summarize(args)
    if args.cmd == "quant-control":
        return cmd_quant_control(args)
    ap.print_help()
    return 1


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "_serve-cuda":
        sys.exit(_serve_cuda_entry(sys.argv[2:]))
    sys.exit(main())
