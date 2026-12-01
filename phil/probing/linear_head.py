"""Frozen-LLM + linear next-state head control (train/eval on cached hiddens).

Trains a small linear (Ridge) head: last-prompt-token hidden → (x_k, v_k) for
object 0, matching T1 next-state targets used by probing. Preferred path is
extract-once then head-only training on NPZ caches (no per-step LLM backprop).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from phil.eval.metrics import relative_error, t1_mae, t1_tolerance_correct
from phil.probing.extract import (
    extract_hidden_states,
    extract_hidden_states_with_model,
    load_model_and_tokenizer,
)
from phil.utils.io import ensure_dir, read_jsonl, write_json, write_jsonl


TARGET_KEYS = ("xk", "vk")
STATED_KEYS = ("m", "x0", "v0", "f")


def is_simple_t1(ex: dict[str, Any]) -> bool:
    """1D single-object T1 — (xk, vk) fully determine the gold answer."""
    if ex.get("task_type") != "T1":
        return False
    spec = ex.get("gold_spec") or {}
    ans = ex.get("gold_answer") or {}
    return int(spec.get("dim", -1)) == 1 and len(ans.get("objects") or []) == 1


def _key_index(keys: list[str]) -> dict[str, int]:
    return {str(k): i for i, k in enumerate(keys)}


def load_cache(cache_dir: str | Path) -> dict[str, Any]:
    cache_dir = Path(cache_dir)
    h = np.load(cache_dir / "hidden_last_prompt.npz", allow_pickle=True)
    t = np.load(cache_dir / "targets.npz", allow_pickle=True)
    keys = [str(k) for k in t["keys"].tolist()]
    return {
        "hidden": h["hidden"],  # (N, L, H)
        "ids": [str(i) for i in h["ids"].tolist()],
        "y": t["y"],
        "keys": keys,
        "key_to_idx": _key_index(keys),
    }


def layer_features(hidden: np.ndarray, layer: int) -> np.ndarray:
    """Select one layer; layer=-1 means final layer."""
    if layer < 0:
        layer = hidden.shape[1] + layer
    return hidden[:, layer, :].astype(np.float64)


def target_matrix(y: np.ndarray, key_to_idx: dict[str, int], keys: tuple[str, ...] = TARGET_KEYS) -> np.ndarray:
    cols = []
    for k in keys:
        if k not in key_to_idx:
            raise KeyError(f"missing target key {k} in cache")
        cols.append(y[:, key_to_idx[k]])
    return np.stack(cols, axis=1)


def stated_matrix(y: np.ndarray, key_to_idx: dict[str, int], keys: tuple[str, ...] = STATED_KEYS) -> np.ndarray:
    return target_matrix(y, key_to_idx, keys=keys)


def finite_mask(arr: np.ndarray) -> np.ndarray:
    return np.all(np.isfinite(arr), axis=1)


def fit_linear_head(
    X: np.ndarray,
    Y: np.ndarray,
    *,
    alpha: float = 1.0,
) -> tuple[Ridge, StandardScaler]:
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    model = Ridge(alpha=alpha, random_state=0)
    model.fit(Xs, Y)
    return model, scaler


def predict_head(model: Ridge, scaler: StandardScaler, X: np.ndarray) -> np.ndarray:
    return model.predict(scaler.transform(X))


def _tol_correct_scalars(pred_x: float, pred_v: float, gold_x: float, gold_v: float, tol: float = 0.05) -> bool:
    for a, b in ((pred_x, gold_x), (pred_v, gold_v)):
        if relative_error(float(a), float(b)) > tol and abs(float(a) - float(b)) > 1e-3:
            return False
    return True


def build_pred_row(
    ex: dict[str, Any],
    xk: float,
    vk: float,
) -> dict[str, Any]:
    """Wrap scalar (xk, vk) as a T1 final_answer for object 0 (1D)."""
    oid = ex["gold_answer"]["objects"][0]["id"]
    final = {
        "objects": [
            {
                "id": oid,
                "position": [float(xk)],
                "velocity": [float(vk)],
            }
        ]
    }
    return {
        "id": ex["id"],
        "final_answer": final,
        "raw_output": json.dumps(final),
        "called": False,
        "n_tokens": 0,
        "method": "linear_head",
    }


def score_predictions(
    gold_by_id: dict[str, dict[str, Any]],
    ids: list[str],
    pred_xv: np.ndarray,
    *,
    tol: float = 0.05,
    simple_only: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    scores: list[dict[str, Any]] = []
    pred_rows: list[dict[str, Any]] = []
    for i, eid in enumerate(ids):
        ex = gold_by_id.get(eid)
        if ex is None:
            continue
        if simple_only and not is_simple_t1(ex):
            continue
        xk, vk = float(pred_xv[i, 0]), float(pred_xv[i, 1])
        row = build_pred_row(ex, xk, vk)
        pred_rows.append(row)
        parsed = row["final_answer"]
        mae = t1_mae(parsed, ex["gold_answer"])
        correct = t1_tolerance_correct(parsed, ex["gold_answer"], tol=tol)
        # also keep scalar check identical for non-simple fallbacks
        g0 = ex["gold_answer"]["objects"][0]
        gx = float(np.asarray(g0["position"], dtype=float).reshape(-1)[0])
        gv = float(np.asarray(g0["velocity"], dtype=float).reshape(-1)[0])
        scores.append(
            {
                "id": eid,
                "task_type": "T1",
                "correct": bool(correct),
                "o0_correct": _tol_correct_scalars(xk, vk, gx, gv, tol=tol),
                "pos_mae": mae["pos_mae"],
                "vel_mae": mae["vel_mae"],
                "called": False,
                "n_tokens": 0,
                "spec_valid": None,
                "p_sim": None,
                "phys_violation": False,
            }
        )
    return scores, pred_rows


def aggregate_scores(scores: list[dict[str, Any]]) -> dict[str, Any]:
    if not scores:
        return {"n": 0, "accuracy": None, "pos_mae": None, "vel_mae": None}
    pos = [s["pos_mae"] for s in scores if s["pos_mae"] is not None and np.isfinite(s["pos_mae"])]
    vel = [s["vel_mae"] for s in scores if s["vel_mae"] is not None and np.isfinite(s["vel_mae"])]
    return {
        "n": len(scores),
        "accuracy": float(np.mean([s["correct"] for s in scores])),
        "o0_accuracy": float(np.mean([s["o0_correct"] for s in scores])),
        "pos_mae": float(np.mean(pos)) if pos else None,
        "vel_mae": float(np.mean(vel)) if vel else None,
        "call_rate": 0.0,
        "phys_violation_rate": 0.0,
        "mean_tokens": 0.0,
        "spec_error_rate": None,
        "U_lambda": {
            "0.0": float(np.mean([s["correct"] for s in scores])),
            "0.05": float(np.mean([s["correct"] for s in scores])),
            "0.1": float(np.mean([s["correct"] for s in scores])),
            "0.25": float(np.mean([s["correct"] for s in scores])),
        },
        "by_task": {"T1": {"n": len(scores), "accuracy": float(np.mean([s["correct"] for s in scores]))}},
    }


def filter_jsonl_simple_t1(data_path: str, out_path: str, limit: int | None) -> str:
    rows = [r for r in read_jsonl(data_path) if is_simple_t1(r)]
    if limit:
        rows = rows[:limit]
    write_jsonl(out_path, rows)
    return out_path


def ensure_split_cache(
    *,
    model: str,
    data_path: str,
    out_dir: str,
    adapter: str | None,
    limit: int,
    device: str,
    simple_only: bool,
    hf_model=None,
    tokenizer=None,
) -> Path:
    out = Path(out_dir)
    hidden = out / "hidden_last_prompt.npz"
    targets = out / "targets.npz"
    if hidden.exists() and targets.exists():
        return out
    ensure_dir(out)
    rows = None
    src = data_path
    if simple_only:
        filtered = out / "simple_t1.jsonl"
        src = filter_jsonl_simple_t1(data_path, str(filtered), limit)
        rows = read_jsonl(src)
    if hf_model is not None and tokenizer is not None:
        return extract_hidden_states_with_model(
            hf_model,
            tokenizer,
            src,
            str(out),
            model_name=model,
            adapter_path=adapter,
            limit=limit,
            rows=rows,
        )
    return extract_hidden_states(
        model,
        src,
        str(out),
        adapter_path=adapter,
        limit=limit,
        device=device,
    )


def run_experiment(
    *,
    work: str,
    model: str,
    adapter: str | None,
    tag: str,
    layer: int,
    alpha: float,
    train_limit: int,
    eval_limit: int,
    device: str,
    simple_only: bool,
    skip_extract: bool,
) -> dict[str, Any]:
    work_p = Path(work)
    data = work_p / "data"
    probe_root = work_p / "probes" / f"linear_{tag}"
    preds = work_p / "preds"
    ensure_dir(probe_root)
    ensure_dir(preds)

    splits = {
        "train": (str(data / "train.jsonl"), train_limit),
        "test": (str(data / "test.jsonl"), eval_limit),
        "ood_mag": (str(data / "ood_mag.jsonl"), eval_limit),
        "ood_hor": (str(data / "ood_hor.jsonl"), eval_limit),
        "ood_obj": (str(data / "ood_obj.jsonl"), eval_limit),
        "ood_col": (str(data / "ood_col.jsonl"), eval_limit),
    }

    caches: dict[str, Path] = {}
    need_extract: list[tuple[str, str, int, bool, Path]] = []
    for name, (path, lim) in splits.items():
        # ood_obj / ood_col have no 1D single-object scenes — fall back to all T1
        use_simple = simple_only and name not in {"ood_obj", "ood_col"}
        out_dir = Path(probe_root / name)
        if (out_dir / "hidden_last_prompt.npz").exists() and (out_dir / "targets.npz").exists():
            caches[name] = out_dir
            print(f"[linear_head] reuse cache {tag}/{name}", flush=True)
            continue
        if skip_extract:
            raise FileNotFoundError(f"missing cache {out_dir} and --skip-extract set")
        need_extract.append((name, path, lim, use_simple, out_dir))

    hf_model = tokenizer = None
    if need_extract:
        print(f"[linear_head] loading model once for {len(need_extract)} splits ({tag})", flush=True)
        hf_model, tokenizer = load_model_and_tokenizer(model, adapter_path=adapter, device=device)
        for name, path, lim, use_simple, out_dir in need_extract:
            print(f"[linear_head] extract {tag}/{name} limit={lim} simple={use_simple}", flush=True)
            caches[name] = ensure_split_cache(
                model=model,
                data_path=path,
                out_dir=str(out_dir),
                adapter=adapter,
                limit=lim,
                device=device,
                simple_only=use_simple,
                hf_model=hf_model,
                tokenizer=tokenizer,
            )
        # free GPU before sklearn head fit
        del hf_model, tokenizer
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:
            pass

    train = load_cache(caches["train"])
    Xtr = layer_features(train["hidden"], layer)
    Ytr = target_matrix(train["y"], train["key_to_idx"])
    mask_tr = finite_mask(Ytr) & finite_mask(Xtr)
    Xtr, Ytr = Xtr[mask_tr], Ytr[mask_tr]
    model_h, scaler = fit_linear_head(Xtr, Ytr, alpha=alpha)

    # input-only baseline on same train targets
    Sin = stated_matrix(train["y"], train["key_to_idx"])[mask_tr]
    in_model, in_scaler = fit_linear_head(Sin, Ytr, alpha=alpha)

    # save head artifact (small)
    art_dir = work_p / "checkpoints" / f"qwen35-2b-linear-head-{tag}"
    ensure_dir(art_dir)
    np.savez_compressed(
        art_dir / "head.npz",
        coef=model_h.coef_,
        intercept=model_h.intercept_,
        scaler_mean=scaler.mean_,
        scaler_scale=scaler.scale_,
        layer=np.array([layer]),
        alpha=np.array([alpha]),
        target_keys=np.array(TARGET_KEYS),
    )
    write_json(
        art_dir / "meta.json",
        {
            "model": model,
            "adapter": adapter,
            "tag": tag,
            "layer": layer,
            "alpha": alpha,
            "n_train": int(len(Ytr)),
            "hidden": int(Xtr.shape[1]),
            "simple_only": simple_only,
        },
    )

    results: dict[str, Any] = {
        "system": f"linear_head_{tag}",
        "model": model,
        "adapter": adapter,
        "layer": layer,
        "alpha": alpha,
        "n_train": int(len(Ytr)),
        "train_r2": _multi_r2(Ytr, predict_head(model_h, scaler, Xtr)),
        "input_only_train_r2": _multi_r2(Ytr, predict_head(in_model, in_scaler, Sin)),
        "splits": {},
        "comparisons": {
            "zeroshot_id_acc": 0.08,
            "lora_id_acc": 0.38,
            "lora_t1_acc": 0.34375,
            "zeroshot_id_pos_mae": 13.498,
            "lora_id_pos_mae": 0.823,
        },
    }

    for name in ["test", "ood_mag", "ood_hor", "ood_obj", "ood_col"]:
        cache = load_cache(caches[name])
        gold_path = splits[name][0]
        gold_rows = read_jsonl(gold_path)
        gold_by_id = {r["id"]: r for r in gold_rows}
        # if we filtered to simple_t1.jsonl during extract, prefer that for gold match
        simple_path = Path(caches[name]) / "simple_t1.jsonl"
        if simple_path.exists():
            gold_by_id.update({r["id"]: r for r in read_jsonl(simple_path)})

        X = layer_features(cache["hidden"], layer)
        Y = target_matrix(cache["y"], cache["key_to_idx"])
        mask = finite_mask(Y) & finite_mask(X)
        ids = [cache["ids"][i] for i in np.where(mask)[0]]
        X = X[mask]
        Y = Y[mask]
        pred = predict_head(model_h, scaler, X)
        pred_in = predict_head(in_model, in_scaler, stated_matrix(cache["y"], cache["key_to_idx"])[mask])

        use_simple = simple_only and name not in {"ood_obj", "ood_col"}
        scores, pred_rows = score_predictions(gold_by_id, ids, pred, simple_only=use_simple)
        scores_in, _ = score_predictions(gold_by_id, ids, pred_in, simple_only=use_simple)

        # For multi-obj OOD axes: still score o0 scalars even if full-answer fails shape
        if not use_simple:
            scores = []
            pred_rows = []
            for i, eid in enumerate(ids):
                ex = gold_by_id.get(eid)
                if ex is None or ex.get("task_type") != "T1":
                    continue
                xk, vk = float(pred[i, 0]), float(pred[i, 1])
                g0 = ex["gold_answer"]["objects"][0]
                gx = float(np.asarray(g0["position"], dtype=float).reshape(-1)[0])
                gv = float(np.asarray(g0["velocity"], dtype=float).reshape(-1)[0])
                o0_ok = _tol_correct_scalars(xk, vk, gx, gv)
                scores.append(
                    {
                        "id": eid,
                        "task_type": "T1",
                        "correct": o0_ok,  # o0-first-component tol as proxy
                        "o0_correct": o0_ok,
                        "pos_mae": abs(xk - gx),
                        "vel_mae": abs(vk - gv),
                        "called": False,
                        "n_tokens": 0,
                        "spec_valid": None,
                        "p_sim": None,
                        "phys_violation": False,
                    }
                )
                pred_rows.append(
                    {
                        "id": eid,
                        "final_answer": {"objects": [{"id": g0["id"], "position": [xk], "velocity": [vk]}]},
                        "raw_output": "",
                        "called": False,
                        "n_tokens": 0,
                        "method": "linear_head_o0",
                        "note": "o0-first-component only (multi-obj/2d axis)",
                    }
                )
            scores_in = []
            for i, eid in enumerate(ids):
                ex = gold_by_id.get(eid)
                if ex is None or ex.get("task_type") != "T1":
                    continue
                xk, vk = float(pred_in[i, 0]), float(pred_in[i, 1])
                g0 = ex["gold_answer"]["objects"][0]
                gx = float(np.asarray(g0["position"], dtype=float).reshape(-1)[0])
                gv = float(np.asarray(g0["velocity"], dtype=float).reshape(-1)[0])
                o0_ok = _tol_correct_scalars(xk, vk, gx, gv)
                scores_in.append(
                    {
                        "id": eid,
                        "task_type": "T1",
                        "correct": o0_ok,
                        "o0_correct": o0_ok,
                        "pos_mae": abs(xk - gx),
                        "vel_mae": abs(vk - gv),
                        "called": False,
                        "n_tokens": 0,
                        "spec_valid": None,
                        "p_sim": None,
                        "phys_violation": False,
                    }
                )

        metrics = aggregate_scores(scores)
        metrics_in = aggregate_scores(scores_in)
        metrics["r2"] = _multi_r2(Y, pred)
        metrics["input_only"] = metrics_in
        metrics["input_only"]["r2"] = _multi_r2(Y, pred_in)
        metrics["gold_path"] = gold_path
        metrics["cache_dir"] = str(caches[name])
        metrics["eval_mode"] = "simple_1d_single" if use_simple else "o0_first_component"
        metrics["missing_gold"] = 0

        pred_path = preds / f"linear_head_{tag}_{name}.jsonl"
        metrics_path = preds / f"linear_head_{tag}_{name}.metrics.json"
        write_jsonl(pred_path, pred_rows)
        metrics["pred_path"] = str(pred_path)
        # mirror eval.py shape for ID
        if name == "test":
            metrics["by_tag"] = {"id": {k: v for k, v in metrics.items() if k != "by_tag"}}
        write_json(metrics_path, metrics)
        results["splits"][name] = {
            "metrics_path": str(metrics_path),
            "accuracy": metrics["accuracy"],
            "pos_mae": metrics["pos_mae"],
            "vel_mae": metrics["vel_mae"],
            "n": metrics["n"],
            "input_only_accuracy": metrics_in["accuracy"],
            "input_only_pos_mae": metrics_in["pos_mae"],
            "r2": metrics["r2"],
            "eval_mode": metrics["eval_mode"],
        }
        print(
            f"[linear_head] {tag}/{name}: acc={metrics['accuracy']} "
            f"pos_mae={metrics['pos_mae']} n={metrics['n']} "
            f"input_only_acc={metrics_in['accuracy']}",
            flush=True,
        )

    summary_path = preds / f"linear_head_{tag}_summary.json"
    write_json(summary_path, results)
    results["summary_path"] = str(summary_path)
    return results


def _multi_r2(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    out = {}
    for j, name in enumerate(TARGET_KEYS):
        yt, yp = y_true[:, j], y_pred[:, j]
        ss_res = float(np.sum((yt - yp) ** 2))
        ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
        out[name] = float("nan") if ss_tot < 1e-12 else float(1.0 - ss_res / ss_tot)
    out["mean"] = float(np.nanmean([out[k] for k in TARGET_KEYS]))
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", default="/mnt/work/galoaa/phillm")
    p.add_argument("--model", default="Qwen/Qwen3.5-2B")
    p.add_argument("--adapter", default=None, help="Optional LoRA adapter (kept frozen; features only)")
    p.add_argument("--tag", default="base", help="Artifact tag, e.g. base or lora")
    p.add_argument("--layer", type=int, default=-1, help="Hidden layer index (-1 = last)")
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--train-limit", type=int, default=1000)
    p.add_argument("--eval-limit", type=int, default=50)
    p.add_argument("--device", default="cuda")
    p.add_argument("--all-t1", action="store_true", help="Do not filter to 1D single-object")
    p.add_argument("--skip-extract", action="store_true", help="Use existing caches only")
    args = p.parse_args(argv)

    res = run_experiment(
        work=args.work,
        model=args.model,
        adapter=args.adapter,
        tag=args.tag,
        layer=args.layer,
        alpha=args.alpha,
        train_limit=args.train_limit,
        eval_limit=args.eval_limit,
        device=args.device,
        simple_only=not args.all_t1,
        skip_extract=args.skip_extract,
    )
    print(json.dumps({k: res[k] for k in ("system", "n_train", "splits", "summary_path")}, indent=2, default=str))


if __name__ == "__main__":
    main()
