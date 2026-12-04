"""
Thresholds for reading a tree world model's predictions as the scout's pixel events (cusi.world_action.wm_frames), fit
on the model's own tree val transitions (cusi.world_model.dataset; no test step is used).

The score of a prediction is its distance from the current screen, 1 - cos(predicted next embedding, current
embedding). On the real val frames each transition gets the labels the exact scout (cusi.world_action.oracle_frames)
reads from pixels: changed (the next screen is not pixel-identical), transition (a direction press whose
unexplained_change exceeds SCOUT_TRANSITION: a door, an exit, a room change) and interaction (an A press whose
unexplained_change exceeds SCOUT_INTERACT). Each threshold is a score cut on its label's rows (all rows for change,
direction presses for transition, A presses for interaction): best balanced accuracy for change, best F1 for the
rare transition and interaction (balanced accuracy there accepts so many false alarms that every breadth-first
fan-out finds a "door": a scroll's embedding moves far though its pixels are only shifted).

Output: <wm_dir>/wm_calibration.json (the thresholds, their balanced accuracy, label rates, n).
"""
import json
import os
from typing import Any, Optional
import numpy as np
import torch
from cusi.utils.log_handling import log_info
from cusi.world_model.dataset import read_dataset
from cusi.world_model.train import embed_screens, read_wm_meta

CALIBRATION_FILE = "wm_calibration.json"
DIRECTIONS = ("UP", "DOWN", "LEFT", "RIGHT")


def _best_cut(*, score: np.ndarray, label: np.ndarray, metric: str) -> dict:
    """The cut c (label predicted when score > c) with the best `metric` (balanced_accuracy or f1)."""
    if label.all() or not label.any():
        return {"threshold": None, "metric": metric, "positive_rate": float(label.mean()), "n": len(label)}
    best = {metric: -1.0}
    for c in np.unique(np.quantile(score, np.linspace(0.0005, 0.9995, 1999))):
        pred = score > c
        recall, specificity = pred[label].mean(), (~pred[~label]).mean()
        precision = (pred & label).sum() / max(1, pred.sum())
        value = 0.5 * (recall + specificity) if metric == "balanced_accuracy" else \
            2 * precision * recall / max(1e-9, precision + recall)
        if value > best[metric]:
            best = {"threshold": float(c), metric: float(value), "precision": float(precision),
                    "recall": float(recall), "false_positive_rate": float(1 - specificity)}
    return {**best, "metric": metric, "positive_rate": float(label.mean()), "n": int(len(label))}


@torch.no_grad()
def calibrate(*, wm_dir: str, max_rows: int, batch_size: int, workers: int, seed: int,
              device: Optional[str] = None, parameters: dict[str, Any] = None) -> dict:
    from cusi.agents.frames import read_frame
    from cusi.state.encoders.siglip import SiglipEmbedder
    from cusi.world_action.oracle_frames import SCOUT_INTERACT, SCOUT_TRANSITION, unexplained_change
    from cusi.world_model.model import BoxActionWorldModel
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    meta = read_wm_meta(directory=wm_dir)
    rows = read_dataset(directory=meta["dataset_dir"])["val"]
    if len(rows) > max_rows:
        keep = np.random.default_rng(seed).choice(len(rows), size=max_rows, replace=False)
        rows = [rows[i] for i in sorted(keep)]
    paths = {}
    for r in rows:
        for k, h in zip(("prev2", "prev", "next"), r["hashes"]):
            paths.setdefault(h, r[k])
    hashes = sorted(paths)
    index = {h: i for i, h in enumerate(hashes)}
    embedder = SiglipEmbedder(env_name=meta["env"], model_name=meta["base_model"], load_path=meta["embedder_dir"],
                              device=device)
    emb = embed_screens(embedder=embedder, env_name=meta["env"], paths=[paths[h] for h in hashes],
                        batch_size=batch_size, workers=workers).to(device).float()
    del embedder
    wm = BoxActionWorldModel.load(directory=wm_dir, device=device).eval()
    h = torch.tensor([[index[x] for x in r["hashes"]] for r in rows], device=device)
    score = []
    for start in range(0, len(rows), 4096):
        hh = h[start:start + 4096]
        part = rows[start:start + 4096]
        pred = wm(obs=torch.cat([emb[hh[:, 0]], emb[hh[:, 1]]], dim=-1),
                  types=torch.tensor([wm.type_index[r["type"]] for r in part], device=device),
                  boxes=torch.tensor([r["box"] for r in part], dtype=torch.float32, device=device))
        score.append((1 - (pred * emb[hh[:, 1]]).sum(-1)).cpu().numpy())
    score = np.concatenate(score)
    frames = {}

    def raw(path):
        if path not in frames:
            frames[path] = np.asarray(read_frame(path=path))
        return frames[path]

    change = np.array([unexplained_change(before=raw(r["prev"]), after=raw(r["next"])) for r in rows])
    changed = np.array([r["hashes"][1] != r["hashes"][2] for r in rows])
    kinds = np.array([r["type"] for r in rows])
    is_dir, is_a = np.isin(kinds, DIRECTIONS), kinds == "A"
    out = {"wm_dir": wm_dir, "n_val_rows": len(rows), "score": "1 - cos(predicted next, current)",
           "change": _best_cut(score=score, label=changed, metric="balanced_accuracy"),
           "transition": _best_cut(score=score[is_dir], label=change[is_dir] > SCOUT_TRANSITION, metric="f1"),
           "interact": _best_cut(score=score[is_a], label=change[is_a] > SCOUT_INTERACT, metric="f1"),
           "score_quantiles": {str(q): float(np.quantile(score, q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)}}
    with open(os.path.join(wm_dir, CALIBRATION_FILE), "w") as f:
        json.dump(out, f, indent=1)
    log_info(f"world model calibration -> {wm_dir}: {json.dumps(out)}", parameters=parameters)
    return out


def read_calibration(*, wm_dir: str) -> dict:
    path = os.path.join(wm_dir, CALIBRATION_FILE)
    if not os.path.exists(path):
        raise FileNotFoundError(f"no {CALIBRATION_FILE} in {wm_dir}: run run_world_model.py calibrate first")
    with open(path) as f:
        return json.load(f)
