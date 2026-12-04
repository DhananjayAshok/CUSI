"""
wm_frames_scout: oracle_frames_scout (cusi.world_action.oracle_frames) with the emulator replaced by a tree world model
(cusi.world_model): the same decision logic, every exact peek / snapshot replaced by the model's prediction from the
executor's own screens. The model reads no env state: only the screens the executor sees, the env's action parser and
its description for the prompts (as wm_preview_image).

  - no change: each of the seven buttons is predicted from [the previous screen, the current screen]; a button
    changes the screen when its prediction is farther than the calibrated `change` threshold from the current
    screen's embedding (1 - cos; cusi.world_model.calibrate, fit on the model's own tree val). A proposal of a button
    that changes nothing is rejected without a check call, the feedback naming the buttons that do change it; with no
    button predicted to change, the proposal is kept (as oracle_frames with no reference).
  - check: the proposal's predicted screen (decoded by the fine-tuned SigLIP's decoder) is shown as image 2, with
    wm_preview_image's prompt (an approximate, blurred guess).
  - scout: at a leg's first decision and every SCOUT_EVERY decisions after it, a breadth-first search over direction
    presses in the model's embedding space (its own predictions fed back), at most SCOUT_MAX_STATES states and
    SCOUT_MAX_DEPTH presses. A direction press past the `transition` threshold is a new area, an A press past the
    `interact` threshold an interaction; a state closer than half the change threshold to a seen one is not expanded
    again; destinations closer than the change threshold are one. The selector sees the decoded predictions, told
    they are guesses, and its pick's presses are executed (real presses in the real game).

Spec: wm_frames_scout:<tree world model name or directory> (storage/world_model/<env>/<name>).
"""
import os
import time
from typing import Callable, Optional
import numpy as np
import torch
from PIL import Image
from cusi.envs.action_vocab import GAMEBOY_BUTTONS
from cusi.state.canvas import _as_array, frame_for_embedding
from cusi.world_action.base import Plan
from cusi.world_action.oracle_frames import (DIRECTIONS, SCOUT_CANDIDATES, SCOUT_MAX_DEPTH, SCOUT_MAX_STATES,
                                             OracleFramesScoutModel)
from cusi.world_action.wm_preview import WMPreviewImageModel

WM_SCOUT_SELECT = """
Task step: [TASK]
You are helping a player of [ENV]. The player has not moved yet.

Image 1 is the screen NOW. A learned world model imagined walking around from here and predicted the places below.
Each later image is the model's predicted screen after one walk: an approximate, blurred guess, not an exact preview.
Judge what each shows, allowing for missing detail:
[CANDIDATES]

The player's own reasoning for its next move: [REASONING]

Which one walk, taken now, best accomplishes the task step or brings the player clearly closer to it? Answer none if
no walk does (for example the task step needs something other than walking, or every prediction leads away from it).

Respond in exactly this format:
Choice: <the walk's number, or none>
Reason: <one sentence>
[STOP]"""


class WMFramesScoutModel(OracleFramesScoutModel, WMPreviewImageModel):
    name = "wm_frames_scout"

    @classmethod
    def load(cls, *, directory: str, device: str, parameters: dict) -> "WMFramesScoutModel":
        from cusi.world_model.calibrate import read_calibration
        model = super().load(directory=directory, device=device, parameters=parameters)
        model.calibration = read_calibration(wm_dir=model.directory)
        model.thresholds = {k: model.calibration[k]["threshold"] for k in ("change", "transition", "interact")}
        model.wm_dir, model.directory = model.directory, None    # eval workers get the spec, not a wm_preview dir
        model.spec = f"{cls.name}:{model.wm_dir}"
        return model

    def summary(self) -> dict:
        return {**super().summary(), "directory": self.spec, "wm_dir": self.wm_dir, "thresholds": self.thresholds}

    # ------------------------------------------------------------ the model

    def _inputs(self, *, kinds: list) -> tuple:
        from cusi.world_model.actions import NO_BOX
        types = torch.tensor([self.wm.type_index[k] for k in kinds], device=self.device)
        return types, torch.tensor([NO_BOX] * len(kinds), dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def _step(self, *, e_prev: torch.Tensor, e_cur: torch.Tensor, kinds: list) -> torch.Tensor:
        """Predicted next embeddings (B, D) for a batch of (prev, cur) embeddings and button presses."""
        types, boxes = self._inputs(kinds=kinds)
        return self.wm(obs=torch.cat([e_prev, e_cur], dim=-1), types=types, boxes=boxes)

    @torch.no_grad()
    def _decode(self, *, emb: torch.Tensor) -> list:
        h, w = self._root_shape
        return [np.asarray(Image.fromarray(x).resize((w, h), Image.BILINEAR)) for x in self.decoder.decode(emb)]

    @torch.no_grad()
    def _embed_root(self) -> None:
        obs, info = self._now
        cur = _as_array(frame_for_embedding(obs=obs, info=info))
        prev = cur if self._prev_frame is None else _as_array(self._prev_frame)
        emb = self.embedder.embed(frames=[prev, cur]).to(self.device)
        self._root, self._root_shape = (emb[0:1], emb[1:2]), cur.shape[:2]

    @staticmethod
    def _distance(*, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return 1 - (a * b).sum(-1)

    # ------------------------------------------------------------ oracle_frames, predicted

    def _reference(self) -> None:
        e_prev, e_cur = self._root
        buttons = list(GAMEBOY_BUTTONS)
        pred = self._step(e_prev=e_prev.expand(len(buttons), -1), e_cur=e_cur.expand(len(buttons), -1), kinds=buttons)
        dist = self._distance(a=pred, b=e_cur).cpu().numpy()
        self._button_distance = dict(zip(buttons, dist.round(4).tolist()))
        self._moving = [b for b, d in zip(buttons, dist) if d > self.thresholds["change"]]

    def _preview(self, *, action: str) -> dict:
        preview = WMPreviewImageModel._preview(self, action=action)
        if "failed" not in preview:
            preview["env_changed"] = None
            preview["changed"] = preview["wm_type"] in self._moving
            preview["wm_distance"] = self._button_distance.get(preview["wm_type"])
        return preview

    # ------------------------------------------------------------ the scout, predicted

    @torch.no_grad()
    def _scout(self) -> list:
        t0 = time.time()
        e_prev, e_cur = self._root
        th = self.thresholds
        seen = e_cur.clone()
        frontier = [([], e_prev, e_cur)]
        found = []
        while frontier and len(seen) < SCOUT_MAX_STATES:
            batch, kinds, owners = [], [], []
            for i, (presses, p, c) in enumerate(frontier):
                for k in ("A",) + DIRECTIONS:
                    batch.append((p, c))
                    kinds.append(k)
                    owners.append(i)
            pred = self._step(e_prev=torch.cat([p for p, _ in batch]), e_cur=torch.cat([c for _, c in batch]),
                              kinds=kinds)
            here = torch.cat([c for _, c in batch])
            dist = self._distance(a=pred, b=here).cpu().numpy()
            nxt = []
            for j, (k, i) in enumerate(zip(kinds, owners)):
                presses, _p, c = frontier[i]
                e = pred[j:j + 1]
                if k == "A":
                    if th["interact"] is not None and dist[j] > th["interact"]:
                        found.append((presses + ["A"], "interact", e))
                    continue
                if float(self._distance(a=seen, b=e).min()) < th["change"] / 2:
                    continue
                if len(seen) >= SCOUT_MAX_STATES:
                    break
                seen = torch.cat([seen, e])
                if th["transition"] is not None and dist[j] > th["transition"]:
                    found.append((presses + [k], "transition", e))
                elif len(presses) + 1 < SCOUT_MAX_DEPTH:
                    nxt.append((presses + [k], c, e))
            frontier = nxt
        self._scout_stats = {"states": len(seen), "seconds": round(time.time() - t0, 2), "found": len(found)}
        out = []
        for presses, kind, e in sorted(found, key=lambda x: len(x[0])):
            if any(k == kind and float(self._distance(a=f, b=e)) < th["change"] for _p, k, f in out):
                continue
            out.append((presses, kind, e))
        out = out[:SCOUT_CANDIDATES]
        if not out:
            return []
        frames = self._decode(emb=torch.cat([e for _p, _k, e in out]))
        return [(p, k, f) for (p, k, _e), f in zip(out, frames)]

    def _select(self, *, call: Callable, obs: dict, reasoning: Optional[str], candidates: list) -> Optional[int]:
        from cusi.world_action.oracle_preview import _field, _rgb
        lines = []
        for i, (presses, kind, _f) in enumerate(candidates):
            walk = len(presses) - (kind == "interact")
            what = ("then pressing A there (the predicted screen after A)" if kind == "interact" else
                    "which the model predicts leads into a new area (the predicted screen on arrival)")
            lines.append(f"Walk {i + 1} (image {i + 2}): {walk} steps, {what}.")
        prompt = (WM_SCOUT_SELECT.replace("[TASK]", self.task).replace("[ENV]", self._env.env_description)
                  .replace("[CANDIDATES]", "\n".join(lines)).replace("[REASONING]", (reasoning or "(none)")[:1000]))
        response = call(tag="scout_select", prompt=prompt,
                        images=[_rgb(obs["frame"])] + [_rgb(f) for _p, _k, f in candidates], max_new_tokens=200)
        choice = (_field(name="Choice", text=response) or "").strip().lower()
        digits = "".join(ch for ch in choice.split()[0] if ch.isdigit()) if choice else ""
        if not digits or not 1 <= int(digits) <= len(candidates):
            return None
        return int(digits) - 1

    # ------------------------------------------------------------ the contract

    def plan(self, *, obs: dict, info: dict, error: Optional[str], call: Callable,
             policy: Optional[Callable] = None) -> Plan:
        self._now, self._button_distance = (obs, info), None
        self._embed_root()
        plan = OracleFramesScoutModel.plan(self, obs=obs, info=info, error=error, call=call, policy=policy)
        plan.record["wm_buttons"] = self._button_distance
        return plan
