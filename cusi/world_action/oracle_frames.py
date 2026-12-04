"""
oracle_frames: an image-only oracle preview for GameBoy games (Pokemon Red, Link's Awakening). Like
oracle_preview_image, everything the model learns about an action's outcome comes from emulator frames: no RAM, no
screen parser (agent state, battle menus), no env refusal or env "changed" flag. Unlike it, the frames are used for
more than the check call:

  - no change: every button is peeked once per decision. The emulator is deterministic, so the buttons that do nothing
    all give the same next frame (tile animations included, which is why a diff against the current frame does not
    work: Link's Awakening's tiles animate every frame). The largest group of buttons with pixel-identical frames, if it
    has 2 to 6 buttons, is the no-op reference. An action whose preview matches it (cusi.envs.base.screen_changed) is
    rejected without a check call, and the feedback names the buttons that do change the screen. With no reference (no
    two buttons alike, or all seven alike, as while Red's text plays out) every preview counts as a change.
  - a re-proposed no-change action stays rejected (insisting overrides only a check verdict).

The rest (proposals, check rubric, feedback through the executor's own channel, at most MAX_PROPOSALS) is
oracle_preview's. A diagnostic model: it reads the emulator through peeks (attach_env), which no learned world model
may. Versions and results: plans/oracle_frames.md.
"""
from typing import Callable, Optional
import numpy as np
from cusi.envs.action_vocab import GAMEBOY_BUTTONS
from cusi.envs.base import screen_changed
from cusi.world_action.base import Plan
from cusi.world_action.oracle_preview import (FEEDBACK, MAX_PROPOSALS, OraclePreviewImageModel, _sentence, _short)


class OracleFramesModel(OraclePreviewImageModel):
    name = "oracle_frames"
    #: Whether a previewed change goes to the check call (oracle_frames_nocheck: every change is kept).
    use_check = True

    def begin(self, *, task: str, hint: Optional[str], obs: dict, info: dict) -> None:
        super().begin(task=task, hint=hint, obs=obs, info=info)
        self._ref = None

    def _reference(self) -> None:
        """Peek every button; self._ref = the no-op frame (or None), self._moving = the buttons that change the screen."""
        results = self._env.peek(actions=list(GAMEBOY_BUTTONS))
        frames = [np.asarray(r[4].get("raw_frame", r[0]["frame"])) for r in results]
        groups = []
        for i, f in enumerate(frames):
            for g in groups:
                if np.array_equal(frames[g[0]], f):
                    g.append(i)
                    break
            else:
                groups.append([i])
        big = max(groups, key=len)
        self._ref = frames[big[0]] if 2 <= len(big) < len(GAMEBOY_BUTTONS) else None
        self._moving = [b for b, f in zip(GAMEBOY_BUTTONS, frames) if self._pixel_changed(frame=f)]

    def _pixel_changed(self, *, frame) -> bool:
        if self._ref is None or frame is None or np.asarray(frame).shape != self._ref.shape:
            return True
        return screen_changed(before=self._ref, after=frame)

    def _preview(self, *, action: str) -> dict:
        preview = super()._preview(action=action)
        if "failed" not in preview:
            preview["env_changed"] = preview["changed"]      # recorded for analysis only, never used
            preview["changed"] = self._pixel_changed(frame=preview["frame"])
        return preview

    def plan(self, *, obs: dict, info: dict, error: Optional[str], call: Callable,
             policy: Optional[Callable] = None, first: Optional[dict] = None) -> Plan:
        """first: the executor's first proposal when a subclass already asked for it (oracle_frames_scout2)."""
        if policy is None:
            raise RuntimeError("oracle_frames needs the executor's policy (uses_policy)")
        if self._env is None:
            raise RuntimeError("oracle_frames: attach_env was not called")
        proposals, feedback = [], None
        self._reference()
        for k in range(MAX_PROPOSALS):
            out = first if k == 0 and first is not None else policy(feedback=feedback)
            d = out["decision"]
            p = {"action": d.action_text, "finish": d.finish, "invalid": d.invalid}
            proposals.append(p)
            record = {"model": self.name, "proposals": proposals, "owner": k,
                      "n_proposals": len(proposals), "base_action": proposals[0]["action"],
                      "reasoning": out.get("reasoning")}
            if d.invalid is not None:
                return Plan(invalid=d.invalid, error=d.error, record=record)
            if d.finish:
                return Plan(finish=True, answer=d.answer, finish_text=d.action_text, record=record)
            same = [q for q in proposals[:-1] if q["action"] == d.action_text]
            if any(q.get("verdict") for q in same):
                p["kept"] = "insisted"
                break
            if same:      # again an action that changes nothing: known, not previewed
                p.update({k: same[0].get(k) for k in ("valid", "changed", "outcome", "reason")}, kept=False,
                         repeated=True)
                if k == MAX_PROPOSALS - 1:
                    break
                feedback = FEEDBACK.format(action=_short(d.action_text), outcome=_sentence(p["outcome"]),
                                           reason=_sentence(p["reason"]))
                continue
            preview = self._preview(action=d.action_text)
            p["preview_seconds"] = preview["seconds"]
            if "failed" in preview:
                p.update(preview_failed=preview["failed"], kept="no preview")
                break
            # valid: recorded for episode_summary only (the decision never reads it)
            p.update(valid=preview["valid"], changed=preview["changed"], env_changed=preview["env_changed"])
            if not preview["changed"] and not self._moving:     # differs from the reference only within tolerance
                p["kept"] = "nothing changes"
                break
            if not preview["changed"]:
                p["moving"] = self._moving
                p.update(kept=False, outcome="Nothing on the screen changes.",
                         reason=f"it has no effect here. Buttons that would change the screen here: "
                                f"{', '.join(self._moving)}.")
            elif not self.use_check:
                p["kept"] = "changed"
                break
            else:
                check = self._check(call=call, obs=obs, info=info, action=d.action_text,
                                    reasoning=out.get("reasoning"), preview=preview)
                p.update(kept=check["good"], verdict=check["verdict"], outcome=check["outcome"],
                         reason=check["reason"])
            if p["kept"] or k == MAX_PROPOSALS - 1:
                break
            feedback = FEEDBACK.format(action=_short(d.action_text), outcome=_sentence(p["outcome"]),
                                       reason=_sentence(p["reason"]))
        record["revised"] = len(proposals) > 1
        record["diverged"] = proposals[-1]["action"] != proposals[0]["action"]
        return Plan(actions=[proposals[-1]["action"]], record=record)


class OracleFramesNoCheckModel(OracleFramesModel):
    """oracle_frames without the check call: only the pixel no-change rejection steers the executor."""
    name = "oracle_frames_nocheck"
    use_check = False


#: Scout search limits: distinct screens visited, presses deep, seconds per search; decisions between searches.
SCOUT_MAX_STATES = 150
SCOUT_MAX_DEPTH = 15
SCOUT_SECONDS = 25.0
SCOUT_EVERY = 8
#: Candidates shown to the selector (closest first).
SCOUT_CANDIDATES = 8
#: A press is a screen transition when this share of pixels differs under the best one-tile shift; an A press is an
#: interaction when more than SCOUT_INTERACT does (a text box, a menu: not a sword swing). Two destinations are one
#: when their screens differ by less than SCOUT_SAME (the same door reached along another path).
SCOUT_TRANSITION = 0.4
SCOUT_INTERACT = 0.15
SCOUT_SAME = 0.25
DIRECTIONS = ("UP", "DOWN", "LEFT", "RIGHT")
SCOUT_SELECT = """
Task step: [TASK]
You are helping a player of [ENV]. The player has not moved yet.

Image 1 is the screen NOW. A simulator tried walking around from here and found the places below. Each later image
is an exact preview (not a guess) of the screen after one walk:
[CANDIDATES]

The player's own reasoning for its next move: [REASONING]

Which one walk, taken now, best accomplishes the task step or brings the player clearly closer to it? Answer none if
no walk does (for example the task step needs something other than walking, or every preview leads away from it).

Respond in exactly this format:
Choice: <the walk's number, or none>
Reason: <one sentence>
[STOP]"""


def unexplained_change(*, before, after, tile: int = 16) -> float:
    """Share of pixels that differ under the best one-tile shift of the screen: about 0 for a step (the screen scrolls
    by a tile, or a sprite moves), large for a new area (a door, a room change, a fade)."""
    a, b = np.asarray(before, np.int16), np.asarray(after, np.int16)
    if a.shape != b.shape:
        return 1.0
    h, w = a.shape[:2]
    best = 1.0
    for dy, dx in ((0, 0), (tile, 0), (-tile, 0), (0, tile), (0, -tile)):
        x = a[max(dy, 0):h + min(dy, 0), max(dx, 0):w + min(dx, 0)]
        y = b[max(-dy, 0):h + min(-dy, 0), max(-dx, 0):w + min(-dx, 0)]
        d = np.abs(x - y)
        best = min(best, float(((d.max(axis=-1) if d.ndim == 3 else d) > 16).mean()))
    return best


class OracleFramesScoutModel(OracleFramesModel):
    """oracle_frames plus a scout: at a leg's first decision and every SCOUT_EVERY decisions after it, a breadth-first
    walk over direction presses from the current state (exact emulator snapshots, frames only: screens are told apart
    by their pixels) finds the screen transitions (doors, exits, room changes) and the spots where A changes the screen
    (signs, people, items), and one selector call, shown the previews, picks the walk to take; the model then returns
    that walk's presses (and the A) as its plan. With no pick, the decision goes on as oracle_frames."""
    name = "oracle_frames_scout"
    #: Seconds for the breadth-first search (oracle_frames_scout2 leaves time for its straight runs).
    scout_seconds = SCOUT_SECONDS

    def begin(self, *, task: str, hint: Optional[str], obs: dict, info: dict) -> None:
        super().begin(task=task, hint=hint, obs=obs, info=info)
        self._since_scout = None      # decisions since the last scout; None = not yet in this leg

    # ------------------------------------------------------------ the search

    def _load(self, *, state, attributes: dict) -> None:
        """Put the emulator at a search state: PyBoy's state, and the emulator's own attributes as they were at the search's
        start (its step counter among them: a search presses far more than an episode's budget, and the emulator refuses
        steps past max_steps), with video and listeners off."""
        emulator = self._env._env._emulator
        state.seek(0)
        emulator._pyboy.load_state(state)
        vars(emulator).clear()
        vars(emulator).update(attributes)
        emulator.save_video = False
        emulator._update_listeners_after_actions = lambda frames: None

    def _press(self, *, text: str):
        env = self._env
        action_class, kwargs = env._parse(text=text)
        if action_class is None:
            return None
        transition_states, _ = env._env._controller.execute(action_class, **kwargs)
        if transition_states is None:
            return None
        return np.asarray(env._env._emulator.get_current_frame()).copy()

    def _scout(self) -> list:
        """[(presses, kind, frame)] for the transitions and interactions found, closest first."""
        import io
        import time as _time
        emulator = self._env._env._emulator
        pyboy = emulator._pyboy
        root = io.BytesIO()
        pyboy.save_state(root)
        attributes = dict(vars(emulator))
        emulator.save_video = False
        emulator._update_listeners_after_actions = lambda frames: None
        found, t0 = [], _time.time()
        try:
            now = np.asarray(emulator.get_current_frame()).copy()
            seen = {now.tobytes()}
            frontier = [([], root, now)]
            while frontier and len(seen) < SCOUT_MAX_STATES and _time.time() - t0 < self.scout_seconds:
                presses, state, frame = frontier.pop(0)
                # A here: an interaction if it changes the screen beyond a scroll
                self._load(state=state, attributes=attributes)
                after = self._press(text="A")
                if after is not None and unexplained_change(before=frame, after=after) > SCOUT_INTERACT \
                        and after.tobytes() not in seen:
                    found.append((presses + ["A"], "interact", after))
                for d in DIRECTIONS:
                    self._load(state=state, attributes=attributes)
                    after = self._press(text=d)
                    if after is None or after.tobytes() in seen:
                        continue
                    seen.add(after.tobytes())
                    if unexplained_change(before=frame, after=after) > SCOUT_TRANSITION:
                        found.append((presses + [d], "transition", after))
                    elif len(presses) + 1 < SCOUT_MAX_DEPTH:
                        snap = io.BytesIO()
                        pyboy.save_state(snap)
                        frontier.append((presses + [d], snap, after))
        finally:
            root.seek(0)
            pyboy.load_state(root)
            vars(emulator).clear()
            vars(emulator).update(attributes)
        self._scout_stats = {"states": len(seen), "seconds": round(_time.time() - t0, 1), "found": len(found)}
        # one candidate per destination (screens alike up to SCOUT_SAME), closest first
        out = []
        for presses, kind, frame in sorted(found, key=lambda x: len(x[0])):
            if any(k == kind and unexplained_change(before=f, after=frame) < SCOUT_SAME for _p, k, f in out):
                continue
            out.append((presses, kind, frame))
        return out[:SCOUT_CANDIDATES]

    def _select(self, *, call: Callable, obs: dict, reasoning: Optional[str], candidates: list) -> Optional[int]:
        from cusi.world_action.oracle_preview import _field, _rgb
        lines = []
        for i, (presses, kind, _f) in enumerate(candidates):
            walk = len(presses) - (kind == "interact")
            what = ("then pressing A there (the screen after A)" if kind == "interact" else
                    "which leads into a new area (the screen on arrival)")
            lines.append(f"Walk {i + 1} (image {i + 2}): {walk} steps, {what}.")
        prompt = (SCOUT_SELECT.replace("[TASK]", self.task).replace("[ENV]", self._env.env_description)
                  .replace("[CANDIDATES]", "\n".join(lines)).replace("[REASONING]", (reasoning or "(none)")[:1000]))
        response = call(tag="scout_select", prompt=prompt,
                        images=[_rgb(obs["frame"])] + [_rgb(self._env._frame(raw_obs=f)) for _p, _k, f in candidates],
                        max_new_tokens=200)
        choice = (_field(name="Choice", text=response) or "").strip().lower()
        digits = "".join(ch for ch in choice.split()[0] if ch.isdigit()) if choice else ""
        if not digits or not 1 <= int(digits) <= len(candidates):
            return None
        return int(digits) - 1

    # ------------------------------------------------------------ the contract

    def plan(self, *, obs: dict, info: dict, error: Optional[str], call: Callable,
             policy: Optional[Callable] = None) -> Plan:
        due = self._since_scout is None or self._since_scout >= SCOUT_EVERY
        self._since_scout = (self._since_scout or 0) + 1
        if not due:
            return super().plan(obs=obs, info=info, error=error, call=call, policy=policy)
        self._since_scout = 1
        candidates = self._scout()
        record = {"model": self.name, "scout": dict(self._scout_stats, candidates=[
            {"presses": p, "kind": k} for p, k, _f in candidates])}
        if not candidates:
            plan = super().plan(obs=obs, info=info, error=error, call=call, policy=policy)
            plan.record["scout"] = record["scout"]
            return plan
        out = policy(feedback=None)       # the executor's own view: its reasoning steers the selector
        d = out["decision"]
        if d.invalid is not None or d.finish:     # not walking: as the executor decided
            rec = {"model": self.name, "proposals": [{"action": d.action_text, "finish": d.finish, "valid": True,
                                                       "invalid": d.invalid, "kept": "scout skipped"}],
                   "owner": 0, "n_proposals": 1, "base_action": d.action_text, "reasoning": out.get("reasoning"),
                   **record}
            if d.invalid is not None:
                return Plan(invalid=d.invalid, error=d.error, record=rec)
            return Plan(finish=True, answer=d.answer, finish_text=d.action_text, record=rec)
        pick = self._select(call=call, obs=obs, reasoning=out.get("reasoning"), candidates=candidates)
        record["scout"]["pick"] = pick
        rec = {**record, "proposals": [{"action": d.action_text, "finish": False, "invalid": None, "valid": True,
                                        "changed": True, "kept": pick is None}],
               "owner": 0, "n_proposals": 1, "base_action": d.action_text, "reasoning": out.get("reasoning"),
               "revised": False, "diverged": pick is not None}
        if pick is None:
            return Plan(actions=[d.action_text], record=rec)
        return Plan(actions=list(candidates[pick][0]), record=rec)


#: Straight runs: presses per run; seconds for all of them (after the breadth-first search's scout2_seconds).
LINE_PRESSES = 10
LINE_SECONDS = 10.0
SCOUT2_BFS_SECONDS = 18.0
SCOUT2_CANDIDATES = 10
#: A run is blocked when, outside the pixels that animate on their own, less than this share of the screen changed.
LINE_BLOCKED = 0.003
PERPENDICULAR = {"UP": ("LEFT", "RIGHT"), "DOWN": ("LEFT", "RIGHT"), "LEFT": ("UP", "DOWN"), "RIGHT": ("UP", "DOWN")}


class OracleFramesScout2Model(OracleFramesScoutModel):
    """oracle_frames_scout with a longer reach and the no-change check kept. The breadth-first search reaches only 3 to 7
    presses (facing, walk frames, NPCs and Link's Awakening's tile animations make most frames distinct), so it is
    followed by straight runs: LINE_PRESSES presses in each direction from the start, and from every point of those,
    runs in the two perpendicular directions (L-shaped walks: any spot of an open room). A run ends at a transition, or
    when blocked, where an A press is tried (signs, people, a counter). Blocked ignores the pixels that change under
    repeated no-op presses (the animation mask). Both searches' destinations are merged, closest first. With no pick,
    the executor's proposal goes through oracle_frames (no-change rejection, check call) instead of being taken as is."""
    name = "oracle_frames_scout2"
    scout_seconds = SCOUT2_BFS_SECONDS

    def _animation_mask(self, *, root, attributes: dict, now):
        """Pixels that change while a no-op button is pressed 8 times from the start (none if no button is a no-op)."""
        mask = np.zeros(now.shape[:2], bool)
        self._reference()
        noop = [b for b in GAMEBOY_BUTTONS if b not in self._moving]
        if not noop or self._ref is None:
            return mask
        self._load(state=root, attributes=attributes)
        prev = now
        for _ in range(8):
            f = self._press(text=noop[0])
            if f is None:
                break
            mask |= _diff(a=prev, b=f)
            prev = f
        return mask

    def _lines(self) -> list:
        """[(presses, kind, frame)] found by the straight runs."""
        import io
        import time as _time
        emulator = self._env._env._emulator
        pyboy = emulator._pyboy
        root = io.BytesIO()
        pyboy.save_state(root)
        attributes = dict(vars(emulator))
        emulator.save_video = False
        emulator._update_listeners_after_actions = lambda frames: None
        found, n, t0 = [], 0, _time.time()
        try:
            now = np.asarray(emulator.get_current_frame()).copy()
            keep = ~self._animation_mask(root=root, attributes=attributes, now=now)

            def run(*, state, frame, prefix, d, branch):
                nonlocal n
                self._load(state=state, attributes=attributes)
                cur, path, points = frame, list(prefix), []
                for _ in range(LINE_PRESSES):
                    after = self._press(text=d)
                    n += 1
                    if after is None:
                        break
                    path.append(d)
                    if unexplained_change(before=cur, after=after) > SCOUT_TRANSITION:
                        found.append((list(path), "transition", after))
                        break
                    if (_diff(a=cur, b=after) & keep).mean() < LINE_BLOCKED:
                        a = self._press(text="A")
                        n += 1
                        if a is not None and unexplained_change(before=after, after=a) > SCOUT_INTERACT:
                            found.append((path[:-1] + ["A"], "interact", a))
                        break
                    if branch:
                        snap = io.BytesIO()
                        pyboy.save_state(snap)
                        points.append((list(path), snap, after))
                    cur = after
                return points

            for d in DIRECTIONS:
                if _time.time() - t0 > LINE_SECONDS:
                    break
                points = run(state=root, frame=now, prefix=[], d=d, branch=True)
                for path, snap, frame in [([], root, now)] + points:
                    for d2 in PERPENDICULAR[d]:
                        if _time.time() - t0 > LINE_SECONDS:
                            break
                        run(state=snap, frame=frame, prefix=path, d=d2, branch=False)
        finally:
            root.seek(0)
            pyboy.load_state(root)
            vars(emulator).clear()
            vars(emulator).update(attributes)
        self._line_stats = {"presses": n, "seconds": round(_time.time() - t0, 1), "found": len(found)}
        return found

    def _scout(self) -> list:
        near = super()._scout()
        bfs_stats = self._scout_stats
        far = self._lines()
        out = list(near)
        for presses, kind, frame in sorted(far, key=lambda x: len(x[0])):
            if any(k == kind and unexplained_change(before=f, after=frame) < SCOUT_SAME for _p, k, f in out):
                continue
            out.append((presses, kind, frame))
        out.sort(key=lambda x: len(x[0]))
        self._scout_stats = dict(bfs_stats, lines=self._line_stats, near=len(near), total=len(out))
        return out[:SCOUT2_CANDIDATES]

    def plan(self, *, obs: dict, info: dict, error: Optional[str], call: Callable,
             policy: Optional[Callable] = None, first: Optional[dict] = None) -> Plan:
        due = self._since_scout is None or self._since_scout >= SCOUT_EVERY
        self._since_scout = (self._since_scout or 0) + 1
        if not due:
            return OracleFramesModel.plan(self, obs=obs, info=info, error=error, call=call, policy=policy)
        self._since_scout = 1
        candidates = self._scout()
        scout = dict(self._scout_stats, candidates=[{"presses": p, "kind": k} for p, k, _f in candidates])
        out = policy(feedback=None)       # the executor's own view: its reasoning steers the selector
        d = out["decision"]
        pick = None
        if candidates and d.invalid is None and not d.finish:
            pick = self._select(call=call, obs=obs, reasoning=out.get("reasoning"), candidates=candidates)
        scout["pick"] = pick
        if pick is None:      # the executor's proposal, through the no-change rejection and the check
            plan = OracleFramesModel.plan(self, obs=obs, info=info, error=error, call=call, policy=policy, first=out)
            plan.record["scout"] = scout
            return plan
        rec = {"model": self.name, "scout": scout,
               "proposals": [{"action": d.action_text, "finish": False, "invalid": None, "valid": True,
                              "changed": True, "kept": False}],
               "owner": 0, "n_proposals": 1, "base_action": d.action_text, "reasoning": out.get("reasoning"),
               "revised": False, "diverged": True}
        return Plan(actions=list(candidates[pick][0]), record=rec)


def _diff(*, a, b):
    """Pixels that differ by more than the change threshold (any channel)."""
    d = np.abs(np.asarray(a, np.int16) - np.asarray(b, np.int16))
    return (d.max(axis=-1) if d.ndim == 3 else d) > 16
