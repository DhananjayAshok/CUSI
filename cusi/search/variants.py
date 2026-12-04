"""
Alternate search procedures for the VLM explorer (run_search_variant.py): the pieces that differ from run_search.py's
search, which they leave as it is. The executor, the state encoder, the novelty scorer, the node rule and the run
directory are the same.

    RoundRobinRoots, EpisodeSearch   plain episodes: no tree search, every expansion starts at its scene's reset
    VariantExplorer                  the VLM explorer with another hint (the stay line only, or a notebook) and,
                                     for episodes, one open task instead of objectives
    Notebook                         a per-scene text one VLM call rewrites after every expansion of the scene
"""
import json
import os
from typing import Callable, Optional
from urllib.parse import urlparse
import numpy as np
from cusi.search.context import ONAPP, ONSITE, _bullets, action_line, path_lines
from cusi.search.expanders import ExecutorExpander
from cusi.search.search import TreeSearch
from cusi.search.selection import Selection
from cusi.search.store import read_rows
from cusi.utils.log_handling import log_info, log_warn

HINT_MODES = ("stay", "notebook")
#: The episode explorer's task, for the whole episode (given again whenever the executor says it is done).
OPEN_TASK = ("Explore this {where}: reach as many different screens, menus and content as you can. There is no goal "
             "to finish.")
#: What an episode's objective entries name (Expansion.expander_info["objectives"]): it pursues no screen feature.
OPEN_FEATURE = "(open exploration)"
#: The path section of cusi.search.context.explore_hint, which the notebook hint keeps.
PATH_HEADER = "How this screen was reached from the start screen (oldest first):\n"
PATH_EMPTY = "(it is the start screen)"
NOTEBOOK_HEADER = "Notebook kept from every earlier exploration here (use it to go where they have not been):\n"
NOTEBOOK_FILE = "notebook.jsonl"

NOTEBOOK_PROMPT = """You keep the notebook of an agent that explores {env_description} over many separate \
explorations. Before each exploration the agent reads the notebook, and nothing else about the earlier ones, to go \
where they have not been.

The notebook so far:
{notebook}

The exploration that just ended: {n_steps} actions, starting from {start}. Each line is the agent's own reasoning \
and its action; [new screen] marks an action that reached a screen not seen before, [no change] one that changed \
nothing on the screen, and a line starting with => is a report of what the actions up to there did.
{steps}

{frames}Rewrite the whole notebook in at most {max_chars} characters, as short lines under exactly these four \
headings:
What is where:
Tried:
Dead ends:
Unexplored:
Keep what still holds from the notebook so far and merge in what this exploration showed: how each screen or \
feature is reached and what it holds, what was tried, what led nowhere. Under "Unexplored" list concrete things that \
were seen but not yet opened or used. Drop the least useful details to stay within the limit. Reply with the \
notebook only."""
FRAMES_NOTE = "The {n} screenshots are the new screens it reached, after actions {steps}.\n\n"
EMPTY_NOTEBOOK = "(empty: this was the first exploration)"


class RoundRobinRoots:
    """No selection: the scenes' roots in turn (the restorable root with the fewest expansions; the lowest id on a
    tie). Where it is comes from the tree itself, so a resumed run goes on where it stopped."""

    eligible: Optional[Callable] = None
    exhausted_reason = "no restorable root"
    default_prior = 1.0

    def reseed(self, *, iteration: int) -> None:
        pass

    def select(self, *, tree, p_of: Optional[Callable] = None, rescore: Optional[Callable] = None) -> Optional[Selection]:
        roots = [n for n in tree.nodes if n.parent is None and n.restorable]
        if not roots:
            return None
        node = min(roots, key=lambda n: (n.n_expanded, n.id))
        return Selection(node_id=node.id, candidates=[node.id], energies=[0.0], probs=[1.0], q=[0.0],
                         n=[float(node.n_expanded)], p=[1.0], n_total=float(len(tree.expansions)))


class EpisodeSearch(TreeSearch):
    """TreeSearch whose expansions are plain episodes: each starts from its scene's reset, as the scene then is
    (restore "replay", no state cache: no node but a root is ever restored). A root is not held to the screen it was
    made from (the replay similarity check, which sets a node aside for good), since a start screen that has drifted
    (the date, what earlier episodes left behind) is still where every episode of the scene starts; how close the
    reset came is recorded (the expansion's reset_similarity)."""

    def _restore_node(self, *, node, env) -> Optional[dict]:
        if node.parent is not None:
            raise ValueError(f"an episode starts from a root, not node {node.id}")
        at = self._at.get(node.env_key)
        if at is not None and at[0] == node.id and at[1] is env and at[2] == getattr(env, "device_epoch", 0):
            return {"restore": "skipped"}
        self._at.pop(node.env_key, None)
        obs, info = env.reset()
        sim = float(self.encoder.similarity(a=node.embedding, b=self._encode(obs=obs, info=info)))
        return {"restore": "reset", "reset_similarity": sim}


class Notebook:
    """A text per scene about what its explorations found: what is where, what was tried, dead ends, what is
    unexplored. After an expansion of the scene, one VLM call rewrites it from the old text and that expansion (the
    executor's reasoning and action at each step, the reports of the nodes it reached when the search writes them,
    the frames of its new nodes), within max_chars. Every version is appended to the run's notebook.jsonl
    ({"scene", "upto": the newest expansion it covers, "text"}), so a resumed run reads the notebook back instead of
    writing it again."""

    def __init__(self, *, vlm, directory: str, source: str, max_chars: int = 1500, max_new_tokens: int = 700,
                 max_frames: int = 6, max_step_chars: int = 240, max_steps_chars: int = 24000,
                 parameters: dict) -> None:
        """source: the expander name the steps keep the executor's reply under (step.extra[source]["response"])."""
        self.vlm, self.path, self.source = vlm, os.path.join(directory, NOTEBOOK_FILE), source
        self.max_chars, self.max_new_tokens, self.max_frames = max_chars, max_new_tokens, max_frames
        self.max_step_chars, self.max_steps_chars = max_step_chars, max_steps_chars
        self._parameters = parameters
        self._rows: Optional[dict] = None       # scene -> its latest row
        self.n_calls = 0

    def read(self, *, tree, env_key: str, before_expansion: int, env_description: str) -> str:
        """The scene's notebook as expansion before_expansion is given it: the scene's earlier expansions it does not
        cover yet are folded in first, one call each. A failed call leaves them for the next read."""
        if self._rows is None:
            self._load(before_expansion=before_expansion)
        row = self._rows.get(env_key) or {"scene": env_key, "upto": -1, "text": ""}
        for exp in tree.expansions:
            if not (row["upto"] < exp.id < before_expansion) or not exp.steps \
                    or tree.nodes[exp.node_id].env_key != env_key:
                continue
            try:
                text = self._fold(tree=tree, exp=exp, text=row["text"], env_description=env_description)
            except Exception as e:      # the notebook is an aid: the search goes on with the one it has
                log_warn(f"notebook of {env_key}: expansion {exp.id} not folded in ({e!r})",
                         parameters=self._parameters)
                break
            row = {"scene": env_key, "upto": exp.id, "text": text}
            with open(self.path, "a") as f:
                f.write(json.dumps(row) + "\n")
            self._rows[env_key] = row
            log_info(f"notebook of {env_key}: expansion {exp.id} folded in ({len(text)} chars)",
                     parameters=self._parameters)
        return row["text"]

    def _load(self, *, before_expansion: int) -> None:
        """The saved versions, at the run's first read. A resumed run goes on from its last commit: versions that
        cover expansions past it (which the run makes again) are dropped from the file."""
        rows = read_rows(self.path)
        kept = [row for row in rows if row["upto"] < before_expansion]
        if len(kept) < len(rows):
            with open(self.path, "w") as f:
                f.writelines(json.dumps(row) + "\n" for row in kept)
            log_info(f"notebook: dropped {len(rows) - len(kept)} versions past the run's last commit",
                     parameters=self._parameters)
        self._rows = {row["scene"]: row for row in kept}

    def _step_lines(self, *, tree, exp) -> list:
        per_step = max(60, min(self.max_step_chars, self.max_steps_chars // len(exp.steps)))
        lines = []
        for i, step in enumerate(exp.steps):
            meta = step.extra.get(self.source) or {}
            said = " ".join(str(meta.get("response") or "").split())[:per_step]
            line = f"{i + 1}. {said} | {action_line(action=step.action, valid=step.info.get('valid', True))}"
            if "decision" in meta:
                line += f" [{meta['decision'][:60]}]"
            if not step.extra.get("changed", True):
                line += " [no change]"
            if step.node_id is not None:
                line += " [new screen]"
            lines.append(line)
            report = tree.nodes[step.node_id].description if step.node_id is not None else None
            if report:
                lines.append(f"=> {report}")
        return lines

    def prompt(self, *, tree, exp, text: str, env_description: str) -> tuple:
        """The call that folds exp into the notebook text -> (prompt, frames)."""
        start = tree.nodes[exp.node_id]
        new = [i for i, s in enumerate(exp.steps) if s.node_id is not None]
        if len(new) > self.max_frames:
            new = [new[round(k * (len(new) - 1) / (self.max_frames - 1))] for k in range(self.max_frames)]
        frames = [exp.steps[i].frame.pil() for i in new]
        prompt = NOTEBOOK_PROMPT.format(
            env_description=env_description, notebook=text or EMPTY_NOTEBOOK, n_steps=len(exp.steps),
            start="the start screen" if start.parent is None else
                  f"a screen reached earlier ({start.description or 'no report of it'})",
            steps="\n".join(self._step_lines(tree=tree, exp=exp)),
            frames=FRAMES_NOTE.format(n=len(frames), steps=", ".join(str(i + 1) for i in new)) if frames else "",
            max_chars=self.max_chars)
        return prompt, frames

    def _fold(self, *, tree, exp, text: str, env_description: str) -> str:
        prompt, frames = self.prompt(tree=tree, exp=exp, text=text, env_description=env_description)
        out = self.vlm.infer(texts=prompt, images=frames or None, max_new_tokens=self.max_new_tokens, temperature=0.0)
        self.n_calls += 1
        new_text = str(out["output"] or "").strip()
        if not new_text:
            raise ValueError("empty notebook reply")
        if len(new_text) > self.max_chars:
            cut = new_text[:self.max_chars]
            new_text = cut[:cut.rfind("\n")] if "\n" in cut[self.max_chars // 2:] else cut
        return new_text


class VariantExplorer(ExecutorExpander):
    """The VLM explorer (ExecutorExpander, whose name it keeps: the same executor, with typing) with another hint
    and, for episodes, another task.

    hint "stay": only the stay-on-this-website / app line. hint "notebook": how the start node was reached (tree
    search only), the scene's Notebook, then the stay line. Neither has explore_hint's earlier-explorations and
    already-found sections.

    open_task (episodes): the executor is given OPEN_TASK for the whole expansion instead of objectives, and given
    it again whenever it says it is done; no screen features are asked for. Its one leg is as long as the expansion;
    if a decision fails (a history that outgrew the server's context), a new leg starts from the current screen,
    once per decision, and the expansion's info counts the legs."""

    def __init__(self, *, env_name: str, vlm, hint: str, open_task: bool, seed: int = 0,
                 notebook: Optional[Notebook] = None, parameters: dict) -> None:
        super().__init__(env_name=env_name, vlm=vlm, seed=seed, parameters=parameters)
        if hint not in HINT_MODES:
            raise ValueError(f"hint must be one of {HINT_MODES}, got {hint!r}")
        if (hint == "notebook") != (notebook is not None):
            raise ValueError("a notebook goes with hint 'notebook', and only with it")
        self.hint_mode, self.open_task, self.notebook = hint, open_task, notebook
        self._task = OPEN_TASK.format(where="website" if env_name == "web" else "app")
        self._legs, self._earlier_calls = 0, {}

    def start(self, *, env, iteration: int, tree, node, expansion_id: Optional[int] = None, search) -> None:
        """ExecutorExpander.start with this explorer's hint."""
        from cusi.agents.agent import Agent
        self.env, self.search = env, search
        self.rng = np.random.default_rng([self.seed, iteration])
        self.discovered = search.discovered(env_key=node.env_key)
        self.objectives: list = []
        self._t, self._error, self._pending = 0, None, None
        site = getattr(env, "site_name", None) or (urlparse(env.start_url).netloc if getattr(env, "start_url", None)
                                                   else None)
        app = getattr(env, "scoped_app", None)
        before = expansion_id if expansion_id is not None else len(tree.expansions)
        parts = []
        if self.notebook is not None:
            if not self.open_task:       # an episode always starts at the start screen
                parts.append(PATH_HEADER + _bullets(path_lines(tree=tree, node_id=node.id), empty=PATH_EMPTY))
            notes = self.notebook.read(tree=tree, env_key=node.env_key, before_expansion=before,
                                       env_description=env.env_description)
            if notes:
                parts.append(NOTEBOOK_HEADER + notes)
        if site:
            parts.append(ONSITE.format(site=site))
        if app:
            parts.append(ONAPP.format(app=app))
        self.hint = "\n\n".join(parts) or None
        self.executor = Agent(env_name=self.env_name, env=env, vlm=self.vlm,
                              parameters=self._parameters).make_executor()
        self._legs, self._earlier_calls = 1, {}
        self.executor.begin(task=self._objective(features=node.features), hint=self.hint, max_steps=search.k_steps,
                            obs=env.current_obs, info={"raw_frame": env.raw_frame})

    def _objective(self, *, features: Optional[list]) -> str:
        if not self.open_task:
            return super()._objective(features=features)
        self.objectives.append({"feature": OPEN_FEATURE, "step": self._t, "done": None})
        return self._task

    def _next_objective(self, *, obs: dict, info: dict, how: str) -> None:
        if not self.open_task:
            return super()._next_objective(obs=obs, info=info, how=how)
        self.objectives[-1].update(done=how, done_step=self._t)
        self.executor.retask(task=self._objective(features=None))

    def info(self) -> dict:
        info = super().info()
        for tag, n in self._earlier_calls.items():       # the calls of the legs before a restart
            info["calls"][tag] = info["calls"].get(tag, 0) + n
        return {**info, "hint_mode": self.hint_mode, "open_task": self.open_task, "legs": self._legs}

    def next_action(self, *, env, obs: dict, info: dict) -> tuple:
        if not self.open_task:
            return super().next_action(env=env, obs=obs, info=info)
        try:
            return super().next_action(env=env, obs=obs, info=info)
        except Exception as e:
            log_warn(f"episode step {self._t + 1}: the decision failed ({e!r}); starting a new executor leg",
                     parameters=self._parameters)
        self._earlier_calls = self.info()["calls"]
        self._legs += 1
        self._error = None
        self.executor.begin(task=self._task, hint=self.hint, max_steps=max(1, self.search.k_steps - self._t),
                            obs=obs, info=info)
        return super().next_action(env=env, obs=obs, info=info)
