"""
Alternate search procedures for the VLM explorer on Web and Android (cusi/search/variants.py), to check that what the
trees of run_search.py show does not hinge on its search procedure. run_search.py and its trees are untouched: this
builds the same search (same executor, encoder, novelty scorer, node rule, store) with one piece changed, into a run
directory of its own under storage/search/<env>/<run_name>, which resumes and is read like any other tree.

    --structure episodes    plain episodes instead of tree search: the scenes in turn, every expansion from its scene's
                            reset, no node selection, no node features, no segment reports. --expander vlm_w_typing
                            gives the executor one open task for the whole episode; --expander random is random
                            episodes.
    --structure tree        run_search.py's tree search (selection, objectives, reports), with another hint.
    --hint stay             the executor's hint is only the stay-on-this-website / app line.
    --hint notebook         the hint is a per-scene notebook one extra VLM call rewrites after every expansion.

    python run_search_variant.py --env web --run_name <run> --structure episodes --expander vlm_w_typing --hint stay \
        --steps 100 --node_threshold 0.5 --temperature 1.2 --model_name <model> --max_expansions 100000 \
        --image_embedder random_patch --text_embedder trigram --novelty_scorer combination
"""
import json
import os
import time
from typing import Optional
import click
from cusi.utils.compute import BUDGET_METRICS
from cusi.utils.log_handling import log_info, log_warn
from cusi.utils.paths import search_run, storage_relative
from cusi.utils.run_dir import run_options
from cusi.agents.specs import ENV_SPECS, scene_for
from cusi.search.restore import DEFAULT_STATE_CACHE
from cusi.search.variants import HINT_MODES
from cusi.state import build_archive, build_encoder, build_scorer_from_config, state_config, state_options
from run_search import DEFAULT_RESTORE, PATH_KEYS, loaded_parameters, stop_reason
from run_search import main as base_search

#: run_search.py's own defaults for what this script does not vary (so the two cannot drift apart).
BASE = {p.name: p.default for p in base_search.params}
EXPANDERS = ("random", "vlm_w_typing")
# The default expansion cap: a page where every webdriver call times out can hold one expansion for hours.
CAP_FACTOR, CAP_FLOOR_MINUTES, CAP_MIN_EXPANSIONS = 5.0, 20.0, 10


def expansion_cap(*, tree, minutes: Optional[float]) -> Optional[float]:
    """The cap in seconds (None: none) for --max_expansion_minutes minutes (None: the default)."""
    if minutes is not None:
        return minutes * 60 if minutes > 0 else None
    seconds = sorted(e.stats["seconds"] for e in tree.expansions if "seconds" in e.stats)
    if len(seconds) < CAP_MIN_EXPANSIONS:
        return None
    return max(CAP_FLOOR_MINUTES * 60, CAP_FACTOR * seconds[len(seconds) // 2])


@click.command()
@click.option("--env", "env_name", required=True, type=click.Choice(["web", "android"]))
@click.option("--run_name", required=True)
@click.option("--scenes", default=None, help="Comma-separated scenes (default: all of the env's).")
@click.option("--structure", required=True, type=click.Choice(["tree", "episodes"]),
              help="tree: run_search.py's tree search. episodes: the scenes in turn, each expansion from its scene's "
                   "reset.")
@click.option("--expander", required=True, type=click.Choice(EXPANDERS),
              help="vlm_w_typing: the env's eval executor, typing included. random: random actions (episodes only).")
@click.option("--hint", default=None, type=click.Choice(HINT_MODES),
              help="vlm_w_typing: what the executor is told besides its task. stay: only to stay on the website / "
                   "app. notebook: also the scene's notebook.")
@click.option("--max_expansions", required=True, type=int, help="Total expansions in the run (raise it to extend).")
@click.option("--steps", required=True, type=int, help="Actions per expansion (the episode length).")
@click.option("--node_threshold", required=True, type=float, help="A step whose novelty reaches this becomes a node.")
@click.option("--temperature", default=None, type=float,
              help="vlm_w_typing: sample every executor call at this temperature (default: the executor's own "
                   "decoding). Episodes with no memory all start from the same screen, so a greedy executor would "
                   "repeat itself. The notebook, and a tree's features, reports and scores, are not sampled.")
@click.option("--notebook_chars", default=1500, show_default=True, help="--hint notebook: the notebook's size limit.")
@click.option("--budget_metric", default=None, type=click.Choice(BUDGET_METRICS),
              help="Stop once the expansions' compute reaches --budget in this metric (cusi.utils.compute).")
@click.option("--budget", default=None, type=float, help="The compute budget, in --budget_metric's unit.")
@click.option("--saturation_patience", default=0, show_default=True,
              help="Stop once this many expansions in a row have added no node (0: never).")
@click.option("--model_name", default=None, help="vlm_w_typing: the model (executor, notebook, tree annotations).")
@click.option("--model_backend", default="vllm", show_default=True)
@click.option("--vllm_base_url", default=None)
@click.option("--max_expansion_minutes", default=None, type=float,
              help="Drop an expansion still running after this long (checked after each step; nothing of it is "
                   "committed, the search goes on from its last commit with the next draw). Default: "
                   f"{CAP_FACTOR:g}x the run's median committed expansion, at least {CAP_FLOOR_MINUTES:g} min, once "
                   f"{CAP_MIN_EXPANSIONS} are committed. 0: never.")
@click.option("--seed", default=loaded_parameters["random_seed"], show_default=True)
@state_options(scorer=True)
@run_options
def main(env_name, run_name, scenes, structure, expander, hint, max_expansions, steps, node_threshold, temperature,
         notebook_chars, budget_metric, budget, saturation_patience, model_name, model_backend, vllm_base_url,
         max_expansion_minutes, seed, overwrite, ignore_config_violation, **kwargs):
    from cusi.envs.action_vocab import ActionVocab
    from cusi.search.envs import SceneEnvs
    from cusi.search.search import ExpansionCapped, TreeSearch
    from cusi.search.selection import EnergySelector
    from cusi.search.stats import TreeStats
    from cusi.search.store import SearchStore
    from cusi.search.variants import EpisodeSearch, Notebook, RoundRobinRoots, VariantExplorer
    parameters = loaded_parameters
    is_vlm, episodes = expander == "vlm_w_typing", structure == "episodes"
    if is_vlm != bool(model_name):
        raise click.UsageError("--model_name goes with --expander vlm_w_typing, and only with it.")
    if is_vlm != (hint is not None):
        raise click.UsageError("--hint goes with --expander vlm_w_typing, and only with it.")
    if not is_vlm and not episodes:
        raise click.UsageError("--structure tree is for --expander vlm_w_typing (a random tree is run_search.py's).")
    if temperature is not None and not is_vlm:
        raise click.UsageError("--temperature is for --expander vlm_w_typing.")
    if (budget_metric is None) != (budget is None):
        raise click.UsageError("--budget_metric and --budget go together.")
    spec = ENV_SPECS[env_name]
    scene_names = [s.strip() for s in scenes.split(",")] if scenes else list(spec.scenes)
    unknown = [s for s in scene_names if s not in spec.scenes]
    if unknown:
        raise click.UsageError(f"Unknown scenes {unknown}; {env_name} has {list(spec.scenes)}")
    directory = search_run(parameters=parameters, env=env_name, run=run_name)
    # Episodes only ever restore roots, by reset: no saved states, no state cache.
    restore = "replay" if episodes else DEFAULT_RESTORE[env_name]
    state_cache = 0 if episodes else DEFAULT_STATE_CACHE[env_name]
    closing_node, archive_nodes_only = BASE["closing_node"], BASE["archive_nodes_only"]
    c_puct, tau, normalise_p, q_ema = BASE["c_puct"], BASE["tau"], BASE["normalise_p"], BASE["q_ema"]
    replay_similarity = BASE["replay_similarity"]
    max_features, score_top_m, default_score = BASE["max_features"], BASE["score_top_m"], BASE["default_score"]
    sconfig = state_config(kwargs)
    selection = {"selector": "round_robin_roots"} if episodes else {"c": c_puct, "tau": tau,
                                                                    "normalise_p": normalise_p}
    vlm_config = {"model_name": model_name, "model_backend": model_backend, "vllm_base_url": vllm_base_url,
                  "hint": hint, "temperature": temperature} if is_vlm else {}
    if is_vlm and not episodes:
        vlm_config.update(max_features=max_features, score_top_m=score_top_m, default_score=default_score)
    if hint == "notebook":
        vlm_config["notebook_chars"] = notebook_chars
    config = {"env": env_name, "scenes": scene_names, "max_expansions": max_expansions, "k_steps": steps,
              "node_threshold": node_threshold, "closing_node": closing_node, "archive_nodes_only": archive_nodes_only,
              "saturation_patience": saturation_patience, "budget_metric": budget_metric, "budget": budget,
              **selection, "q_ema": q_ema, "roots_only": episodes, "structure": structure, "expander": expander,
              "restore": restore, "replay_similarity": replay_similarity, "state_cache": state_cache, "seed": seed,
              **vlm_config,
              **{k: (storage_relative(parameters=parameters, path=v) if k in PATH_KEYS and v else v)
                 for k, v in sconfig.items()},
              "scoped": True}
    store = SearchStore(directory=directory, config=config, overwrite=overwrite,
                        ignore_config_violation=ignore_config_violation)
    ActionVocab(env_name=env_name).save(directory=directory)   # world-model training reads search runs too

    encoder = build_encoder(config=sconfig, env_name=env_name, parameters=parameters)

    def make(*, scene):
        return spec.make_env(scene=scene_for(scene=spec.scenes[scene], scoped=True), worker=0, parameters=parameters)

    annotators = {}
    if is_vlm:
        from cusi.agents.vlm import AgentVLM
        vlm = AgentVLM(model_name=model_name, model_backend=model_backend, vllm_base_url=vllm_base_url,
                       parameters=parameters)
        # The same server; only the executor's calls are sampled.
        executor_vlm = vlm if temperature is None else AgentVLM(
            model_name=model_name, model_backend=model_backend, vllm_base_url=vllm_base_url, parameters=parameters,
            temperature=temperature)
        notebook = Notebook(vlm=vlm, directory=directory, source=VariantExplorer.name, max_chars=notebook_chars,
                            parameters=parameters) if hint == "notebook" else None
        explorer = VariantExplorer(env_name=env_name, vlm=executor_vlm, hint=hint, open_task=episodes, seed=seed,
                                   notebook=notebook, parameters=parameters)
        if not episodes:
            from cusi.search.describe import TransitionDescriber
            from cusi.search.features import VLMFeatures
            from cusi.search.scoring import VLMScorer
            annotators = {"features": VLMFeatures(vlm=vlm, max_features=max_features),
                          "describer": TransitionDescriber(vlm=vlm, parameters=parameters),
                          "decision_scorer": VLMScorer(vlm=vlm, default_score=default_score)}
    else:
        from cusi.search.expanders import RandomExpander
        explorer = RandomExpander(seed=seed)

    envs = SceneEnvs(make=make, scenes=scene_names, exclusive=env_name == "android")

    def build():
        """A fresh search (tree, archive, scorer, stats) over the same envs, explorer and store."""
        archive = build_archive(encoder=encoder, text_seen_threshold=sconfig["text_seen_threshold"])
        scorer = build_scorer_from_config(config=sconfig, env_name=env_name, encoder=encoder)
        stats = TreeStats(q_ema=q_ema)
        search = (EpisodeSearch if episodes else TreeSearch)(
            envs=envs, encoder=encoder, scorer=scorer, archive=archive, expander=explorer, stats=stats,
            selector=RoundRobinRoots() if episodes else
            EnergySelector(stats=stats, c=c_puct, tau=tau, roots_only=False, normalise_p=normalise_p, seed=seed),
            k_steps=steps, node_threshold=node_threshold, closing_node=closing_node,
            archive_nodes_only=archive_nodes_only, **annotators, score_top_m=score_top_m, restore=restore,
            replay_similarity=replay_similarity, state_cache=state_cache, store=store, parameters=parameters)
        search.max_expansions = max_expansions
        return search, archive

    def stop(s):
        s.max_expansion_seconds = expansion_cap(tree=s.tree, minutes=max_expansion_minutes)  # before each expansion
        return stop_reason(search=s, max_expansions=max_expansions, saturation_patience=saturation_patience,
                           budget_metric=budget_metric, budget=budget)

    t0 = time.time()
    capped_at = None
    try:
        while True:
            search, archive = build()
            search.resume()
            if capped_at is not None:   # past the dropped expansion's draw, so the next one is not the same again
                search.iteration = max(search.iteration, capped_at)
            try:
                reason = search.run(stop=stop)
                break
            except ExpansionCapped as e:
                capped_at = e.iteration
                log_warn(f"{e} (cap {search.max_expansion_seconds:.0f}s): dropped; going on from the last commit",
                         parameters=parameters)
                with open(os.path.join(directory, "capped.jsonl"), "a") as f:
                    f.write(json.dumps({"iteration": e.iteration, "node": e.node_id, "expansion": e.expansion_id,
                                        "steps": e.steps, "seconds": round(e.seconds, 1),
                                        "cap": round(search.max_expansion_seconds, 1), "time": time.time()}) + "\n")
    finally:
        envs.close()
    tree = search.tree
    restores = {}
    for r in search.records:
        restores[r.get("restore", "?")] = restores.get(r.get("restore", "?"), 0) + 1
    summary = {"stopped": reason, "expansions": len(tree.expansions), "nodes": len(tree.nodes),
               "selectable": sum(n.restorable for n in tree.nodes), "max_depth": max(n.depth for n in tree.nodes),
               "archive": len(archive), "total_steps": search.total_steps,
               "challenge_nodes": sum(bool(n.flags.get("challenge_page")) for n in tree.nodes),
               "unrestorable": sum(bool(n.flags.get("unrestorable")) for n in tree.nodes),
               "replay_diverged": sum(bool(n.flags.get("replay_diverged")) for n in tree.nodes),
               "restores": restores, "verified_on_resume": None,
               "seconds_this_launch": round(time.time() - t0, 1)}
    with open(os.path.join(directory, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    log_info(f"search {directory}: {summary}", parameters=parameters)
    # One row per launch: where it ran, its roots' compute and the process total (expansions keep their own).
    from cusi.utils.compute import TOTAL, run_info
    launch = {"run_info": run_info(), "seconds": summary["seconds_this_launch"], "roots": search.roots_compute,
              "total": TOTAL.snapshot()}
    with open(os.path.join(directory, "compute.jsonl"), "a") as f:
        f.write(json.dumps(launch) + "\n")
    log_info(f"compute this launch: {launch['total']}", parameters=parameters)
    from cusi.search.viewer import build_viewer
    try:
        log_info(f"viewer: {build_viewer(run_dir=directory, title=f'{env_name} / {run_name}')}", parameters=parameters)
    except Exception as e:     # the viewer is a convenience: never fail a finished run over it
        log_warn(f"could not build the viewer: {e!r}", parameters=parameters)


if __name__ == "__main__":
    main()
