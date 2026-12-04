"""
The interleaved tree: random search, then the typing-only VLM explorer, then random search again, inside the main
trees' compute budget (wall seconds of the expansions, cusi.utils.compute):

    phase 1   the first --random_first_s (20 h) of an existing random tree            <name>_p1_random
    phase 2   vlm_typing_only from phase 1's tree, for at most --typing_max_s (29 h)  <name>_p2_typing
    phase 3   random from phase 2's tree, until the whole tree has --total_s (69 h)   <name>

Phases 2 and 3 are plain run_search.py runs (--from_run, --budget_metric wall_s, whose limits count only the run's own
expansions); this module builds phase 1 and says how the other two are launched (scripts/slurm/search_interleaved.sh).
run_search.py, the store and the source trees are not changed.

Phase 1 is cusi.search.cut's cut of the source tree, made into what a search stopped at the cut would have left:
  - the novelty archive is rebuilt from the kept nodes (a cut keeps the source's whole archive, against which
    everything the source found later would score as already seen);
  - flag rows the source wrote after the cut are dropped (a node that stopped restoring later is found out again when
    it is selected);
  - the source's analysis outputs (annotation, coverage, compute.jsonl) are not carried over.
The rebuild is checked against the source itself: after every kept expansion the archive has the size that
expansion's record gives, and `verify` rebuilds a whole tree's archive and compares it with the stored one.

    python run_interleaved.py verify --env web --run sat_random_s0
    python run_interleaved.py prefix --env web --source_run sat_random_s0 --name sat_interleaved_s0
    python run_interleaved.py plan --env web --source_run sat_random_s0 --name sat_interleaved_s0 --phase typing
    python run_interleaved.py report --env web --source_run sat_random_s0 --name sat_interleaved_s0
"""
import json
import os
import shutil
import tempfile
import click
import torch
from cusi.search.cut import cut_run
from cusi.search.store import (ARCHIVE_DIR, COMMIT_FILE, EXPANSIONS_FILE, NODES_FILE, committed_expansions,
                               committed_nodes, node_rows, read_rows)
from cusi.search.tree import UNSELECTABLE_FLAGS
from cusi.state import StateRecord, build_archive, build_encoder, build_scorer_from_config
from cusi.state.archive import ARCHIVE_FILE
from cusi.state.encoders.text import box_set
from cusi.state.regions import SEEN_FILE
from cusi.utils.compute import budget_value
from cusi.utils.log_handling import log_info, log_warn
from cusi.utils.parameter_handling import load_parameters
from cusi.utils.paths import search_run

METRIC = "wall_s"
#: What a phase-1 run directory holds: the tree and what restores it. Anything else the cut's fork copied from the
#: source (annotation, coverage, compute.jsonl) is removed.
PREFIX_KEEPS = ("config.json", NODES_FILE, EXPANSIONS_FILE, "embeddings", "frames", "states", ARCHIVE_DIR,
                "action_space.json")
#: Source config values the rebuild relies on: only nodes enter the archive, and every node's step was scored.
REQUIRED_CONFIG = {"archive_nodes_only": True, "closing_node": False}
#: The archive compacts above this many states and the text buffer above this many keys; a tree past either cannot
#: be rebuilt from its nodes.
ARCHIVE_MAX, SEEN_TEXT_MAX = 10_000, 50_000
PHASES = ("typing", "random")
EXPANDER_OF = {"typing": "vlm_typing_only", "random": "random"}


def budget_options(command):
    for name, default, text in reversed((
            ("random_first_s", 72000.0, "Phase 1: the source tree's first this many wall seconds of expansions."),
            ("typing_max_s", 104400.0, "Phase 2: at most this many wall seconds of typing-only expansions."),
            ("total_s", 248400.0, "The whole tree's wall seconds of expansions (phase 3 gets what is left)."))):
        command = click.option(f"--{name}", default=default, show_default=True, type=float, help=text)(command)
    return command


def phase_runs(*, name: str) -> dict:
    """The three run names of the interleaved tree `name`."""
    return {"prefix": f"{name}_p1_random", "typing": f"{name}_p2_typing", "random": name}


def read_config(*, directory: str) -> dict:
    with open(os.path.join(directory, "config.json")) as f:
        config = json.load(f)
    return config.get("config", config)


def expansion_summaries(*, directory: str, limit: int = None) -> list:
    """One small dict per expansion row, read line by line (a Web tree's expansions.jsonl is over a gigabyte). Only
    the last one keeps its selection's candidates."""
    out = []
    with open(os.path.join(directory, EXPANSIONS_FILE)) as f:
        for line in f:
            if not line.strip():
                continue
            if limit is not None and len(out) >= limit:
                break
            e = json.loads(line)
            record = e.get("record") or {}
            typed = sum(1 for s in e["steps"] if isinstance(s["extra"].get("vlm_typing_only"), dict)
                        and s["extra"]["vlm_typing_only"].get("typed_field") is not None)
            if out:
                out[-1]["candidates"] = None
            out.append({"id": e["id"], "node_id": e["node_id"], "iteration": e["iteration"],
                        "children": list(e["children"]), "expander": e["expander"], "steps": len(e["steps"]),
                        "typed": typed, "restore": record.get("restore"),
                        METRIC: budget_value(snapshot=e["stats"]["compute"], metric=METRIC)
                        if "compute" in e["stats"] else 0.0,
                        "archive": record.get("archive"), "candidates": record.get("candidates")})
    return out


def used_budget(*, directory: str) -> float:
    """Wall seconds of the run's committed expansions (a fork's source expansions included)."""
    return sum(e[METRIC] for e in expansion_summaries(directory=directory,
                                                      limit=committed_expansions(directory=directory)))


def phase_state(*, directory: str) -> tuple:
    """("missing" | "unfinished" | "finished", why). A run is finished when its last launch stopped for a reason of
    the search and nothing was committed since (a launch killed by its job's time limit writes no summary, so an
    older launch's summary can be lying around)."""
    if not os.path.exists(os.path.join(directory, ARCHIVE_DIR, COMMIT_FILE)):
        return "missing", "no committed search"
    path = os.path.join(directory, "summary.json")
    if not os.path.exists(path):
        return "unfinished", "no summary.json"
    with open(path) as f:
        summary = json.load(f)
    n = committed_expansions(directory=directory)
    if summary.get("expansions") != n:
        return "unfinished", f"summary.json is of an earlier launch ({summary.get('expansions')} of {n} expansions)"
    if not summary.get("stopped"):
        return "unfinished", "the last launch gave no stop reason"
    return "finished", summary["stopped"]


# ------------------------------------------------------------------ the archive of a tree's nodes

def rebuild_archive(*, directory: str, config: dict, env_name: str, expansions: list, parameters: dict) -> tuple:
    """The novelty archive a search holds after the run's nodes, rebuilt from them in creation order as the search
    filled it: a root's embedding (search.add_roots), every other node through the scorer's remember
    (search._materialise); challenge pages are in neither. -> (archive, checks): checks["size_mismatches"] lists the
    expansions after which the archive's size is not the one their record gives, checks["box_key_mismatches"] the
    nodes whose stored text boxes give other text keys than their embedding has (the boxes are stored rounded)."""
    for key, value in REQUIRED_CONFIG.items():
        if config.get(key) != value:
            raise click.ClickException(f"{directory}: {key} is {config.get(key)!r}; the archive can only be rebuilt "
                                       f"from the nodes of a run with {key}={value!r}")
    if config.get("world_model_load_path") or config.get("sweep_expansions"):
        raise click.ClickException(f"{directory}: a world-model or sweep run's archive is not rebuilt from its nodes")
    encoder = build_encoder(config=config, env_name=env_name, parameters=parameters)
    archive = build_archive(encoder=encoder, text_seen_threshold=config.get("text_seen_threshold", 0.9))
    scorer = build_scorer_from_config(config=config, env_name=env_name, encoder=encoder)
    rows = {r["id"]: r for r in read_rows(os.path.join(directory, NODES_FILE)) if "parent" in r}
    if len(rows) > ARCHIVE_MAX:
        raise click.ClickException(f"{directory}: {len(rows)} nodes, the archive compacts above {ARCHIVE_MAX}")
    files, box_key_mismatches = {}, []

    def remember(*, row: dict) -> None:
        if row["flags"].get("challenge_page"):
            return
        file, nid = row["embedding"].split("#")
        if file not in files:
            files[file] = torch.load(os.path.join(directory, file), weights_only=False)
        embedding = files[file][int(nid)]
        if row["parent"] is None:
            archive.add(embedding)
            return
        boxes = row.get("text_boxes") or []
        if embedding.text is not None and tuple(box_set(boxes).keys) != tuple(embedding.text.keys):
            box_key_mismatches.append(row["id"])
        scorer.remember(next=StateRecord(obs={"text_boxes": boxes}, info={}, embedding=embedding), archive=archive)

    roots = sorted(i for i, r in rows.items() if r["parent"] is None)
    if roots != list(range(len(roots))):
        raise click.ClickException(f"{directory}: the roots are not the first node ids")
    for i in roots:
        remember(row=rows[i])
    done, size_mismatches = len(roots), []
    for e in expansions:
        for child in e["children"]:
            if child != done:
                raise click.ClickException(f"{directory}: expansion {e['id']} made node {child}, expected {done}")
            remember(row=rows[child])
            done += 1
        if e["archive"] is not None and e["archive"] != len(archive):
            size_mismatches.append((e["id"], e["archive"], len(archive)))
    if done != len(rows):
        raise click.ClickException(f"{directory}: {len(rows)} nodes, {done} of them made by the roots and the "
                                   f"{len(expansions)} expansions")
    seen = sum(len(buffer) for buffer in archive.regions.values())
    if seen > SEEN_TEXT_MAX // 2:
        # the buffer drops to half its limit when it compacts, so at most half full means it never did
        log_warn(f"{directory}: {seen} text keys seen; above {SEEN_TEXT_MAX} the buffer compacts (the comparison "
                 f"with a stored archive tells whether it did)", parameters=parameters)
    return archive, {"size_mismatches": size_mismatches, "box_key_mismatches": box_key_mismatches,
                     "states": len(archive), "seen_text_keys": seen, "nodes": len(rows)}


def archive_differences(*, a: str, b: str) -> list:
    """What differs between two saved archives (directories); [] if they hold the same states, text keys and seen
    text, in the same order."""
    x = torch.load(os.path.join(a, ARCHIVE_FILE), weights_only=False)
    y = torch.load(os.path.join(b, ARCHIVE_FILE), weights_only=False)
    out = []
    if (x["images"] is None) != (y["images"] is None):
        out.append("images: one archive is empty")
    elif x["images"] is not None and (x["images"].shape != y["images"].shape
                                      or not torch.equal(x["images"], y["images"])):
        out.append(f"images: {tuple(x['images'].shape)} vs {tuple(y['images'].shape)}")
    for key in ("format", "metric", "text_embedder", "keys", "state_keys", "state_weights"):
        if x[key] != y[key]:
            out.append(f"{key}: {len(x[key]) if hasattr(x[key], '__len__') else x[key]} vs "
                       f"{len(y[key]) if hasattr(y[key], '__len__') else y[key]}")
    seen = []
    for d in (a, b):
        path = os.path.join(d, SEEN_FILE)
        if os.path.exists(path):
            with open(path) as f:
                seen.append(json.load(f)["keys"])
        else:
            seen.append(None)
    if seen[0] != seen[1]:
        out.append(f"seen text: {None if seen[0] is None else len(seen[0])} vs "
                   f"{None if seen[1] is None else len(seen[1])} keys")
    return out


def check_archive_prefix(*, source: str, target: str) -> str:
    """The archive only grows (below its compaction sizes), so the one a search had at the cut is the beginning of
    the one it ended with: the cut's rebuilt archive (directory target) against the source's stored one. A long Web
    search does pass the seen-text size (after the cut: the cut's buffer is below it) and then keeps a random half
    in order, so there the source's keys up to its first later one must be an ordered part of the cut's.
    -> how the seen text compared."""
    whole = torch.load(os.path.join(source, ARCHIVE_FILE), weights_only=False)
    part = torch.load(os.path.join(target, ARCHIVE_FILE), weights_only=False)
    n, k = len(part["state_keys"]), len(part["keys"])
    same = (whole["state_keys"][:n] == part["state_keys"] and whole["state_weights"][:n] == part["state_weights"]
            and whole["keys"][:k] == part["keys"]
            and (part["images"] is None or torch.equal(whole["images"][:n], part["images"])))
    seen = []
    for d in (source, target):
        path = os.path.join(d, SEEN_FILE)
        seen.append(json.load(open(path))["keys"] if os.path.exists(path) else [])
    if not same:
        raise click.ClickException(f"{target}: the rebuilt archive's states are not the first {n} of the source's")
    if len(seen[1]) > SEEN_TEXT_MAX:
        raise click.ClickException(f"{target}: {len(seen[1])} seen text keys, the buffer compacts above "
                                   f"{SEEN_TEXT_MAX}")
    if seen[0][:len(seen[1])] == seen[1]:
        return f"the first {len(seen[1])} of the source's {len(seen[0])} keys"
    position = {key: i for i, key in enumerate(seen[1])}
    run = []
    for key in seen[0]:
        if key not in position:
            break
        run.append(position[key])
    # a random half of at least the cut's keys was kept, so far more than a few of them
    if run != sorted(run) or len(run) < len(seen[1]) // 4:
        raise click.ClickException(f"{target}: the source's seen text does not start with an ordered part of the "
                                   f"rebuilt one ({len(run)} of {len(seen[1])} keys, ordered {run == sorted(run)})")
    return (f"the source compacted its seen text after the cut: its first {len(run)} keys are an ordered part of "
            f"the cut's {len(seen[1])}")


# ------------------------------------------------------------------ phase 1

def prune_late_flags(*, directory: str, last: dict) -> dict:
    """Drop from the cut's nodes.jsonl the flag rows the source wrote after the cut. Rows are in the order they were
    written, so a flag row before the last kept node's row is from before the cut. One after it is from before the
    cut only if the last kept expansion made no node and its selection no longer had the flagged node among its
    candidates (a node is flagged right after being selected, so it was a candidate until then)."""
    path = os.path.join(directory, NODES_FILE)
    rows = read_rows(path)
    for r in rows:
        if "parent" not in r and set(r) != {"id", "flags"}:
            raise click.ClickException(f"{directory}: node {r['id']} has an update row that is not a flag row "
                                       f"({sorted(r)}): cut an unannotated tree")
    last_made = max(i for i, r in enumerate(rows) if "parent" in r)
    n_nodes = sum("parent" in r for r in rows)
    # the nodes that existed when the last kept expansion's node was selected, and those still selectable then
    existed = n_nodes if last is None or not last["children"] else min(last["children"])
    candidates = None if last is None or last["candidates"] is None else set(last["candidates"])
    keep, dropped = rows[:last_made + 1], []
    for r in rows[last_made + 1:]:
        before = candidates is not None and not last["children"] and r["id"] < existed and r["id"] not in candidates
        if before and dropped:
            raise click.ClickException(f"{directory}: node {r['id']}'s flag row is from before the cut but follows "
                                       f"one from after it")
        (keep if before else dropped).append(r)
    with open(path, "w") as f:
        for r in keep:
            f.write(json.dumps(r) + "\n")
    # check against that selection: no flagged node among its candidates, every other restorable node among them
    nodes = node_rows(directory=directory)
    flagged = {i for i, r in nodes.items() if any(r["flags"].get(k) for k in UNSELECTABLE_FLAGS)}
    out = {"flag_rows_kept": sum("parent" not in r for r in keep), "flag_rows_dropped": len(dropped),
           "flagged_nodes": len(flagged)}
    if candidates is not None:
        wrong = sorted(i for i in flagged if i in candidates)
        if wrong:
            raise click.ClickException(f"{directory}: nodes {wrong[:10]} are flagged but were candidates of the last "
                                       f"kept expansion")
        if not candidates <= set(range(existed)):
            raise click.ClickException(f"{directory}: the last kept expansion had candidates that are not kept nodes")
        restorable = {i for i, r in nodes.items()
                      if i < existed and i not in flagged and (r["state"] is not None or r["replay"])}
        # restorable by their rows yet not candidates: flags the source run held only in memory (a lost state file)
        out["restorable_not_candidates"] = sorted(restorable - candidates)
    return out


def tree_listing(*, directory: str) -> dict:
    """relative path -> (size, mtime) of every file of the run's tree (PREFIX_KEEPS; analysis outputs, which other
    jobs may be writing, are left out)."""
    out = {}
    for keep in PREFIX_KEEPS:
        top = os.path.join(directory, keep)
        paths = [top] if os.path.isfile(top) else [os.path.join(root, name) for root, _dirs, names in os.walk(top)
                                                   for name in names]
        for path in paths:
            stat = os.stat(path)
            out[os.path.relpath(path, directory)] = (stat.st_size, stat.st_mtime_ns)
    return out


def check_prefix(*, source: str, target: str, n_expansions: int, n_nodes: int) -> dict:
    """The cut against its source: its tree rows are the source's first ones and its write-once files the source's
    own (hard links)."""
    if expansion_summaries(directory=target) != expansion_summaries(directory=source, limit=n_expansions):
        raise click.ClickException(f"{target}: its expansions are not the source's first {n_expansions}")
    made = [r for r in read_rows(os.path.join(target, NODES_FILE)) if "parent" in r]
    theirs = [r for r in read_rows(os.path.join(source, NODES_FILE)) if "parent" in r][:n_nodes]
    if made != theirs:
        raise click.ClickException(f"{target}: its nodes are not the source's first {n_nodes}")
    links = 0
    for sub in ("frames", "embeddings", "states"):
        for name in os.listdir(os.path.join(target, sub)):
            if not os.path.samefile(os.path.join(target, sub, name), os.path.join(source, sub, name)):
                raise click.ClickException(f"{target}/{sub}/{name} is not the source's file")
            links += 1
    wanted = {"roots"} | {str(i) for i in range(n_expansions)}
    for sub, ext in (("frames", ".zip"), ("embeddings", ".pt")):
        have = {name[:-len(ext)] for name in os.listdir(os.path.join(target, sub))}
        if have != wanted:
            raise click.ClickException(f"{target}/{sub}: files of {len(have)} commits, expected {len(wanted)}")
    states = {r["state"] for r in made if r.get("state")}
    if set(os.listdir(os.path.join(target, "states"))) != states & set(os.listdir(os.path.join(source, "states"))):
        raise click.ClickException(f"{target}/states does not hold exactly the kept nodes' states")
    return {"hard_links": links, "state_files": len(os.listdir(os.path.join(target, "states")))}


def make_prefix(*, source: str, target: str, env_name: str, budget: float, parameters: dict) -> dict:
    """Build the run directory target as the first `budget` wall seconds of the search run source (which is not
    changed). Built under a temporary name and renamed when complete, so target either is whole or does not exist."""
    if os.path.exists(target):
        raise click.ClickException(f"{target} already exists")
    config = read_config(directory=source)
    if config.get("cut") or config.get("from_run"):
        raise click.ClickException(f"{source} is itself a cut or a fork: cut the original tree")
    before = tree_listing(directory=source)
    building = target.rstrip("/") + ".building"
    if os.path.exists(building):
        shutil.rmtree(building)          # left by an interrupted build
    cut = cut_run(source=source, target=building, budget_metric=METRIC, budget=budget, parameters=parameters)
    removed = []
    for name in sorted(os.listdir(building)):
        if name not in PREFIX_KEEPS:
            path = os.path.join(building, name)
            shutil.rmtree(path) if os.path.isdir(path) else os.remove(path)
            removed.append(name)
    expansions = expansion_summaries(directory=building)
    flags = prune_late_flags(directory=building, last=expansions[-1] if expansions else None)
    links = check_prefix(source=source, target=building, n_expansions=cut["expansions"], n_nodes=cut["nodes"])
    archive, checks = rebuild_archive(directory=building, config=config, env_name=env_name, expansions=expansions,
                                      parameters=parameters)
    if checks["size_mismatches"]:
        raise click.ClickException(f"{building}: the rebuilt archive's size differs from the source's records after "
                                   f"{len(checks['size_mismatches'])} expansions, first (expansion, recorded, "
                                   f"rebuilt) {checks['size_mismatches'][:5]}")
    archive_dir = os.path.join(building, ARCHIVE_DIR)
    for name in os.listdir(archive_dir):
        if name != COMMIT_FILE:
            os.remove(os.path.join(archive_dir, name))          # the source's whole archive
    archive.save(directory=archive_dir)
    seen_text = check_archive_prefix(source=os.path.join(source, ARCHIVE_DIR), target=archive_dir)
    with open(os.path.join(archive_dir, COMMIT_FILE)) as f:
        commit = json.load(f)
    if commit["n_expansions"] != cut["expansions"] or commit["n_nodes"] != cut["nodes"]:
        raise click.ClickException(f"{building}: commit {commit} is not the cut {cut}")
    after = tree_listing(directory=source)
    if after != before:
        changed = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
        raise click.ClickException(f"{source} changed while it was cut (it must not be running): {changed[:10]}")
    with open(os.path.join(building, "config.json")) as f:
        stored = json.load(f)
    inner = stored.get("config", stored)
    inner["cut"].update(archive="rebuilt from the kept nodes", archive_states=checks["states"],
                        seen_text_keys=checks["seen_text_keys"], seen_text_check=seen_text,
                        box_key_mismatches=len(checks["box_key_mismatches"]), removed=removed, **flags)
    with open(os.path.join(building, "config.json"), "w") as f:
        json.dump(stored, f, indent=1)
    os.rename(building, target)
    out = {**inner["cut"], **links, "commit": commit}
    log_info(f"phase 1 {target}: {out}", parameters=parameters)
    return out


# ------------------------------------------------------------------ commands

def run_dir(*, parameters: dict, env_name: str, run: str) -> str:
    return search_run(parameters=parameters, env=env_name, run=run)


@click.command()
@click.option("--env", "env_name", required=True, type=click.Choice(["web", "android"]))
@click.option("--run", "run_name", required=True, help="A finished search run (read only).")
def verify(env_name, run_name):
    """Rebuild a whole tree's novelty archive from its nodes and compare it with the one the search saved."""
    parameters = load_parameters()
    directory = run_dir(parameters=parameters, env_name=env_name, run=run_name)
    expansions = expansion_summaries(directory=directory)
    if len(expansions) != committed_expansions(directory=directory) or \
            sum("parent" in r for r in read_rows(os.path.join(directory, NODES_FILE))) != \
            committed_nodes(directory=directory):
        raise click.ClickException(f"{directory} has rows past its last commit")
    archive, checks = rebuild_archive(directory=directory, config=read_config(directory=directory),
                                      env_name=env_name, expansions=expansions, parameters=parameters)
    with tempfile.TemporaryDirectory(dir=parameters["tmp_dir"]) as tmp:
        archive.save(directory=tmp)
        differences = archive_differences(a=os.path.join(directory, ARCHIVE_DIR), b=tmp)
    out = {"expansions": len(expansions), **{k: v for k, v in checks.items() if not k.endswith("mismatches")},
           "size_mismatches": len(checks["size_mismatches"]), "first_size_mismatches": checks["size_mismatches"][:5],
           "box_key_mismatches": len(checks["box_key_mismatches"]), "differences": differences}
    log_info(f"verify {directory}: {out}", parameters=parameters)
    if differences or checks["size_mismatches"]:
        raise click.ClickException(f"{directory}: the archive rebuilt from the nodes is not the stored one")
    click.echo(f"verify_ok {env_name} {run_name}: the rebuilt archive equals the stored one "
               f"({checks['states']} states, {checks['seen_text_keys']} seen text keys, sizes right after all "
               f"{len(expansions)} expansions)")


@click.command()
@click.option("--env", "env_name", required=True, type=click.Choice(["web", "android"]))
@click.option("--source_run", required=True, help="The random tree phase 1 is cut from (not changed).")
@click.option("--name", required=True, help="The interleaved tree's (final run's) name.")
@budget_options
def prefix(env_name, source_run, name, random_first_s, typing_max_s, total_s):
    """Build phase 1 (nothing to do if it is there)."""
    parameters = load_parameters()
    runs = phase_runs(name=name)
    target = run_dir(parameters=parameters, env_name=env_name, run=runs["prefix"])
    if os.path.exists(target):
        click.echo(f"phase 1 {runs['prefix']} is already built")
        return
    out = make_prefix(source=run_dir(parameters=parameters, env_name=env_name, run=source_run), target=target,
                      env_name=env_name, budget=random_first_s, parameters=parameters)
    click.echo(f"phase 1 {runs['prefix']} built: {out}")


def plan_phase(*, env_name: str, source_run: str, name: str, phase: str, random_first_s: float, typing_max_s: float,
               total_s: float, parameters: dict) -> dict:
    """What scripts/slurm/search.sh is to run for a phase: {"action": "run", run, expander, the state flags,
    max_expansions, extra (further run_search.py flags)}, or {"action": "done", "reason"} if the phase is finished.
    Everything but the expander and the budget is the source tree's own config. Phase 3's budget is what the whole
    tree may still use once phase 2 has finished, so it is the same on every resume."""
    runs = phase_runs(name=name)
    dirs = {k: run_dir(parameters=parameters, env_name=env_name, run=v) for k, v in runs.items()}
    if not os.path.exists(os.path.join(dirs["prefix"], "config.json")):
        raise click.ClickException(f"phase 1 ({runs['prefix']}) is not built: run the prefix command")
    config = read_config(directory=dirs["prefix"])
    if config["cut"]["source"] != source_run or config["cut"]["budget"] != random_first_s:
        raise click.ClickException(f"{runs['prefix']} is the cut {config['cut']['source']} at "
                                   f"{config['cut']['budget']}, not {source_run} at {random_first_s}")
    state, why = phase_state(directory=dirs[phase])
    if state == "finished":
        return {"action": "done", "reason": why}
    if phase == "typing":
        source, budget = runs["prefix"], min(typing_max_s, total_s - used_budget(directory=dirs["prefix"]))
    else:
        typing_state, typing_why = phase_state(directory=dirs["typing"])
        if typing_state != "finished":
            raise click.ClickException(f"phase 2 ({runs['typing']}) is {typing_state} ({typing_why}): phase 3 starts "
                                       f"from its finished tree")
        source, budget = runs["typing"], round(total_s - used_budget(directory=dirs["typing"]), 3)
    if budget <= 0:
        raise click.ClickException(f"no budget left for phase {phase} ({budget} s)")
    if state == "unfinished":
        stored = read_config(directory=dirs[phase])
        if stored.get("from_run") != source or stored.get("budget") != budget:
            raise click.ClickException(f"{runs[phase]} was started from {stored.get('from_run')} with budget "
                                       f"{stored.get('budget')}, now {source} and {budget}")
    expander = EXPANDER_OF[phase]
    extra = (f"--from_run {source} --budget_metric {METRIC} --budget {budget!r} "
             f"--saturation_patience {config['saturation_patience']} --seed {config['seed']} "
             f"--{expander}_steps {config['k_steps']} --{expander}_node_threshold {config['node_threshold']!r}")
    return {"action": "run", "run": runs[phase], "expander": expander, "max_expansions": config["max_expansions"],
            "image_embedder": config["image_embedder"], "text_embedder": config["text_embedder"],
            "novelty_scorer": config["novelty_scorer"], "extra": extra}


@click.command()
@click.option("--env", "env_name", required=True, type=click.Choice(["web", "android"]))
@click.option("--source_run", required=True)
@click.option("--name", required=True)
@click.option("--phase", required=True, type=click.Choice(PHASES))
@budget_options
def plan(env_name, source_run, name, phase, random_first_s, typing_max_s, total_s):
    """Print a phase's launch as plan_<key>=<value> lines (read by scripts/slurm/search_interleaved.sh)."""
    parameters = load_parameters()
    out = plan_phase(env_name=env_name, source_run=source_run, name=name, phase=phase, random_first_s=random_first_s,
                     typing_max_s=typing_max_s, total_s=total_s, parameters=parameters)
    for key, value in out.items():
        click.echo(f"plan_{key}={value}")


@click.command()
@click.option("--env", "env_name", required=True, type=click.Choice(["web", "android"]))
@click.option("--source_run", required=True)
@click.option("--name", required=True)
@budget_options
def report(env_name, source_run, name, random_first_s, typing_max_s, total_s):
    """Where the interleaved tree is: each phase's state, and the furthest tree's expansions, nodes and wall seconds
    by phase, checked against the budgets and against the earlier phases' own trees."""
    parameters = load_parameters()
    runs = phase_runs(name=name)
    dirs = {k: run_dir(parameters=parameters, env_name=env_name, run=v) for k, v in runs.items()}
    states = {k: phase_state(directory=d) for k, d in dirs.items()}
    furthest = next((k for k in ("random", "typing", "prefix") if states[k][0] != "missing"), None)
    if furthest is None:
        raise click.ClickException(f"none of {list(runs.values())} exists")
    n = committed_expansions(directory=dirs[furthest])
    expansions = expansion_summaries(directory=dirs[furthest], limit=n)
    nodes = node_rows(directory=dirs[furthest])
    out = {"name": name, "furthest": runs[furthest], "states": {runs[k]: list(v) for k, v in states.items()},
           "expansions": n, "nodes": len(nodes), "phases": [], "problems": []}
    # where each phase starts in the furthest tree: a fork starts at its source's committed expansions
    bounds, source = [0], "prefix"
    for k in ("typing", "random"):
        if states[k][0] == "missing":
            break
        stored = read_config(directory=dirs[k])
        if stored.get("from_run") != runs[source] or \
                stored["from_expansions"] != committed_expansions(directory=dirs[source]):
            out["problems"].append(f"{runs[k]} starts at expansion {stored.get('from_expansions')} of "
                                   f"{stored.get('from_run')}; {runs[source]} has "
                                   f"{committed_expansions(directory=dirs[source])}")
        bounds.append(stored["from_expansions"])
        source = k
    bounds.append(n)
    limits = {"random 1": random_first_s, "typing": typing_max_s, "random 2": None}
    for label, a, b in zip(limits, bounds[:-1], bounds[1:]):
        part = expansions[a:b]
        used = sum(e[METRIC] for e in part)
        made = [c for e in part for c in e["children"]]
        phase = {"phase": label, "expansions": len(part), METRIC: round(used, 1), "hours": round(used / 3600, 2),
                 "new_nodes": len(made), "steps": sum(e["steps"] for e in part),
                 "typing_steps": sum(e["typed"] for e in part),
                 "expanders": sorted({e["expander"] for e in part}),
                 "restores": {r: sum(e["restore"] == r for e in part) for r in sorted({str(e["restore"]) for e in part})}}
        out["phases"].append(phase)
        expected = {"random 1": {"random"}, "typing": {"vlm_typing_only"}, "random 2": {"random"}}[label]
        if part and set(phase["expanders"]) != expected:
            out["problems"].append(f"{label}: expanders {phase['expanders']}")
        # a phase may pass its limit only by its last expansion (the budget stop keeps the one that crosses it)
        if limits[label] is not None and part and used - part[-1][METRIC] >= limits[label]:
            out["problems"].append(f"{label}: {used:.0f} s before its last expansion already reached "
                                   f"{limits[label]:.0f} s")
    total = sum(e[METRIC] for e in expansions)
    out["total"] = {METRIC: round(total, 1), "hours": round(total / 3600, 2), "budget": total_s}
    if expansions and total - expansions[-1][METRIC] >= total_s:
        out["problems"].append(f"the tree reached its {total_s:.0f} s before its last expansion")
    flags = {f: sum(bool(r["flags"].get(f)) for r in nodes.values()) for f in UNSELECTABLE_FLAGS}
    out["flags"] = flags
    # the earlier phases' own trees are the furthest tree's first expansions and nodes
    for k in ("prefix", "typing"):
        if k == furthest or states[k][0] == "missing":
            continue
        m = committed_expansions(directory=dirs[k])
        theirs = expansion_summaries(directory=dirs[k], limit=m)
        if [dict(e, candidates=None) for e in theirs] != [dict(e, candidates=None) for e in expansions[:m]]:
            out["problems"].append(f"{runs[k]}'s expansions are not the first {m} of {runs[furthest]}")
        mine = [r for r in read_rows(os.path.join(dirs[furthest], NODES_FILE)) if "parent" in r]
        made = [r for r in read_rows(os.path.join(dirs[k], NODES_FILE)) if "parent" in r]
        if made != mine[:len(made)]:
            out["problems"].append(f"{runs[k]}'s nodes are not the first {len(made)} of {runs[furthest]}")
    click.echo(json.dumps(out, indent=1))
    log_info(f"interleaved {name}: {'no problems' if not out['problems'] else out['problems']}", parameters=parameters)
