# ICML Review: "Why So In-Curious? A Critical Analysis of VLMs for Exploration"

Reviewed from the page only: the full main text (Sections 1-11) and Appendices A-B.

## 1. Summary

The paper asks whether a VLM is worth its inference cost as the action policy inside a Go-Explore-style archive search. It holds the search fixed (novelty-based node selection, 20-step expansions, 69-hour wall-clock cap, saturation stop) and swaps the explorer: uniform random (no typing) against Gemma-4-31B, Qwen3-VL 4B/8B/32B and Gemini 3.8 Flash, on Pokémon Red, Link's Awakening, WebVoyager and AndroidWorld.

Claims:
1. Random reaches more ground-truth states per tree (2.2-3.0x tiles, 5.2-10.4x URLs, 1.2-1.4x Android activity states).
2. Tree-trained world models track data volume, not explorer, and none changes task success.
3. Tasks annotated from random trees cover held-out tasks as well or better.
4. PAE-style LoRA fine-tuning does not separate explorers.
5. The exception is typing on the web.

Conclusion: random should be the default baseline and should be scaled first.

## 2. Strengths

- The question is the right one (a VLM hour against a random hour), and the baseline is one the VLM-exploration literature under-reports.
- The explorer is swapped inside one shared search, on four environments including the live web and Android. This is a cleaner design than most papers in the area.
- Coverage gaps in Table 1 are large (2-5x) and consistent across four VLMs including an API model. Seed noise is unlikely to explain them.
- The draft is unusually candid: Section 7 calls itself the weakest, Section 10 lists the main threats, and the Link's Awakening failure is reported.
- The cost accounting (tokens, USD, GPU-hours) and the typing attribution (Table 5) are useful ideas.
- The arithmetic I could check (ratios, Table 2 means, marginal costs) is internally correct.

## 3. Weaknesses

**W1. The "identical budget" is an implementation benchmark, not a property of VLMs (major, near-fatal for the headline).**
Every result depends on VLM throughput, and that throughput is a design choice of this one harness.
- Section 9 says a 20-step expansion needs "roughly 60 calls", about 3 calls per step, each with about 340 output tokens "including reasoning", apparently issued serially.
- No leaner VLM explorer is tried: one call per step, no reasoning, a 20-action chunk per call, or many environments batched against one server.
- Any of these could plausibly change expansions per hour by 5-20x, and the largest gap in the paper is about 5x.
- Each VLM arm gets "one prompt" and no throughput tuning. The claim "VLM exploration does not pay for itself" is therefore "our VLM explorer configuration does not pay for itself".
- The random arm is also unoptimised: 0.8 min for 20 emulator steps is overhead, not "the environment's own speed".

**W2. The budget is not actually identical, and the stopping rule is treated asymmetrically (major).**
- Section 3.4 says Pokémon Red random trees finish "3,049 to 7,580 expansions before saturating", so they did not run 69 hours.
- Table 6's "minutes per expansion" equals 69 h divided by expansions for every row (4140/5412 = 0.77). It is derived, not measured, and is wrong for any run that saturated.
- In Link's Awakening random saturates at 174 expansions and loses (0.113 against 0.296). The authors then rerun only the random arm for 7,500 expansions with the stop removed and report a win (0.433).
- That is a post-hoc protocol change for one arm after seeing the result. The VLM arms get no retuning, and "a fraction of the VLM budget" is never quantified.
- If random saturates in Red as well, "scale random" cannot mean more time. Either the rule is broken everywhere, or random has a ceiling. The paper needs one pre-specified rule for all arms.

**W3. Two of the four downstream "findings" are uninformative nulls, yet they are counted in the abstract and conclusion (major).**
- World models: "No world model beats copying in pixels" (26.6 against 19.8 for copy). Two of the models are also below copy on similarity (0.704 and 0.686 against 0.71-0.72).
- Success of 17.2-18.3 out of 40 with per-run spread of 15-20 and one agent seed per tree cannot detect anything.
- Skill acquisition: "An adapter is statistically a re-roll of the base agent", with n = 1-3 adapters per arm.
- The conclusion nonetheless says random "trains world models that are as good ... and supports skill acquisition equally well". "Equally useless under our learners" is not "as good". Section 10 concedes this; the abstract does not.

**W4. "Data volume explains prediction quality" is contradicted by Table 2 (major).**
- At roughly 10k transitions the three VLM rows are 0.704 (Gemma cut), 0.686 (Gemini) and 0.713 (Qwen). That is a 0.027 spread at matched size.
- The full-versus-matched random effect attributed to volume is smaller: 0.753 against 0.732, or 0.021.
- Random and Gemma "tie" on similarity (0.732 against 0.729) but differ on pixel error (32.3 against 35.7).
- The introduction says Gemini is "statistically indistinguishable" at matched size, but no test involving Gemini is reported.
- The p-values come from a different protocol ("encoder held fixed") than Table 2 (end to end).
- Table 2 has no variances, and the subsampling method (prefix or uniform) is unstated.

**W5. The task-coverage metric is confounded by proposal count (major).**
- Coverage@8 is a maximum over retrieved proposals. Random web trees yield 744 proposals against 154 for Gemma.
- More draws raise the best match mechanically. There is no control that matches the number of proposals.
- The judge is Gemma, which is also an explorer and an annotator, and it has no human validation. Section 7 reports judge precision of 0.57-0.62.
- Pokémon Red (0.575 against 0.545) is about 1 task of 40. Android (0.016 against 0.021) is about 1 task of 76, and typing Gemma is nominally ahead there.
- Only the web supports "as well or better", so "three of four environments" overstates it.
- With-typing Gemma does not improve web coverage (0.042 against 0.041) even though the paper says typing is essential. That suggests the metric is insensitive.

**W6. State counts are questionable measures of useful exploration (major).**
- The five random web seeds sum to about 51k URLs and their union is 43k. Random URLs are almost all unique per seed, which is the signature of long-tail query-string and pagination variants.
- The lead shrinks from 5.2x on URLs to 2.0x on page skeletons. The abstract headlines the most flattering measure.
- Pokémon event flags are "nearly empty for all explorers", so nobody makes progress and tiles measure local diffusion around the start scenes.
- No task-relevant coverage is reported, such as the share of states on successful test trajectories that a tree contains.

**W7. The per-step efficiency claim is unsupported (minor-major).**
"1.4 / 0.49 / 0.36 tiles per expansion" are averages over trees of 632, 1,507 and 5,412 expansions. With diminishing returns, shorter trees look more efficient. No coverage-against-expansions curves are shown.

**W8. The typing exception is thinly evidenced and uses a straw-man baseline (major).**
- Table 5 compares one tree against one tree with no variance, although seeds barely overlap.
- "93% of benchmark tasks require typing" is in fact "the agent typed in 93%". That is behaviour, not necessity.
- The web world-model advantage is a comparison of below-copy models (Section 5.3: "too weak to support a downstream success comparison"). Random trees contain zero typing transitions, so the result is true by construction.
- Random with typing (strings sampled from on-screen text or a word list) costs nothing and is missing. The hybrid the paper itself recommends is "pending".

**W9. Abstract and introduction overreach on models, and the draft is incomplete (major for submission).**
- "Five VLM explorers ... follow the data through four downstream uses" does not match the tables. Qwen 4B/8B appear only in A3. Gemini is absent from task coverage on three environments. The with-typing arm is absent from Table 1.
- "More states ... for every VLM we tested" is unsupported for the 4B and 8B models.
- Appendix B lists outstanding core results, and the citations are flagged as unverified.

**W10. Statistics and inconsistencies (minor-major).**
- Tables 1 and 3 have no intervals. The Welch tests use n = 5 and are uncorrected across metrics.
- Qwen-32B and Gemini both have exactly 632 Pokémon Red expansions.
- Test-set sizes are inconsistent: web 289, 429 and 204; Android 76 and 115; Pokémon Red 40 and 49.
- The introduction says a VLM expansion takes "2 to 8 minutes"; Table 6 shows about 15 minutes on Android.
- Per-tree Gemini costs imply about 1,818 USD against the stated 1,710 USD.
- A "greedy" evaluation flips 9.5-25% of tasks between runs, and this is not explained.

**W11. Novelty and related work (major).**
- That random actions plus an archive are strong is the Go-Explore result. Burda et al. is the large-scale precedent for humble baselines. The delta here is an empirical cost comparison.
- Intelligent Go-Explore (Lu et al., 2024) claims the opposite and must be confronted.
- LLM-exploration analyses are missing (Krishnamurthy et al., 2024, among others).
- Most importantly, the GUI-testing literature is missing. Random "monkey" exploration beating model-based explorers on Android coverage is a well-known finding (Choudhary et al., 2015; DroidBot, Stoat, Humanoid).
- Count-based and RND baselines, and learned cheap policies, are absent.

## 4. Questions for the authors

1. How many environment workers and concurrent requests does each VLM arm use? What are tokens per second and GPU utilisation? Why three calls per step?
2. Which random runs in each environment ended by saturation, and at what wall-clock time?
3. Was the saturation override for Link's Awakening decided before or after seeing Table 3? What happens to the VLM arms under the same override?
4. What is coverage@8 when every tree is subsampled to the same number of proposals?
5. How are the "matched" transition sets drawn?
6. Does any explorer reach states that lie on successful test-task trajectories at a higher rate?
7. How were the thresholds and novelty features tuned, and with which explorer?
8. Why do the test-set sizes differ across sections?

## 5. Missing experiments, ranked by effect on my score

1. **Throughput-optimised VLM explorer.** One call per step without reasoning, or 20-action chunks, with batched parallel environments, on Red and the web with 3 seeds.
2. **Cost-matched scaling.** N parallel random explorers on the hardware or dollar cost of one VLM tree, plus coverage against expansions, hours and dollars as curves for all arms.
3. **Random with typing, and the hybrid.** Strings from on-screen text or a dictionary, and the interleaved random plus typing-only VLM tree, with 3 seeds on the web.
4. **Proposal-count-matched task coverage,** with human validation of about 200 judge scores.
5. **Task-relevant and depth coverage.** Overlap with states on successful test trajectories, and the maximum depth or progress reached.
6. **One pre-registered stopping rule** applied to all arms on all four environments.
7. **A downstream learner that works.** For example, a world model that beats copy in Red, or retrieval of tree trajectories as in-context demonstrations. Otherwise drop Sections 5 and 7 from the claims.
8. **Search-variant ablations** (no archive, other prompts) and at least one stronger frontier model.

## 6. Scores

- **Overall: 2 (Reject).** The coverage finding is real and worth publishing, but the headline depends on an untuned VLM pipeline and a budget that is not actually matched. Two of the four pillars are nulls from broken learners, and the draft is self-declared incomplete.
- **Confidence: 4**
- **Soundness: 2**
- **Presentation: 3** (clear and candid, but unfinished and internally inconsistent)
- **Significance: 2** (would be 3 with W1 and W2 fixed)
- **Originality: 2**

## 7. The five changes that would most raise my score

1. Show the result survives a throughput-tuned VLM explorer, and report curves against steps, hours and dollars instead of one 69-hour point.
2. Fix the budget and stopping rule: one rule for all arms, measured wall-clock per run, and no arm-specific post-hoc reruns.
3. Control task coverage for proposal count and validate the judge. Add a task-relevant state metric alongside raw URL and tile counts.
4. Add random with typing and the hybrid with seeds, and state the exception as "the agent types in 93% of tasks".
5. Cut the claims to what the evidence carries. Demote world-model success and skill acquisition to "uninformative under our learners", remove them from the abstract's list of findings, restrict the model claims to the arms actually reported, and complete the related work (Go-Explore variants with foundation models, the GUI monkey-testing literature).
