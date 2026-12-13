# ORBIT — Architecture

See [RESEARCH.md](RESEARCH.md) for the "why." This is the "how": every
file, what it owns, and how a request flows through the system.

## The funnel

```
Retrieval            Context Inference         Scoring                   Re-rank
──────────           ──────────────────        ───────────────────      ─────────────────
Two-Tower model  →    A: interest drift     →   Multi-task ranker   →    Hard filter:
+ FAISS ANN           (JSD + attention)         (6 heads, shared         never re-show an
index                 B: intent (GMM)            trunk)                  already-watched
~1,500 videos                                   Satisfaction net         video_id
  → ~200                                        S(u,v) formula       →   (D & R terms folded
candidates                                      combines everything      into greedy assembly)
```

Entry point: `OrbitFunnel.recommend(user, k)` in `orbit/pipeline/funnel.py`.

## Package layout

```
orbit/
  data/
    schema.py          User / Video / Interaction dataclasses — the one
                        shape every other module agrees on
    simulator.py        Zero-cost, zero-network statistically-grounded
                        environment (see RESEARCH.md §4)
    loaders.py           Real-data bridge: KuaiRec CSVs -> the same schema
  embeddings/
    two_tower.py         Retrieval model: user tower + item tower,
                        in-batch sampled-softmax training + periodic
                        hard-negative mining (RESEARCH.md §5.1)
    content_encoder.py   Research Problem D: gated multimodal fusion +
                        contrastive training on near-duplicate groups
  modules/                Research Problems A, B, C, E, F — see RESEARCH.md
    interest_adapter.py        (A)
    intent_classifier.py       (B)
    repetition_guard.py        (C)
    satisfaction_model.py      (E)
    cold_start.py              (F)
  ranking/
    multitask_ranker.py   Late-stage ranker: shared trunk + 6 heads
                        (watch_ratio, like, share, comment, follow, skip),
                        uncertainty-weighted multi-task loss + a same-
                        session BPR pairwise auxiliary loss (RESEARCH.md §5.2)
    scoring.py             S(u,v): the six-term formula, wired to every
                        module above
  retrieval/
    ann_index.py           FAISS IVF index over item-tower embeddings
                        (brute-force NumPy fallback if FAISS isn't installed)
  pipeline/
    train_all.py           Offline training orchestration: simulate logs
                        (uniform-random exposure, unbiased by design) ->
                        train every component
    funnel.py               OrbitFunnel: composes everything into
                        recommend() / rank_candidates() / record_feedback()
  eval/
    metrics.py              NDCG, Recall@K, entropy, Gini
    offline_eval.py         ORBIT vs. popularity-baseline comparison on
                        held-out users, oracle-relevance-labeled
    weight_tuning.py        Optuna Bayesian optimization of the 6 S(u,v) weights
    off_policy.py            Counterfactual (IPS / doubly robust) policy
                        value estimation from logged data alone, no oracle
                        (RESEARCH.md §5.3)

dashboard/app.py          Streamlit dashboard (5 tabs — see below)
scripts/run_demo.py       CLI walkthrough, no browser needed
scripts/download_real_data.sh   Manual instructions for real datasets
tests/                     52 tests; several are regression tests for
                        real bugs found while building this (see below)
```

## How a request actually flows (`OrbitFunnel.recommend`)

1. **Cold-start check** (`_query_vector`): if the user has fewer
   interactions than `warm_threshold`, their query vector is bootstrapped
   from a Thompson-Sampling-selected behavioral cluster centroid instead
   of their (near-empty) real interest vector.
2. **Retrieval**: the query vector goes through the two-tower user tower,
   then an ANN search over the pre-computed item-tower embeddings of the
   whole catalog returns `retrieval_k` (default 200) candidates.
3. **Hard filter**: candidates already in this session's watch history are
   dropped before anything else runs.
4. **Context inference**: the drift detector blends long/short-term
   interest; the session attention encoder produces a session vector; the
   intent GMM (once ≥3 swipes have happened) produces a soft distribution
   over {learn, relax, discover, find}.
5. **Ranking**: every remaining candidate is scored by the multi-task
   ranker (watch-ratio, like, share, comment, follow, skip predictions)
   and the satisfaction net (predicted regret).
6. **Scoring + re-rank**: `assemble_ranked_list` in `scoring.py` greedily
   builds the final top-k, recomputing the diversity (`D`) term against
   whatever's already been picked at each step — this *is* the re-ranking
   stage, not a separate pass.

## Training (`OrbitFunnel.build`)

`train_all.py::simulate_training_logs` generates sessions with **uniform
random video exposure** — not the untrained model's own (nonexistent)
policy — specifically because unbiased logs are what let the offline
evaluation in step 7 below be trustworthy rather than circular (this is
also why the real KuaiRand dataset exists: see RESEARCH.md).

From those logs:
1. Two-tower: positive pairs = watch_ratio > 0.5, in-batch sampled softmax.
2. Multi-task ranker: mini-batch training + early stopping on the mean of
   all six raw validation losses (see "Bugs found" below for why both of
   those details matter).
3. Satisfaction net: MLP, BCE loss against the simulator's `regretted` label.
4. Intent model: GMM fit unsupervised, calibrated on a held-out-from-
   evaluation labeled slice.
5. Cold-start bandits: initialized empty, warmed up live per new user.
6. Item-tower embeddings are pre-computed once and indexed with FAISS.
7. `eval/offline_eval.py::run_comparison` scores ORBIT against a
   popularity-only baseline on a *third* slice of users, untouched by
   both training and intent calibration, after a short warm-up (an
   oracle with zero signal is not a fair test of *any* personalized
   method — see the regression test below for what happens if you skip
   the warm-up).
8. `eval/off_policy.py::run_off_policy_comparison` re-estimates ORBIT's
   value a second way — from logged swipes alone, with no oracle
   relevance label — using inverse propensity scoring and doubly robust
   estimation (RESEARCH.md §5.3). This is the honest version of step 7:
   a real deployment never has an oracle, only logs.

## Bugs found while building this (and why they're left documented)

Real projects have these; pretending otherwise would be the less
credible choice. Each is pinned by a regression test so it can't come
back silently:

- **Near-duplicate videos weren't actually near-duplicates.** An earlier
  version of `simulator.py` assigned a video's category independently of
  whether it belonged to a "near-duplicate" group, so group members could
  end up in unrelated categories with near-zero or negative cosine
  similarity. Fixed by building duplicate groups category-first.
  (`tests/test_simulator.py::test_near_duplicate_videos_have_similar_embeddings`)
- **GaussianMixture.predict_proba could return a row summing to ~2.0, not
  1.0**, on near-zero-variance standardized features, silently breaking
  `context_term`'s assumed `[0,1]` bound. Fixed with higher `reg_covar`
  plus an explicit renormalization in `IntentInferenceModel.predict_proba`.
  (`tests/test_modules.py::test_intent_probabilities_always_sum_to_one`)
- **The multi-task ranker's watch-ratio head collapsed to predicting the
  dataset mean** for every input under full-batch training, while the
  five binary heads trained fine — classification-task gradients
  dominated the shared trunk every step, with no stochasticity for the
  regression signal to win out. Fixed with mini-batch training + early
  stopping on combined validation loss (the binary heads' overfitting and
  the regression head's slow convergence needed different stopping
  points, which one fixed epoch count couldn't give both).
  (`tests/test_ranking.py::test_ranker_avoids_watch_ratio_collapse`)
- **The soft repetition penalty wasn't enough to stop an exact repeat.**
  `R` reaching its maximum value (1.0) still wasn't enough to outweigh a
  strong `I`/`C` match, so the same video_id got recommended twice in one
  session. Fixed with a hard "already seen this session" filter ahead of
  scoring — near-duplicates are a scoring trade-off, exact repeats aren't.
  (`tests/test_pipeline.py::test_recommend_never_repeats_an_already_watched_video`)
- **The first version of the offline comparison had ORBIT losing to a
  popularity-only baseline.** The oracle relevance label was computed
  under a fixed `intent="discover"` — which specifically *inverts* the
  normal preference for familiar categories — while the ranker being
  graded started the session cold (zero swipes, no way to know the
  intent). Fixed by matching the oracle's intent to the session's real
  intent and giving every method a short warm-up before judging it.
  (`tests/test_pipeline.py::test_orbit_beats_popularity_baseline_on_ndcg`)

## Dashboard tabs (`dashboard/app.py`)

1. **Overview** — the funnel diagram, the "why people keep scrolling"
   table, and this run's headline numbers.
2. **Live Session** — step through swipes one at a time: per-candidate
   score breakdown (waterfall chart), intent radar, drift weight, session
   log table.
3. **Neural Networks** — ranker architecture diagram with learned
   per-task weights, multimodal gate weights, cold-start bandit posterior.
4. **Research Problems** — A-F, each with its method and this run's
   measured result.
5. **Offline Evaluation** — ORBIT vs. popularity bar charts, a live
   Optuna weight-tuning run, and an off-policy (IPS / doubly robust)
   counterfactual value estimate with bootstrap confidence intervals.

## Extending this

- **Add a new signal to the ranker**: add a column to
  `build_ranker_features`, bump `INPUT_DIM`, add a head + task name in
  `MultiTaskRanker`/`TASKS`, add its loss term in `multitask_loss`.
- **Add a new term to S(u,v)**: write a `..._term(...)` function in
  `scoring.py` with the same `[0,1]`-normalized contract as the existing
  six, add it to `DEFAULT_WEIGHTS` and the weighted sum in `score()`.
- **Swap in real data**: `scripts/download_real_data.sh` +
  `orbit/data/loaders.py::load_kuairec` — read that module's docstring
  first, it's explicit about which fields are real vs. necessary proxies
  on real data.
