# ORBIT — Research Notes

This document is the "why," not the "how" (see [ARCHITECTURE.md](ARCHITECTURE.md)
for that). It covers why short-video feeds are as engaging as they are,
the six research problems this project investigates, the scoring formula
that ties them together, and where I drew the line between "build it"
and "simulate it."

## 1. Why people keep scrolling through Reels/TikTok/Shorts

| Concept | Explanation |
|---|---|
| Personalization | Content matches the viewer's interests |
| Novelty | Every swipe introduces something different |
| Curiosity | The next video is an unresolved, cheap-to-resolve question |
| Infinite scrolling | The interface has few natural stopping points |
| Low cognitive effort | Watching another video takes almost no effort |
| Social validation | Likes, comments and shares are social feedback |
| Immediate gratification | Entertainment is available almost instantly |
| Habit formation | Repetition turns the behavior automatic |

None of this is a secret — it's well covered in Meta's own engineering
posts, in the Monolith and HSTU papers' framing of "engagement
optimization," and in reporting on the industry generally. What's less
discussed is that several of these levers (infinite scroll, autoplay,
notification timing) are no longer just a product-design debate. In
March 2026 a Los Angeles jury found Meta and Google **negligent for
addictive design** in the first bellwether trial of ~2,000 pending social-
media-addiction cases, specifically over infinite scroll, autoplay and
notification patterns — not content. That's the backdrop this project is
built against: **the goal here is a feed people are glad they used, not
one they regret and can't put down.** Concretely, that means:

- The objective this project optimizes for is **predicted satisfaction,
  discounted by predicted regret** (Research Problem E), not raw
  engagement or session length.
- No dark-pattern mechanics (streaks, fake scarcity, randomized reward
  schedules tuned to intermittent-reinforcement psychology) are
  implemented anywhere in this codebase, on purpose.
- The six problems below are about *understanding the user correctly*,
  not about *maximizing time-on-app*.

## 2. Six research problems

### A. Real-time interest adaptation
*"You usually watch programming videos, but today you're into travel —
recognize that without permanently rewriting the whole profile."*

Two mechanisms, both checked against the simulator's hidden mood-shift
ground truth:
- A **Jensen-Shannon divergence** drift detector over a sliding window of
  watched categories, gating a blend between long-term and session
  interest (`orbit/modules/interest_adapter.py::DriftDetector`).
- A **Transformer self-attention** session encoder over recent watch
  history, weighted by watch-ratio (`SessionAttentionEncoder`), feeding
  the ranker directly.

### B. Intent-aware recommendations
*"Does the user want to learn, relax, discover, or find something
specific?"*

No platform gets this label handed to it — it's inferred from behavior:
skip rate, mean watch-ratio, rewatch rate, and **watch-ratio-weighted**
topic entropy (not raw exposure entropy, which reflects the logging
policy, not the user — see the comment in `extract_session_features`).
A Gaussian Mixture Model clusters sessions unsupervised; a small
calibration slice (not the evaluation slice) names each cluster by
majority vote, the same way a product team might run a small user survey
to attach human-readable names to a behavioral segment.
**Held-out accuracy ≈ 45-55%** against 25% random baseline (4 intents) —
see the dashboard's Research Problems tab for this run's number.

### C. Repetition detection
*"Different creators keep reposting the same trend — stop showing me five
versions of it."* Two mechanisms: recency-weighted cosine similarity
against the user's own history (the `R` term below), and **Maximal
Marginal Relevance** (Carbonell & Goldstein, SIGIR 1998) to break up
near-duplicate clusters *within* one ranked batch (the `D` term).

### D. Multimodal understanding
*"Understand the actual content through visuals, speech, music, captions."*
A **Gated Multimodal Unit** (Arevalo et al., 2017) learns how much to
trust each modality per video rather than averaging them blindly,
trained with a contrastive objective: near-duplicate videos should map
close together in embedding space, different categories should map far
apart (`orbit/embeddings/content_encoder.py`). The three modality
extractors are a documented stand-in for real CLIP/Whisper/text-embedding
calls — this project has no raw video frames to run those on, but the
fusion head downstream is real, trained, and architecture-agnostic to
where the modality vectors came from.

### E. Long-term satisfaction prediction
*"Will the user still think this was worth it after the session ends?"*
Deliberately **not** the same question as predicted watch-ratio — the
simulator's `regretted` label is a function of binge length and content
quality, constructed to be independent of watch-ratio, specifically so a
model can't cheat by copying it. A small MLP predicts P(regret) from
rolling engagement features; **held-out AUC ≈ 0.63-0.68** against a 0.50
random baseline. Its output directly discounts the `Q` term below.

### F. Cold-start intelligence
*"Give a brand-new user something relevant on swipe one."* K-means over
the population's long-term interest vectors produces behavioral
clusters; **Thompson Sampling** (a Beta-Bernoulli bandit, per Chapelle &
Li, NeurIPS 2011) explores over those clusters for a specific new user,
converging toward whichever cluster that user actually responds to
faster than a fixed epsilon-greedy or UCB schedule would in this regime.

## 3. The ORBIT scoring formula

```
S(u, v) = 0.30·I + 0.25·Q + 0.20·C + 0.15·N + 0.10·D − 0.20·R
```

| Term | Meaning | Source |
|---|---|---|
| `I` | Interest match — drift-adjusted category affinity + taste cosine similarity | Problem A |
| `Q` | Predicted quality — ranker's predicted watch-ratio, discounted by predicted regret | Multi-task ranker + Problem E |
| `C` | Context/intent fit — soft-blended alignment score per inferred intent | Problem B |
| `N` | Novelty — upload recency + topical variety within the session | — |
| `D` | Within-batch diversity — max similarity to already-selected items (MMR's mechanism) | Problem C |
| `R` | Repetition penalty — recency-weighted similarity to the user's own history | Problem C |

Every term is normalized to roughly `[0, 1]` before weighting
(`orbit/ranking/scoring.py`), so the weights are directly comparable and
tunable — see `orbit/eval/weight_tuning.py`, which re-fits all six with
Bayesian optimization (Optuna, TPE sampler) against held-out NDCG+Recall
instead of leaving them as a hand-picked guess. The hand-picked values
above are kept as the shipped default; the dashboard's "Tune weights"
button shows what Bayesian optimization finds instead, for comparison.

**A hard rule sits in front of this formula, not inside it**: a video the
user already watched this session is filtered out before scoring, full
stop (`orbit/pipeline/funnel.py`). An earlier version relied on the soft
`R` penalty alone and it was *not* enough — a strong enough `I`/`C` match
could still outscore a repeat. That's a useful lesson on its own: soft
scoring penalties are for trade-offs (near-duplicates, topic repetition);
exact re-shows are a hard constraint, not a trade-off.

## 4. Why a simulator, not real user tests

Three deliberate choices, in order:

1. **No recruiting real people as test subjects.** Phase "ask 30 friends
   to swipe" from an earlier draft of this plan was dropped — a
   simulated, statistically-grounded environment is both more ethical
   (no one's real attention is being spent as a lab rat) and more useful
   for research, because every label is known.
2. **No live download of KuaiRec/KuaiRand inside this build.** Both are
   real, citable datasets — `orbit/data/loaders.py` implements a real
   KuaiRec -> ORBIT-schema loader, tested against a fixture matching the
   dataset's documented column schema — but actually fetching the files
   needs a network path this project's own CI/sandbox didn't have at
   build time. `scripts/download_real_data.sh` documents exactly how to
   get them locally and plug them in.
3. **A simulator you can audit.** Every distributional choice in
   `orbit/data/simulator.py` (Zipf-distributed popularity, Dirichlet
   per-user taste, the mood-shift/regret/near-duplicate generative
   processes) is commented with *why* that distribution, and every
   research module's score is checked against a label the simulator
   knows and the model doesn't get to see — see `tests/` for all of it.

## 5. Pushing past the baseline formula

The six-term `S(u,v)` formula and the pointwise multi-task ranker behind
it are a solid, interpretable baseline — but "use every algorithm and
mathematics problem to make the best algorithm" doesn't stop there.
Three additions push the system closer to what a real recsys team would
actually reach for next, each picked because it addresses a specific,
nameable weakness in what came before it rather than being added for its
own sake.

### 5.1 Hard-negative mining for retrieval

Random in-batch negatives (the original training setup) are
overwhelmingly *easy* — a cooking video is a trivial negative against a
random dashcam clip, and the two-tower model stops learning much from
them after the first few epochs. `orbit/embeddings/two_tower.py::mine_hard_negatives`
periodically re-embeds a sample of the catalog with the *current* model,
picks a few random pivot items, and takes their current nearest
neighbors as a shared hard-negative set mixed into every batch's softmax
denominator for the next training window (semi-hard mining, in the
spirit of FaceNet's triplet mining and the explicit "random + hard
negatives" mixing Facebook's embedding-based-retrieval paper describes
for production two-tower systems). This directly strengthens exactly the
embedding space Research Problem C's repetition detection depends on —
hard negatives *are*, by construction, similar-but-distinct items.

### 5.2 Pairwise ranking loss (BPR)

The multi-task ranker's six heads are all **pointwise** — each item is
scored independently. That's the wrong objective for a ranker in the
strict sense: a model can get every item's absolute score slightly wrong
while never misordering a single pair, or vice versa, and pointwise loss
can't tell the difference. `orbit/ranking/multitask_ranker.py::bpr_pairwise_loss`
adds Bayesian Personalized Ranking (Rendle et al., UAI 2009) as a small,
fixed-weight auxiliary term: for every pair of candidates from the
*same* session with a real watch-ratio difference, it penalizes the
model directly for predicting the wrong relative order. `train_ranker`
now also reports `val_pairwise_accuracy` — the fraction of same-session
pairs ranked correctly — as a second, more directly interpretable
measure of ranking quality than the raw regression/classification
losses alone.

### 5.3 Off-policy (counterfactual) evaluation

`orbit/eval/offline_eval.py`'s NDCG/Recall comparison is honest, but only
*because* this is a simulator with a fully-specified oracle reward
model. A real system has no oracle. What it typically does have is a
**known logging policy** — and here, by construction
(`orbit/pipeline/train_all.py`), that policy is exactly known: literally
uniform-random over the whole catalog. `orbit/eval/off_policy.py` uses
that fact to estimate ORBIT's value *without any oracle at all*, the
same counterfactual-evaluation problem production ad and news-ranking
systems solve routinely:

- **Inverse Propensity Scoring (IPS)**, generalizing the "replay method"
  (Li, Chu, Langford & Wang, WSDM 2011) from top-1 arm selection to a
  top-k slate: a logged swipe counts only if the logging policy's actual
  (random) draw happens to land inside ORBIT's top-k for that context,
  reweighted by the inverse of the known chance of that happening (k/N).
  Unbiased, but high variance — with a 1,500-video catalog and k=10,
  that chance is 0.7% per swipe, so most logged data is simply discarded
  and confidence intervals stay wide unless there's a lot of it. This is
  not a bug in the estimator; it is IPS's well-documented weak point.
- **Doubly Robust (DR) estimation** (Dudik, Langford & Li, ICML 2011)
  fixes exactly that: it adds a "direct method" baseline — the trained
  ranker's own predicted reward for the slate it actually chose — and
  uses the IPS term only as a correction on the rows where a match does
  occur. It stays unbiased under the same propensity argument as IPS
  even if the reward model is a mediocre fit, and has materially lower
  variance whenever the reward model is roughly calibrated. (It can also
  produce a point estimate or confidence bound outside a reward's
  natural range when matches are very rare — a known, expected property
  of the correction term's structure, not a clipped-away artifact.)

Both are reported with a user-level (block) bootstrap confidence
interval, since swipes within one session are correlated and a plain
swipe-level bootstrap would understate the true uncertainty. This is
deliberately kept as a *second, independent* check alongside the
existing oracle-based comparison, not a replacement for it — see the
honesty note in `orbit/eval/off_policy.py`'s own module docstring.

## 6. What this project is not claiming

- Not a reverse-engineering of Instagram's, TikTok's, or YouTube's actual
  proprietary ranking systems — those are private, and nothing here uses
  their code, data, or weights. The architecture (multi-stage funnel,
  two-tower retrieval, multi-task ranking) is publicly documented
  industry practice, not anything extracted from a specific company.
- Not a claim that ORBIT beats Instagram's real production system — the
  only rigorous comparison this repo makes is ORBIT vs. a popularity-only
  baseline, on simulated data, which is an honest and useful comparison
  but a different claim.
- Not optimized for raw engagement/time-on-app — see section 1.

## References

- Meta Engineering, [Scaling Instagram Explore recommendations](https://engineering.fb.com/2023/08/09/ml-applications/scaling-instagram-explore-recommendations-system/) (2023)
- Liu et al., [Monolith: Real Time Recommendation System With Collisionless Embedding Table](https://arxiv.org/abs/2209.07663), RecSys 2022
- Zhai et al., [Actions Speak Louder than Words: Trillion-Parameter Sequential Transducers for Generative Recommendations](https://arxiv.org/abs/2402.17152), ICML 2024
- Gao et al., [KuaiRec: A Fully-observed Dataset and Insights for Evaluating Recommender Systems](https://arxiv.org/abs/2202.10842), CIKM 2022
- Gao et al., [KuaiRand: An Unbiased Sequential Recommendation Dataset](https://arxiv.org/abs/2208.08696), CIKM 2022
- Carbonell & Goldstein, [The Use of MMR, Diversity-Based Reranking](https://dl.acm.org/doi/10.1145/290941.291025), SIGIR 1998
- Arevalo et al., [Gated Multimodal Units for Information Fusion](https://arxiv.org/abs/1702.01992), ICLR Workshop 2017
- Kendall, Gal & Cipolla, [Multi-Task Learning Using Uncertainty to Weigh Losses](https://arxiv.org/abs/1705.07115), CVPR 2018
- Chapelle & Li, [An Empirical Evaluation of Thompson Sampling](https://papers.nips.cc/paper/2011/hash/e53a0a2978c28872a4505bdb51db06dc-Abstract.html), NeurIPS 2011
- Huang et al., [Embedding-based Retrieval in Facebook Search](https://arxiv.org/abs/2006.11632), KDD 2020 (hard-negative mining for two-tower retrieval)
- Rendle et al., [BPR: Bayesian Personalized Ranking from Implicit Feedback](https://arxiv.org/abs/1205.2618), UAI 2009
- Li, Chu, Langford & Wang, [Unbiased Offline Evaluation of Contextual-bandit-based News Article Recommendation Algorithms](https://arxiv.org/abs/1003.5956), WSDM 2011 (the "replay method" / IPS)
- Dudik, Langford & Li, [Doubly Robust Policy Evaluation and Learning](https://arxiv.org/abs/1103.4601), ICML 2011
- NPR, [Jury finds Meta and Google negligent in social media harms trial](https://www.npr.org/2026/03/25/nx-s1-5746125/meta-google-social-media-addiction-trial) (March 2026)
