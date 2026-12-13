# ORBIT

**O**nline **R**ecommendation engine with **B**ehavioral **I**ntent & **T**emporal signals

A short-video recommendation system built end-to-end — retrieval, multi-task
ranking, and a transparent six-term scoring formula — plus a simulated
environment and offline evaluation harness used to train and test it without
a single real user, API key, or dollar spent.

This is not a wrapper around a pretrained model. It's a from-scratch
implementation of the recsys patterns the industry publishes about
(two-tower retrieval, multi-task ranking with uncertainty weighting,
MMR-style diversity re-ranking, Thompson Sampling cold start) applied to
six specific problems in short-video recommendation, with every design
decision, every bug found while building it, and every number it
produces written down and reproducible.

## Why this exists

Short-video feeds are good at keeping people watching. Whether that's
the right thing to optimize for is now an open legal question, not just
an ethical one — in March 2026 a Los Angeles jury found Meta and Google
negligent for addictive design (infinite scroll, autoplay, notification
timing) in the first of roughly 2,000 pending bellwether cases. ORBIT is
built as a counter-example: it optimizes for **predicted satisfaction
after the session ends, discounted by predicted regret** — not raw
engagement, watch time, or session length. See
[docs/RESEARCH.md](docs/RESEARCH.md) for the full reasoning and
citations.

### Why do people keep scrolling?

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

ORBIT is an attempt to build the *personalization* row honestly, well
enough to compete with the others, without leaning on the rest.

## Six research problems

| | Problem | Approach |
|---|---|---|
| A | Real-time interest adaptation — notice a temporary shift (programming → travel) without overwriting the long-term profile | Jensen-Shannon drift detection over a sliding window + a self-attention session encoder, blended with long-term interest through a logistic gate |
| B | Intent-aware recommendations — learn / relax / discover / find | Unsupervised Gaussian Mixture Model over session behavior features (skip rate, rewatch rate, watch-ratio-weighted topic entropy), calibrated against a held-out labeled slice |
| C | Repetition detection — different creators, same content | Recency-weighted embedding similarity + explicit near-duplicate grouping, folded into the scoring formula and into MMR-style greedy re-ranking |
| D | Multimodal understanding — visuals, speech, music, captions, context | Gated Multimodal Units (Arevalo et al., 2017) fusing visual/audio/text embeddings, trained with an InfoNCE-style contrastive loss on near-duplicate groups |
| E | Long-term satisfaction prediction — worth it after the session ends, not just in the moment | A small MLP predicting regret probability, independent of watch-ratio, trained on session-level binge-pressure features |
| F | Cold-start intelligence — new users, little history | Thompson Sampling (Beta-Bernoulli) over behavioral clusters, bootstrapping a cold user's query vector from the nearest cluster centroid |

Full detail, measured results, and references for each: [docs/RESEARCH.md](docs/RESEARCH.md).

## The scoring formula

```
S(u,v) = 0.30·I + 0.25·Q + 0.20·C + 0.15·N + 0.10·D − 0.20·R
```

| Term | Meaning |
|---|---|
| I | Interest match — long/short-term taste alignment |
| Q | Predicted quality, discounted by predicted regret |
| C | Context/intent fit (what "good" means shifts with learn/relax/discover/find) |
| N | Novelty — recency and in-session category variety |
| D | Diversity against what's already been shown this session |
| R | Repetition penalty — near-duplicate and topic-repeat detection |

All six terms are normalized to `[0, 1]` before combination. Weights are
tunable and Bayesian-optimized against held-out NDCG/Recall via Optuna
(`orbit/eval/weight_tuning.py`). One hard rule sits in front of the
formula and isn't a weight: a video already watched this session is
never shown again, full stop — see
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for why that's a filter and
not a scoring term.

## Architecture

```
Two-Tower Retrieval  →  Context Inference (A, B)  →  Multi-Task Ranker  →  S(u,v) + Re-rank
   + FAISS ANN              drift / intent              6 task heads         (D, R folded in)
  ~1,500 candidates            ~200 left              watch-ratio, like,      final top-k
                                                     share, comment, follow,
                                                       skip, + regret (E)
```

Full breakdown of every module, how training is orchestrated, and five
real bugs found and fixed while building this (each pinned by a
regression test): [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Measured results

On a held-out slice of simulated users, never touched during training or
intent calibration, after a short warm-up:

| Metric | ORBIT | Popularity baseline |
|---|---|---|
| NDCG@10 | ~0.77 | ~0.51 |
| Recall@10 | ~0.34 | ~0.08 |

(Exact numbers vary slightly by seed — run `scripts/run_demo.py` or the
dashboard's Offline Evaluation tab to reproduce.)

## Quickstart

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

CLI walkthrough (builds a world, trains everything, runs the offline
comparison, steps through a live session — about 20 seconds):

```bash
python scripts/run_demo.py
```

Interactive dashboard:

```bash
streamlit run dashboard/app.py
```

Test suite:

```bash
pytest tests/ -q
```

## Using real data

Everything above runs on a statistically-grounded simulator by
construction — see [docs/RESEARCH.md](docs/RESEARCH.md) §4 for why
(short version: real short-video interaction datasets with session-level
granularity are scarce, gated behind manual approval, and this project's
network environment can't reach the hosts that serve them). `orbit/data/loaders.py::load_kuairec`
is a real, tested loader for the [KuaiRec](https://kuairec.com) dataset's
actual schema, for anyone who downloads it locally — see
`scripts/download_real_data.sh` for instructions, and the loader's own
docstring for exactly which fields are real signal versus necessary
proxies on real data (there's no ground-truth "regret" label in any
public dataset, for instance — that stays simulated either way).

## What this isn't

- Not affiliated with, derived from, or reverse-engineered from
  Instagram, Meta, TikTok, ByteDance, or any proprietary system. The
  architecture follows patterns these companies have published about
  publicly (see References in [docs/RESEARCH.md](docs/RESEARCH.md)); no
  proprietary code, weights, or data were used.
- Not a claim of beating real Instagram Reels or TikTok in production —
  there's no way to test that without their infrastructure, their
  content catalog, or their users. The comparison here is ORBIT against
  a popularity-only baseline, on simulated data, which is the honest
  ceiling of what a zero-cost project can measure.
- Not tuned for engagement, watch time, or "addictiveness." That's a
  deliberate choice, not an oversight — see the "Why this exists" section
  above.

## License

MIT — see [LICENSE](LICENSE).
