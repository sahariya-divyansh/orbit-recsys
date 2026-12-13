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
decision, every formula, every bug found while building it, and every
number it produces written down and reproducible.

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

## System architecture

```mermaid
flowchart LR
    CAT[("Video catalog<br/>~1,500 items")] --> IT["Item Tower<br/>(cached per video)"]
    REQ(["Incoming swipe request"]) --> UT["User Tower"]

    IT --> ANN{{"FAISS IVF<br/>ANN index"}}
    UT --> ANN
    ANN -->|"top ~200 by<br/>inner product"| FILTER["Hard filter:<br/>drop already-watched<br/>video_ids this session"]

    FILTER --> RANK["Multi-Task Ranker<br/>ŷ_wr, P(like) … P(skip)"]
    RANK --> SATNET["Satisfaction Net<br/>P(regret)"]

    DRIFT["Drift Detector<br/>JS-divergence + logistic gate"] --> SCORE
    ATTN["Session Attention Encoder"] --> RANK
    GMM["Intent GMM<br/>learn / relax / discover / find"] --> SCORE
    RANK --> SCORE
    SATNET --> SCORE

    SCORE["S(u,v) = 0.30·I + 0.25·Q + 0.20·C<br/>+ 0.15·N + 0.10·D − 0.20·R"] --> GREEDY["Greedy re-rank<br/>(D recomputed vs. selected set<br/>after every pick — this IS MMR)"]
    GREEDY --> OUT(["Final Top-K"])

    FEEDBACK[("Interaction recorded:<br/>watch_ratio, like, skip…")] -.-> DRIFT
    FEEDBACK -.-> GMM
    FEEDBACK -.-> SATNET
```

Every box above is a real, independently-tested module — see
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the file each one lives
in, how `OrbitFunnel.build()` trains all of them from one simulated log,
and five real bugs found and fixed while wiring this together (each
pinned by a regression test).

## Neural network architecture

<p align="center">
  <img src="assets/network_art.png" alt="ORBIT multi-task ranker, rendered from its own trained weights" width="100%">
</p>

Not a stock illustration — this is the actual ranker, trained on a fresh
simulated run, with every drawn edge's brightness and color set by the
real sign and magnitude of that trained weight (layers are subsampled to
a legible number of neurons for drawing; nothing about the connection
strengths is fabricated). Regenerate it yourself:

```bash
python scripts/render_network_art.py --out assets/network_art.png
```

The diagrams below are the same network, drawn as a precise technical
spec instead of a rendering of specific weights.

### Two-tower retrieval

```mermaid
flowchart TB
    subgraph UT["User Tower  f_θ"]
        direction TB
        ui1["taste_embedding ∈ ℝ³²"] --> ucat["concat ∈ ℝ⁵²"]
        ui2["long_term_interest ∈ ℝ²⁰"] --> ucat
        ucat --> ul1["Linear 52→64"] --> ur["ReLU"] --> uln["LayerNorm(64)"] --> ul2["Linear 64→32"] --> unorm["L2-normalize"]
        unorm --> uout(["u ∈ ℝ³², ‖u‖=1"])
    end
    subgraph IT["Item Tower  g_φ"]
        direction TB
        ii1["content_embedding ∈ ℝ³²"] --> icat["concat ∈ ℝ⁵⁴"]
        ii2["category one-hot ∈ ℝ²⁰"] --> icat
        ii3["[duration_norm, quality] ∈ ℝ²"] --> icat
        icat --> il1["Linear 54→64"] --> ir["ReLU"] --> iln["LayerNorm(64)"] --> il2["Linear 64→32"] --> inorm["L2-normalize"]
        inorm --> iout(["v ∈ ℝ³², ‖v‖=1"])
    end
    uout --> dot["u · v / τ"]
    iout --> dot
    dot --> sm["in-batch softmax<br/>+ periodic hard-negative mining<br/>cross-entropy over batch ∪ hard negatives"]
```

### Multi-task ranker (late-stage, uncertainty-weighted)

```mermaid
flowchart TB
    IN["Input ∈ ℝ¹⁶¹<br/>taste ⊕ long ⊕ short ⊕ session ⊕ content<br/>⊕ category ⊕ [duration, quality] ⊕ 3 dot-products"]
    IN --> T1["Linear 161→256 → LayerNorm → ReLU → Dropout(0.1)"]
    T1 --> T2["Linear 256→128 → LayerNorm → ReLU → Dropout(0.1)"]
    T2 --> T3["Linear 128→64 → LayerNorm → ReLU → Dropout(0.1)"]
    T3 --> H1["watch_ratio head<br/>sigmoid × 1.6"]
    T3 --> H2["like head<br/>sigmoid"]
    T3 --> H3["share head<br/>sigmoid"]
    T3 --> H4["comment head<br/>sigmoid"]
    T3 --> H5["follow head<br/>sigmoid"]
    T3 --> H6["skip head<br/>sigmoid"]
    H1 & H2 & H3 & H4 & H5 & H6 --> LOSS["ℒ = Σᵢ e^(−sᵢ)·Lᵢ + sᵢ<br/>sᵢ = learned log-variance, task i"]
    H1 --> BPR["+ 0.3 · BPR pairwise loss<br/>same-session watch_ratio pairs"]
```

### Gated multimodal fusion (Research Problem D)

```mermaid
flowchart LR
    V["visual ∈ ℝ²⁴"] --> PV["Linear → tanh<br/>∈ ℝ³²"]
    A["audio ∈ ℝ¹⁶"] --> PA["Linear → tanh<br/>∈ ℝ³²"]
    T["text ∈ ℝ¹²"] --> PT["Linear → tanh<br/>∈ ℝ³²"]
    PV --> CC["concat ∈ ℝ⁹⁶"]
    PA --> CC
    PT --> CC
    CC --> GATE["Linear 96→64 → ReLU → Linear 64→3 → softmax"]
    GATE -->|"w_v"| M1["×"]
    GATE -->|"w_a"| M2["×"]
    GATE -->|"w_t"| M3["×"]
    PV --> M1
    PA --> M2
    PT --> M3
    M1 --> SUM["Σ (gate-weighted sum)"]
    M2 --> SUM
    M3 --> SUM
    SUM --> LN["LayerNorm"] --> OUT(["fused embedding ∈ ℝ³²"])
```

### Session attention encoder (feeds Research Problem A)

```mermaid
flowchart LR
    HIST["history embeddings<br/>(seq_len × 32)"] --> POS["+ positional embedding"]
    WR["watch_ratios<br/>(seq_len,)"] --> ENG["× (0.3 + 0.7·clamp(wr, 1.5))<br/>skipped videos → residual weight 0.3, not 0"]
    POS --> ENG
    ENG --> MHA["MultiheadAttention<br/>4 heads, query = 1 learned vector"]
    MHA --> LN2["LayerNorm → Linear"] --> OUT2(["session vector ∈ ℝ³²"])
```

## Mathematical formulation

Every number in the diagrams above is one of these formulas, taken
directly from the implementation (not a simplified gloss — see the
file named under each one for the exact code).

**Retrieval — in-batch sampled softmax** (`orbit/embeddings/two_tower.py`)

$$
u = \frac{f_\theta(\text{taste}, \text{interest})}{\lVert f_\theta(\cdot) \rVert}, \qquad
v = \frac{g_\phi(\text{content}, \text{category}, \text{meta})}{\lVert g_\phi(\cdot) \rVert}
$$

$$
\mathcal{L}_{\text{retrieval}} = -\frac{1}{B}\sum_{i=1}^{B} \log
\frac{\exp(u_i \cdot v_i / \tau)}{\sum_{j=1}^{B} \exp(u_i \cdot v_j / \tau)}
$$

$\tau$ is a learned temperature (initialized at 0.07); row $i$'s positive
pair is column $i$, every other item in the batch of size $B$ is a free
negative — no separate negative-sampling pass needed.

**Hard-negative mining** (`orbit/embeddings/two_tower.py::mine_hard_negatives`, in the spirit of FaceNet-style semi-hard mining and the embedding-based-retrieval practice from Huang et al., KDD 2020)

$$
\mathcal{L}_{\text{retrieval}} = -\frac{1}{B}\sum_{i=1}^{B} \log
\frac{\exp(u_i \cdot v_i / \tau)}{\sum_{j=1}^{B} \exp(u_i \cdot v_j / \tau) \;+\; \sum_{n \in \mathcal{H}} \exp(u_i \cdot v_n / \tau)}
$$

$\mathcal{H}$ is a shared hard-negative set, refreshed every few epochs by
re-embedding a sample of the catalog with the *current* towers, picking
random pivot items, and taking their current nearest neighbors — mixed
into the softmax denominator on top of (not instead of) the random
in-batch negatives above, so the model keeps learning from
similar-but-wrong items long after random negatives stop teaching it
anything.

**Multi-task ranker — homoscedastic uncertainty weighting** (`orbit/ranking/multitask_ranker.py`, Kendall, Gal & Cipolla, CVPR 2018)

$$
\mathcal{L} = \sum_{i=1}^{6} \Big( e^{-s_i} \, L_i + s_i \Big), \qquad
L_{\text{watch\_ratio}} = \text{MSE}, \quad L_{\text{like/share/comment/follow/skip}} = \text{BCE}
$$

$s_i = \log \sigma_i^2$ is a learned log-variance per task; $e^{-s_i} =
1/\sigma_i^2$ is that task's precision. A task the model is less certain
about (higher $\sigma_i$) is automatically down-weighted — this is what
keeps sparse tasks like `share` (a handful of positives per thousand
rows) from either being drowned out or forced to a hand-tuned fixed
weight.

**Pairwise auxiliary loss — Bayesian Personalized Ranking** (`orbit/ranking/multitask_ranker.py::bpr_pairwise_loss`, Rendle et al., UAI 2009)

$$
\mathcal{L}_{\text{BPR}} = -\frac{1}{|\mathcal{P}|}\sum_{(i,j) \in \mathcal{P}} \log\sigma\Big(\text{sign}(y_i - y_j)\cdot(\hat{y}_i - \hat{y}_j)\Big), \qquad
\mathcal{L}_{\text{total}} = \mathcal{L} + 0.3\,\mathcal{L}_{\text{BPR}}
$$

$\mathcal{P}$ is every pair of candidates from the *same* simulated
session with a distinguishable ground-truth watch-ratio gap
($|y_i-y_j|>\epsilon$); $\hat y$ is the predicted watch-ratio. The six
heads above are all pointwise — each item scored independently — which
can't distinguish "every score slightly off" from "pairs misordered."
This small, fixed-weight term penalizes the latter directly, without
replacing the well-tested pointwise losses. `train_ranker` tracks
`val_pairwise_accuracy` alongside it: the fraction of same-session pairs
ranked in the correct relative order (0.5 = random, 1.0 = perfect).

**Gated multimodal fusion** (`orbit/embeddings/content_encoder.py`, Arevalo et al., ICLR Workshop 2017)

$$
z_m = \tanh(W_m x_m + b_m), \quad m \in \{\text{visual}, \text{audio}, \text{text}\}
$$

$$
[w_v, w_a, w_t] = \text{softmax}\big(W_g [z_v ; z_a ; z_t] + b_g\big), \qquad
z = w_v z_v + w_a z_a + w_t z_t
$$

trained with an InfoNCE-style contrastive loss that pulls same-near-duplicate-group
videos together and pushes different-category videos apart:

$$
\mathcal{L}_{\text{pos}} = -\log \frac{\sum_{j \in G(i)} \exp(z_i \cdot z_j / \tau)}{\sum_{j \neq i} \exp(z_i \cdot z_j / \tau)}, \qquad
\mathcal{L}_{\text{repel}} = \frac{\sum_{j: \text{cat}(j) \neq \text{cat}(i)} \max(z_i \cdot z_j, 0)^2}{|\{j : \text{cat}(j) \neq \text{cat}(i)\}|}
$$

$$
\mathcal{L}_{\text{fusion}} = \mathcal{L}_{\text{pos}} + 0.1 \, \mathcal{L}_{\text{repel}}
$$

**Interest drift detection — Jensen-Shannon divergence** (`orbit/modules/interest_adapter.py`)

$$
D_{JS}(P \,\|\, Q) = \tfrac{1}{2} D_{KL}(P \,\|\, M) + \tfrac{1}{2} D_{KL}(Q \,\|\, M), \qquad M = \tfrac{1}{2}(P + Q)
$$

$$
w = \sigma\big(\lambda \cdot (D_{JS} - m)\big), \qquad \text{blended} = (1-w)\cdot\text{long\_term} + w\cdot\text{short\_term}
$$

where $P$ is the session's (Laplace-smoothed) category distribution,
$Q$ the user's long-term interest distribution, $\lambda{=}25$, $m{=}0.12$.
Bounded, symmetric, always finite — unlike KL divergence directly —
which is why JSD is the standard choice for this kind of drift test.

**Intent inference — Gaussian Mixture Model** (`orbit/modules/intent_classifier.py`)

$$
p(x) = \sum_{k=1}^{K} \pi_k \, \mathcal{N}(x; \mu_k, \Sigma_k), \qquad x \in \mathbb{R}^5 \text{ (standardized session features, diagonal } \Sigma_k)
$$

fit unsupervised on `(skip_rate, mean_watch_ratio, rewatch_rate,
watch-ratio-weighted topic entropy, session_length_norm)`; each Gaussian
component is then named by majority vote of true intent on a held-out
calibration slice — never on the same rows used for the final reported
accuracy.

**Repetition penalty & MMR re-ranking** (`orbit/modules/repetition_guard.py`, Carbonell & Goldstein, SIGIR 1998)

$$
R_{\text{hist}}(v) = \max_{i} \Big( \text{decay}^{\,i} \cdot \max\big(\cos(v, h_i),\, 0\big) \Big), \qquad \text{decay}=0.85
$$

($h_i$ = the $i$-th most recent history embedding, $i{=}0$ most recent)

$$
\text{next} = \arg\max_{i \in \mathcal{R}} \Big[ \lambda \cdot \text{rel}(i) \;-\; (1-\lambda) \max_{j \in S} \cos(i, j) \Big], \qquad \lambda = 0.7
$$

**Satisfaction / regret prediction** (`orbit/modules/satisfaction_model.py`)

$$
P(\text{regret} \mid u, \text{session}) = \sigma\big(\text{MLP}(x)\big), \qquad x \in \mathbb{R}^6 \text{ session features}
$$

trained with binary cross-entropy against the simulator's `regretted`
label — a function of binge pressure and content quality, constructed to
be independent of watch-ratio, so the model can't cheat by just
re-deriving completion rate.

**Cold-start exploration — Thompson Sampling** (`orbit/modules/cold_start.py`, Chapelle & Li, NeurIPS 2011)

$$
\theta_k \sim \text{Beta}(\alpha_k, \beta_k) \ \ \forall k, \qquad \text{arm} = \arg\max_k \theta_k
$$

$$
\alpha_k \leftarrow \alpha_k + r, \qquad \beta_k \leftarrow \beta_k + (1-r), \qquad r = \text{clip}(\text{watch\_ratio}, 0, 1)
$$

uninformative $\text{Beta}(1,1)$ prior per cluster-arm; posterior variance
shrinks automatically as evidence accumulates, which is what makes this
converge faster than $\epsilon$-greedy or a fixed exploration schedule in
practice.

### The scoring formula, term by term

$$
S(u,v) = 0.30\,I + 0.25\,Q + 0.20\,C + 0.15\,N + 0.10\,D - 0.20\,R
$$

All six terms are computed in `orbit/ranking/scoring.py` and clipped to
$[0,1]$ before weighting:

$$
I(u,v) = \text{clip}\Big(0.6 \cdot \text{clip}\big(\tfrac{\text{blend}[\text{cat}(v)] \cdot 20}{3}, 0, 1\big) + 0.4 \cdot \text{sim}_{\text{taste}}(u,v),\ 0,\ 1\Big)
$$

$$
Q(u,v) = \text{clip}\Big(\text{clip}\big(\tfrac{\hat{y}_{\text{wr}}}{1.3}, 0, 1\big) \cdot \big(1 - 0.4 \cdot P(\text{regret})\big),\ 0,\ 1\Big)
$$

$$
C(u,v) = \sum_{\text{intent}} P(\text{intent} \mid \text{session}) \cdot \text{align}(\text{intent}, v), \quad
\begin{cases}
\text{learn} \rightarrow \text{quality}(v) \\
\text{relax} \rightarrow \text{clip}(1 - |{\text{dur}(v) - 20}|/40,\, 0, 1) \\
\text{discover} \rightarrow \text{clip}(1 - 20 \cdot \text{long\_match},\, 0, 1) \\
\text{find} \rightarrow \text{clip}(20 \cdot \text{long\_match},\, 0, 1)
\end{cases}
$$

$$
N(u,v) = 0.5 \cdot \underbrace{\text{clip}\big(1 - \tfrac{t - t_{\text{upload}}}{1000}, 0, 1\big)}_{\text{recency}} + 0.5 \cdot \underbrace{\text{clip}\big(1 - \text{freq}_{\text{session}}(\text{cat}(v)), 0, 1\big)}_{\text{in-session category novelty}}
$$

$$
D(u,v) = \text{clip}\Big(1 - \max_{j \in \text{selected}} \cos(v, j),\ 0,\ 1\Big) \quad (= 1 \text{ if nothing selected yet})
$$

$$
R(u,v) = \text{clip}\big(\max(R_{\text{hist}}(v),\ \mathbb{1}[\text{group}(v) \in \text{recent groups}]),\ 0,\ 1\big)
$$

One rule sits in front of all six terms and isn't a weight: a video
already watched this session is hard-filtered out before scoring ever
runs — see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for why that's a
filter and not something `R` alone was ever meant to guarantee.

### Evaluation metrics (`orbit/eval/metrics.py`)

$$
\text{DCG@}k = \sum_{i=1}^{k} \frac{\text{rel}_i}{\log_2(i+1)}, \qquad \text{NDCG@}k = \frac{\text{DCG@}k}{\text{IDCG@}k}
$$

$$
\text{Recall@}k = \frac{|\{\text{top-}k\} \cap \text{relevant}|}{|\text{relevant}|}, \qquad
\text{Gini} = \frac{n + 1 - 2\sum_{i} \frac{\text{cum}_i}{\text{cum}_n}}{n} \ \text{(sorted exposure counts)}
$$

Weights $\{0.30, 0.25, 0.20, 0.15, 0.10, 0.20\}$ above are the
hand-set starting point; `orbit/eval/weight_tuning.py` re-fits all six
with Bayesian optimization (Optuna, TPE sampler) against held-out
NDCG@10 + Recall@10, rather than leaving them as a permanent guess.

### Off-policy (counterfactual) evaluation (`orbit/eval/off_policy.py`)

The NDCG/Recall comparison above is only trustworthy *because* this is a
simulator with a fully-specified oracle reward. A real deployment has no
oracle — what it has is logged data from a **known logging policy**,
which here is exactly known by construction: literally uniform-random
over the catalog, so a logged draw lands in a given top-$k$ slate with
known probability $k/N$.

$$
\hat{V}_{\text{IPS}} = \frac{1}{n}\sum_{t=1}^{n} \frac{\mathbb{1}[a_t \in \pi(x_t)]}{k/N}\, r_t, \qquad
\hat{V}_{\text{DR}} = \frac{1}{n}\sum_{t=1}^{n} \left(\bar{r}_{\pi(x_t)} + \frac{\mathbb{1}[a_t \in \pi(x_t)]}{k/N}\big(r_t - \hat{r}(x_t,a_t)\big)\right)
$$

$\pi(x_t)$ is ORBIT's top-$k$ slate for context $x_t$; $a_t$ is the
logging policy's actual random draw; $r_t$ its observed reward
(watch-ratio); $\hat r(x_t,a_t)$ the ranker's own predicted reward for
that draw (the "direct method"); $\bar r_{\pi(x_t)}$ its mean predicted
reward over the slate. IPS (generalizing the replay method of Li, Chu,
Langford & Wang, WSDM 2011) is unbiased but high-variance when $k/N$ is
small — 0.7% in this repo's default setup, so most logged rows are
discarded and confidence intervals stay wide. Doubly Robust (Dudik,
Langford & Li, ICML 2011) adds the direct-method term above and keeps
the same unbiasedness guarantee with materially lower variance whenever
the reward model is reasonably calibrated.

Both are reported with a user-level bootstrap 95% CI — resampling whole
users with replacement, not individual swipes, since swipes within one
session are correlated:

$$
\text{CI}_{95\%} = \big[\, \hat{V}^{(2.5\%)},\ \hat{V}^{(97.5\%)} \,\big], \qquad
\hat{V}^{(b)} = \text{estimator applied to rows of users resampled with replacement}, \quad b = 1, \dots, 800
$$

See [docs/RESEARCH.md §5.3](docs/RESEARCH.md) for measured numbers and
the honest caveats — including that DR's correction term can legitimately
push a point estimate or CI bound outside the reward's natural range when
matches are rare, which is an expected property of the estimator, not a
bug.

## Measured results

On a held-out slice of simulated users, never touched during training or
intent calibration, after a short warm-up:

| Metric | ORBIT | Popularity baseline |
|---|---|---|
| NDCG@10 | ~0.77 | ~0.51 |
| Recall@10 | ~0.34 | ~0.08 |

(Exact numbers vary slightly by seed — run `scripts/run_demo.py` or the
dashboard's Offline Evaluation tab to reproduce.)

The same tab also runs the off-policy comparison above from logged data
alone; expect a wide confidence interval on plain IPS and a visibly
tighter one on doubly robust — that gap, not a single point number, is
the result worth looking at.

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
