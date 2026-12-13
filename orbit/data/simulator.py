"""
A statistically-grounded short-video environment.

I'm not using Instagram/TikTok's private logs (nobody outside those
companies has them), and I'm not asking strangers to be test subjects
either. Instead I built a generative simulator whose *distributions* match
what the public literature reports about short-video platforms:

  * content popularity follows a long-tail / Zipf law (Monolith, KuaiRand
    papers both note this),
  * a user's category affinity is peaky, not uniform — most people have a
    handful of dominant interests (Dirichlet with low concentration),
  * engagement signals are sparse and ordered by effort: skip > watch-ratio
    > like > comment > share > follow (this ordering is why the ranking
    objective in `orbit/ranking/scoring.py` weights them unevenly),
  * a session can carry a *temporary* mood/topic shift on top of the
    long-term profile — this is the ground truth that Research Problem A
    (real-time interest adaptation) is graded against,
  * some fraction of videos are near-duplicates re-posted by different
    creators (trending audio / meme formats) — the ground truth for
    Research Problem C (repetition detection),
  * a "regret" label exists independent of watch-ratio: a user can finish
    a video (even rewatch it) and still, in hindsight, think the session
    wasn't worth it. That is the ground truth for Research Problem E
    (long-term satisfaction vs. in-the-moment completion).

This makes every one of the six research problems in docs/RESEARCH.md
*numerically gradable* — I know the true label, so I can report precision/
recall for modules that try to recover it, not just vibes. It also means
the whole project runs offline, deterministically (seeded), in under a
second, with zero downloads and zero API cost. A real-data loader
(`orbit/data/loaders.py`) plugs into the exact same `Video`/`User`/
`Interaction` schema for anyone who wants to re-run everything on KuaiRec,
KuaiRand or MovieLens instead.
"""

from __future__ import annotations

import numpy as np

from orbit.data.schema import EMBED_DIM, NUM_CATEGORIES, INTENTS, Interaction, User, Video


class WorldConfig:
    def __init__(
        self,
        num_videos: int = 4000,
        num_users: int = 600,
        num_creators: int = 500,
        duplicate_group_rate: float = 0.12,  # fraction of videos that are reposts
        cold_start_rate: float = 0.15,
        zipf_s: float = 1.07,  # content popularity skew, in line with published long-tail stats
        dirichlet_alpha: float = 0.35,  # low alpha -> peaky per-user taste
        mood_shift_prob: float = 0.3,  # probability a session carries a temporary interest
        mood_decay: float = 0.78,  # per-swipe decay of the temporary mood back to baseline
        seed: int = 7,
    ):
        self.num_videos = num_videos
        self.num_users = num_users
        self.num_creators = num_creators
        self.duplicate_group_rate = duplicate_group_rate
        self.cold_start_rate = cold_start_rate
        self.zipf_s = zipf_s
        self.dirichlet_alpha = dirichlet_alpha
        self.mood_shift_prob = mood_shift_prob
        self.mood_decay = mood_decay
        self.seed = seed


class ShortVideoWorld:
    """Owns the generated catalog + population and the oracle reward model."""

    def __init__(self, cfg: WorldConfig = WorldConfig()):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.category_centroids = self._make_category_centroids()
        self.videos: list[Video] = self._generate_videos()
        self.users: list[User] = self._generate_users()
        self._assign_behavioral_clusters()
        self._step = 0

    # ------------------------------------------------------------------ #
    # World generation
    # ------------------------------------------------------------------ #
    def _make_category_centroids(self) -> np.ndarray:
        """One fixed random unit vector per content category.

        Stands in for what a real multimodal encoder (CLIP on frames +
        Whisper on audio, see `orbit/embeddings/content_encoder.py`) would
        produce: videos about the same topic cluster together in embedding
        space, with individual-video noise on top.
        """
        c = self.rng.normal(size=(NUM_CATEGORIES, EMBED_DIM))
        return c / np.linalg.norm(c, axis=1, keepdims=True)

    def _zipf_category_weights(self) -> np.ndarray:
        ranks = np.arange(1, NUM_CATEGORIES + 1)
        w = 1.0 / np.power(ranks, self.cfg.zipf_s)
        return w / w.sum()

    def _make_video(self, video_id: int, category: int, near_duplicate_group: int, embedding: np.ndarray) -> Video:
        cfg = self.cfg
        duration = float(np.clip(self.rng.lognormal(mean=2.9, sigma=0.4), 5, 90))  # ~18s median
        quality = float(self.rng.beta(2.0, 2.0))
        pop_prior_by_rank = np.sort(self._zipf_category_weights())[::-1]
        popularity_prior = float(np.clip(pop_prior_by_rank[video_id % NUM_CATEGORIES] * self.rng.uniform(0.6, 1.4), 0, 1))
        return Video(
            video_id=video_id,
            creator_id=int(self.rng.integers(0, cfg.num_creators)),
            category=category,
            duration_sec=duration,
            upload_step=int(self.rng.integers(0, 1000)),
            content_embedding=embedding,
            near_duplicate_group=near_duplicate_group,
            quality=quality,
            popularity_prior=popularity_prior,
        )

    def _generate_videos(self) -> list[Video]:
        """Near-duplicate groups (re-uploads of the same trend/audio by
        different creators) are built explicitly, *before* singletons, so
        every member of a group shares one category and one near-identical
        base embedding. Generating category and "is this a duplicate?"
        independently per video — as an earlier version of this method
        did — can put two "duplicates" of each other in unrelated
        categories, which is incoherent (nobody reposts a cooking trend
        as a sports video) and was caught by
        `tests/test_simulator.py::test_near_duplicate_videos_have_similar_embeddings`.
        """
        cfg = self.cfg
        cat_weights = self._zipf_category_weights()
        videos: list[Video] = []
        video_id = 0

        n_dup = int(cfg.num_videos * cfg.duplicate_group_rate)
        group_id = 10_000
        while n_dup > 0 and video_id < cfg.num_videos:
            group_size = int(min(self.rng.integers(2, 6), n_dup, cfg.num_videos - video_id))
            category = int(self.rng.choice(NUM_CATEGORIES, p=cat_weights))
            shared_embedding = self.category_centroids[category] + self.rng.normal(scale=0.05, size=EMBED_DIM)
            shared_embedding = shared_embedding / np.linalg.norm(shared_embedding)
            for _ in range(group_size):
                # tiny per-copy noise only (re-encode/compression-level variation) —
                # these are supposed to be near-identical, not merely same-topic.
                embedding = shared_embedding + self.rng.normal(scale=0.015, size=EMBED_DIM)
                embedding = embedding / np.linalg.norm(embedding)
                videos.append(self._make_video(video_id, category, group_id, embedding))
                video_id += 1
            n_dup -= group_size
            group_id += 1

        while video_id < cfg.num_videos:
            category = int(self.rng.choice(NUM_CATEGORIES, p=cat_weights))
            embedding = self.category_centroids[category] + self.rng.normal(scale=0.35, size=EMBED_DIM)
            embedding = embedding / np.linalg.norm(embedding)
            videos.append(self._make_video(video_id, category, near_duplicate_group=video_id, embedding=embedding))
            video_id += 1

        return videos

    def _generate_users(self) -> list[User]:
        cfg = self.cfg
        users: list[User] = []
        for uid in range(cfg.num_users):
            interest = self.rng.dirichlet(np.full(NUM_CATEGORIES, cfg.dirichlet_alpha))
            taste = interest @ self.category_centroids
            taste = taste / (np.linalg.norm(taste) + 1e-9) + self.rng.normal(scale=0.08, size=EMBED_DIM)
            taste = taste / np.linalg.norm(taste)
            is_cold = bool(self.rng.random() < cfg.cold_start_rate)
            users.append(
                User(
                    user_id=uid,
                    long_term_interest=interest,
                    short_term_interest=interest.copy(),
                    taste_embedding=taste,
                    cluster_id=0,  # filled in by _assign_behavioral_clusters
                    session_intent=str(self.rng.choice(INTENTS)),
                    joined_step=int(self.rng.integers(0, 50)) if not is_cold else int(self.rng.integers(950, 1000)),
                    is_cold_start=is_cold,
                )
            )
        return users

    def _assign_behavioral_clusters(self, n_clusters: int = 8) -> None:
        """K-means over long-term interest vectors -> discrete behavioral clusters.

        These clusters are the "arms" the cold-start bandit (Research
        Problem F) explores over before a brand-new user has any history.
        """
        from sklearn.cluster import KMeans

        X = np.stack([u.long_term_interest for u in self.users])
        km = KMeans(n_clusters=n_clusters, n_init=4, random_state=self.cfg.seed).fit(X)
        for u, c in zip(self.users, km.labels_):
            u.cluster_id = int(c)
        self.cluster_centers = km.cluster_centers_

    # ------------------------------------------------------------------ #
    # Session dynamics (ground truth for Research Problem A)
    # ------------------------------------------------------------------ #
    def start_session(self, user: User) -> dict:
        """Possibly inject a temporary mood/topic shift for this session.

        Returns the ground-truth session state so the eval harness can
        check whether `orbit/modules/interest_adapter.py` actually detects
        it (and doesn't let it permanently overwrite long-term interest).
        """
        state = {"mood_category": None, "mood_strength": 0.0}
        if self.rng.random() < self.cfg.mood_shift_prob:
            mood_cat = int(self.rng.integers(0, NUM_CATEGORIES))
            state["mood_category"] = mood_cat
            state["mood_strength"] = float(self.rng.uniform(0.5, 0.9))
        user.short_term_interest = user.long_term_interest.copy()
        if state["mood_category"] is not None:
            boost = np.zeros(NUM_CATEGORIES)
            boost[state["mood_category"]] = state["mood_strength"]
            user.short_term_interest = (1 - state["mood_strength"]) * user.long_term_interest + boost
            user.short_term_interest /= user.short_term_interest.sum()

        # Session intent (ground truth for Research Problem B): usually the
        # user's "home base" intent, occasionally something else — nobody
        # wants to learn 100% of the time.
        intent = user.session_intent if self.rng.random() < 0.7 else str(self.rng.choice(INTENTS))
        state["intent"] = intent
        return state

    def decay_mood(self, user: User, state: dict) -> None:
        """Called once per swipe: the temporary mood fades back to baseline."""
        if state["mood_category"] is None:
            return
        user.short_term_interest = (
            self.cfg.mood_decay * user.short_term_interest
            + (1 - self.cfg.mood_decay) * user.long_term_interest
        )
        user.short_term_interest /= user.short_term_interest.sum()

    # ------------------------------------------------------------------ #
    # Oracle reward model — produces the "real" interaction for (user, video)
    # ------------------------------------------------------------------ #
    def interact(
        self, user: User, video: Video, session_id: int, session_position: int, intent: str = "relax"
    ) -> Interaction:
        # Default is "relax" (the intent whose affinity formula is closest to
        # "just weight category/taste/quality normally") rather than
        # "discover", which deliberately *inverts* the usual preference for
        # familiar categories — a surprising default for any caller that
        # doesn't think about intent explicitly.
        long_match = float(user.long_term_interest[video.category])
        short_match = float(user.short_term_interest[video.category])
        category_affinity = 0.5 * long_match * NUM_CATEGORIES / 5 + 0.5 * short_match * NUM_CATEGORIES / 5
        category_affinity = float(np.clip(category_affinity, 0, 1.5))

        taste_sim = float(np.dot(user.taste_embedding, video.content_embedding))
        taste_sim = float(np.clip((taste_sim + 1) / 2, 0, 1))  # cosine [-1,1] -> [0,1]

        # Intent changes *what matters* for this session (Research Problem B):
        #  - "learn": quality dominates, loose on category breadth, strict on low quality
        #  - "relax": tolerant of anything moderately on-topic, rarely skips
        #  - "discover": rewards novelty — categories outside the user's top
        #    affinities get a real shot at completion, not just a token bonus
        #  - "find": laser-focused — only the user's own top-2 categories get
        #    any affinity at all; everything else is almost certainly skipped
        quality_w, affinity_w, novelty_bonus, skip_strictness = 0.15, 0.55, 0.0, 0.45
        off_profile = long_match < (1.0 / NUM_CATEGORIES)
        if intent == "learn":
            quality_w, affinity_w, skip_strictness = 0.35, 0.50, 0.65
        elif intent == "relax":
            quality_w, affinity_w, skip_strictness = 0.10, 0.45, 0.20
        elif intent == "discover":
            affinity_w = 0.30  # familiar categories no longer dominate the score
            novelty_bonus = 0.45 if off_profile else 0.0
        elif intent == "find":
            affinity_w, skip_strictness = 0.85, 0.70

        affinity = float(
            np.clip(affinity_w * category_affinity + 0.30 * taste_sim + quality_w * video.quality + novelty_bonus, 0, 1.3)
        )
        if intent == "find":
            top2 = set(np.argsort(user.long_term_interest)[-2:].tolist())
            if video.category not in top2:
                affinity *= 0.12  # off-target for a "find" session: almost certainly not it
        affinity = min(affinity, 1.0)

        noise = self.rng.normal(scale=0.08)
        watch_ratio = float(np.clip(self.rng.beta(1 + 6 * affinity, 1 + 6 * (1 - affinity)) + noise, 0, 1.6))

        skipped_early = watch_ratio < max(0.08, 2.0 / video.duration_sec) and affinity < skip_strictness
        liked = bool(self.rng.random() < (affinity**2) * 0.35)
        shared = bool(watch_ratio > 0.7 and self.rng.random() < affinity * 0.08)
        commented = bool(watch_ratio > 0.6 and self.rng.random() < affinity * 0.04)
        followed = bool(watch_ratio > 0.8 and self.rng.random() < affinity * 0.03)

        # Regret: binge-y, low-quality, low-diversity stretches feel bad in hindsight
        # even when watch_ratio was high in the moment. This is intentionally *not*
        # a simple function of watch_ratio, so a model can't cheat by copying it.
        binge_pressure = np.clip(session_position / 25.0, 0, 1)
        low_value = 1 - video.quality
        regret_p = 0.02 + 0.5 * binge_pressure * low_value * (1 - 0.3 * affinity)
        regretted = bool(self.rng.random() < regret_p)

        self._step += 1
        return Interaction(
            user_id=user.user_id,
            video_id=video.video_id,
            watch_ratio=watch_ratio,
            liked=liked,
            shared=shared,
            commented=commented,
            followed_creator=followed,
            skipped_early=skipped_early,
            regretted=regretted,
            timestamp_step=self._step,
            session_id=session_id,
        )
