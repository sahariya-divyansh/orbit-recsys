"""
OrbitFunnel — wires every trained component into one live `recommend()`
call, in the same four stages a real short-video ranking stack uses:

    retrieval (two-tower + ANN)
        -> candidate set (~100-300 videos out of thousands)
    context inference (interest drift + intent, modules A & B)
        -> this user, right now, wants what?
    scoring (multi-task ranker + satisfaction net + ORBIT formula)
        -> one transparent number per candidate
    re-ranking (repetition + diversity, folded into the formula's D/R terms)
        -> final top-k

`OrbitFunnel.build()` runs the whole offline training pipeline
(`orbit/pipeline/train_all.py`) against a `ShortVideoWorld` and returns a
ready-to-serve funnel plus the diagnostics every module reports against
its own hidden ground truth.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

from orbit.data.schema import NUM_CATEGORIES, User, Video
from orbit.data.simulator import ShortVideoWorld
from orbit.embeddings.two_tower import batch_item_features
from orbit.modules.cold_start import ColdStartRecommender
from orbit.modules.intent_classifier import extract_session_features
from orbit.modules.interest_adapter import RealTimeInterestAdapter
from orbit.modules.satisfaction_model import extract_satisfaction_features
from orbit.pipeline.train_all import (
    fit_intent_model_from_logs,
    simulate_training_logs,
    train_ranker_from_logs,
    train_satisfaction_from_logs,
    train_two_tower_from_logs,
)
from orbit.ranking.multitask_ranker import build_ranker_features
from orbit.ranking.scoring import DEFAULT_WEIGHTS, assemble_ranked_list
from orbit.retrieval.ann_index import ANNIndex

HISTORY_CAP = 20


@dataclass
class SessionState:
    history_video_ids: list[int] = field(default_factory=list)
    history_embeddings: list[np.ndarray] = field(default_factory=list)
    watch_ratios: list[float] = field(default_factory=list)
    skipped: list[bool] = field(default_factory=list)
    liked: list[bool] = field(default_factory=list)
    categories: list[int] = field(default_factory=list)
    recent_groups: list[int] = field(default_factory=list)
    swipe_count: int = 0
    cold_start_arm: int | None = None
    mood_state: dict = field(default_factory=lambda: {"mood_category": None, "mood_strength": 0.0})


@dataclass
class TrainingDiagnostics:
    two_tower_final_loss: float
    two_tower_positive_pairs: int
    ranker_watch_ratio_val_mse: float
    ranker_raw_val_losses: dict
    ranker_rows: int
    satisfaction_val_auc: float
    satisfaction_rows: int
    satisfaction_regret_rate: float
    intent_holdout_accuracy: float


class OrbitFunnel:
    def __init__(self, world, two_tower, ranker, satisfaction_net, intent_model, cold_start, ann_index, item_vecs_by_id, weights=None):
        self.world = world
        self.two_tower = two_tower
        self.ranker = ranker
        self.satisfaction_net = satisfaction_net
        self.intent_model = intent_model
        self.cold_start = cold_start
        self.ann_index = ann_index
        self.item_vecs_by_id = item_vecs_by_id
        self.weights = weights or DEFAULT_WEIGHTS
        self.video_by_id = {v.video_id: v for v in world.videos}
        self.interest_adapter = RealTimeInterestAdapter()
        self.sessions: dict[int, SessionState] = {}

        self.two_tower.eval()
        self.ranker.eval()
        self.satisfaction_net.eval()

    # ------------------------------------------------------------------ #
    @classmethod
    def build(
        cls,
        world: ShortVideoWorld,
        num_sessions: int = 800,
        swipes_per_session: int = 18,
        weights=None,
        eligible_users: list[User] | None = None,
    ):
        logs = simulate_training_logs(
            world, num_sessions=num_sessions, swipes_per_session=swipes_per_session, eligible_users=eligible_users
        )

        two_tower, tt_hist, n_pos = train_two_tower_from_logs(world, logs)
        ranker, r_hist, n_rows = train_ranker_from_logs(world, logs)
        satisfaction_net, s_hist, n_sat, regret_rate = train_satisfaction_from_logs(logs, world)
        intent_model, intent_acc, _ = fit_intent_model_from_logs(logs, world)
        cold_start = ColdStartRecommender(world.cluster_centers)

        two_tower.eval()
        with torch.no_grad():
            item_feats = batch_item_features(world.videos)
            item_vecs = two_tower.item_tower(*item_feats).numpy()
        ann = ANNIndex(dim=item_vecs.shape[1])
        ids = np.array([v.video_id for v in world.videos])
        ann.build(item_vecs, ids)
        item_vecs_by_id = {int(vid): item_vecs[i] for i, vid in enumerate(ids)}

        funnel = cls(world, two_tower, ranker, satisfaction_net, intent_model, cold_start, ann, item_vecs_by_id, weights)
        diagnostics = TrainingDiagnostics(
            two_tower_final_loss=tt_hist["loss"][-1],
            two_tower_positive_pairs=n_pos,
            ranker_watch_ratio_val_mse=r_hist["val_raw"][-1]["watch_ratio"],
            ranker_raw_val_losses=r_hist["val_raw"][-1],
            ranker_rows=n_rows,
            satisfaction_val_auc=s_hist["val_auc"][-1],
            satisfaction_rows=n_sat,
            satisfaction_regret_rate=regret_rate,
            intent_holdout_accuracy=intent_acc,
        )
        return funnel, diagnostics

    # ------------------------------------------------------------------ #
    def start_session(self, user: User) -> dict:
        ground_truth = self.world.start_session(user)
        self.interest_adapter.start_session(user.user_id)
        state = SessionState()
        state.mood_state = ground_truth
        self.sessions[user.user_id] = state
        return ground_truth

    def _query_vector(self, user: User) -> tuple[np.ndarray, bool, int | None]:
        state = self.sessions[user.user_id]
        is_cold = self.cold_start.is_cold(len(state.history_video_ids)) and user.is_cold_start
        if is_cold:
            arm = state.cold_start_arm if state.cold_start_arm is not None else self.cold_start.explore_cluster(user.user_id)
            state.cold_start_arm = arm
            interest_for_query = self.cold_start.bootstrap_interest(arm)
        else:
            interest_for_query = user.long_term_interest

        with torch.no_grad():
            taste_t = torch.tensor(user.taste_embedding, dtype=torch.float32).unsqueeze(0)
            interest_t = torch.tensor(interest_for_query, dtype=torch.float32).unsqueeze(0)
            query = self.two_tower.user_tower(taste_t, interest_t).numpy()[0]
        return query, is_cold, (state.cold_start_arm if is_cold else None)

    def recommend(self, user: User, k: int = 10, retrieval_k: int = 200):
        """Full funnel: ANN retrieval over the whole catalog, then rank."""
        query_vec, is_cold, cold_arm = self._query_vector(user)
        cand_ids, retrieval_scores = self.ann_index.search(query_vec, top_k=retrieval_k)
        candidates = [self.video_by_id[int(i)] for i in cand_ids]
        ranked, diagnostics = self.rank_candidates(user, candidates, k)
        diagnostics["is_cold_start"] = is_cold
        diagnostics["cold_start_arm"] = cold_arm
        return ranked, diagnostics

    def rank_candidates(self, user: User, candidates: list[Video], k: int = 10):
        """Runs context inference + ranking + ORBIT scoring on a caller-
        supplied candidate list, skipping ANN retrieval. Used directly by
        `orbit/eval/offline_eval.py` so ORBIT and the popularity baseline
        are scored over *exactly* the same candidate pool — retrieval
        quality and ranking quality are different research questions and
        this keeps the ranking comparison from being confounded by
        retrieval luck."""
        state = self.sessions.setdefault(user.user_id, SessionState())

        # Hard filter: never re-show a video already watched this session.
        # The R term in orbit/ranking/scoring.py is a *soft* penalty, and a
        # strong-enough interest/context match can outweigh it — this was
        # caught by scripts/run_demo.py recommending the exact same
        # video_id twice in one 8-swipe session, R=1.0 and all. Repetition
        # of near-duplicates (different video, same trend) is exactly what
        # the soft penalty + MMR diversity term should handle; showing the
        # identical item again is a harder rule, not a tunable trade-off.
        already_seen = set(state.history_video_ids)
        candidates = [v for v in candidates if v.video_id not in already_seen]

        blended_interest, drift_weight = self.interest_adapter.current_blend(
            user.user_id, user.long_term_interest, user.short_term_interest
        )
        hist_tail = state.history_embeddings[-10:]
        wr_tail = state.watch_ratios[-10:]
        session_vec = self.interest_adapter.session_embedding(
            np.stack(hist_tail) if hist_tail else np.zeros((0, 32)), np.array(wr_tail)
        )

        session_feats = extract_session_features(state.categories, state.watch_ratios, NUM_CATEGORIES)
        if len(state.categories) >= 3:
            intent_probs = self.intent_model.predict_proba(session_feats)
        else:
            intent_probs = {i: 0.25 for i in ("learn", "relax", "discover", "find")}

        with torch.no_grad():
            feats = []
            for v in candidates:
                cat_oh = F.one_hot(torch.tensor(v.category), NUM_CATEGORIES).numpy()
                feats.append(
                    build_ranker_features(
                        user.taste_embedding, user.long_term_interest, blended_interest, session_vec,
                        v.content_embedding, cat_oh, v.duration_sec / 90.0, v.quality, v.category,
                    )
                )
            preds = self.ranker(torch.tensor(np.stack(feats), dtype=torch.float32))
            pred_wr = {v.video_id: float(preds["watch_ratio"][i]) for i, v in enumerate(candidates)}
            pred_skip = {v.video_id: float(preds["skip"][i]) for i, v in enumerate(candidates)}
            pred_like = {v.video_id: float(preds["like"][i]) for i, v in enumerate(candidates)}

            sat_feats = []
            for v in candidates:
                sat_feats.append(
                    extract_satisfaction_features(
                        state.watch_ratios + [pred_wr[v.video_id]],
                        state.skipped + [pred_skip[v.video_id] > 0.5],
                        state.liked + [pred_like[v.video_id] > 0.5],
                        [self.video_by_id[vid].quality for vid in state.history_video_ids] + [v.quality],
                        len(state.history_video_ids),
                    )
                )
            pred_regret = {
                v.video_id: float(self.satisfaction_net(torch.tensor(np.stack(sat_feats), dtype=torch.float32))[i])
                for i, v in enumerate(candidates)
            }

        taste_sims = {
            v.video_id: float(np.clip((np.dot(user.taste_embedding, v.content_embedding) + 1) / 2, 0, 1))
            for v in candidates
        }

        ranked = assemble_ranked_list(
            candidates=candidates,
            user=user,
            blended_interest=blended_interest,
            taste_sims_01=taste_sims,
            predicted_watch_ratios=pred_wr,
            predicted_regret_probs=pred_regret,
            intent_probs=intent_probs,
            current_step=state.swipe_count,
            history_embeddings=state.history_embeddings,
            recent_groups=state.recent_groups[-30:],
            k=k,
            weights=self.weights,
        )

        diagnostics = {
            "drift_weight": drift_weight,
            "intent_probs": intent_probs,
            "candidate_pool_size": len(candidates),
        }
        return ranked, diagnostics

    def predict_watch_ratios(self, user: User, videos: list[Video]) -> dict[int, float]:
        """The ranker's raw predicted watch-ratio for a batch of specific
        (user, video) pairs, in the user's *current* session context —
        independent of whether any of `videos` were ever retrieved as
        candidates. One batched forward pass for the whole list.

        Used by `orbit/eval/off_policy.py` as the reward model `r_hat` in
        its doubly-robust estimator: off-policy evaluation needs to score
        the *actually-logged* video (which the uniform random logging
        policy could have drawn from anywhere in the catalog, almost
        certainly not from whatever ORBIT would itself have retrieved),
        not just the videos that happen to already be in a candidate
        list."""
        if not videos:
            return {}
        state = self.sessions.setdefault(user.user_id, SessionState())
        blended_interest, _ = self.interest_adapter.current_blend(
            user.user_id, user.long_term_interest, user.short_term_interest
        )
        hist_tail = state.history_embeddings[-10:]
        wr_tail = state.watch_ratios[-10:]
        session_vec = self.interest_adapter.session_embedding(
            np.stack(hist_tail) if hist_tail else np.zeros((0, 32)), np.array(wr_tail)
        )
        with torch.no_grad():
            feats = []
            for v in videos:
                cat_oh = F.one_hot(torch.tensor(v.category), NUM_CATEGORIES).numpy()
                feats.append(
                    build_ranker_features(
                        user.taste_embedding, user.long_term_interest, blended_interest, session_vec,
                        v.content_embedding, cat_oh, v.duration_sec / 90.0, v.quality, v.category,
                    )
                )
            preds = self.ranker(torch.tensor(np.stack(feats), dtype=torch.float32))
        return {v.video_id: float(preds["watch_ratio"][i]) for i, v in enumerate(videos)}

    def predict_watch_ratio(self, user: User, video: Video) -> float:
        """Single-item convenience wrapper around `predict_watch_ratios`."""
        return self.predict_watch_ratios(user, [video])[video.video_id]

    def record_feedback(self, user: User, video: Video, interaction) -> None:
        state = self.sessions.setdefault(user.user_id, SessionState())
        state.history_video_ids.append(video.video_id)
        state.history_embeddings.append(video.content_embedding)
        state.watch_ratios.append(interaction.watch_ratio)
        state.skipped.append(interaction.skipped_early)
        state.liked.append(interaction.liked)
        state.categories.append(video.category)
        state.recent_groups.append(video.near_duplicate_group)
        state.swipe_count += 1
        for attr in ("history_video_ids", "history_embeddings", "watch_ratios", "skipped", "liked", "categories"):
            lst = getattr(state, attr)
            if len(lst) > HISTORY_CAP:
                lst.pop(0)

        self.interest_adapter.observe_swipe(user.user_id, video.category)
        self.world.decay_mood(user, state.mood_state)

        if state.cold_start_arm is not None:
            self.cold_start.record_feedback(user.user_id, state.cold_start_arm, interaction.watch_ratio)

        user.history = state.history_video_ids
        user.history_embeddings = state.history_embeddings
