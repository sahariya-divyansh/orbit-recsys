import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from orbit.data.simulator import ShortVideoWorld, WorldConfig
from orbit.eval.offline_eval import split_users
from orbit.pipeline.funnel import OrbitFunnel


@pytest.fixture(scope="session")
def small_world() -> ShortVideoWorld:
    """A small, fast world shared across tests that don't need a trained funnel."""
    return ShortVideoWorld(WorldConfig(num_videos=250, num_users=60, seed=1))


@pytest.fixture(scope="session")
def trained_funnel():
    """One funnel, built once per test session (building retrains three
    neural nets + fits a GMM, so this is the expensive fixture)."""
    world = ShortVideoWorld(WorldConfig(num_videos=600, num_users=150, seed=3))
    train_users, eval_users = split_users(world)
    funnel, diagnostics = OrbitFunnel.build(world, num_sessions=250, swipes_per_session=14, eligible_users=train_users)
    return world, funnel, diagnostics, train_users, eval_users
