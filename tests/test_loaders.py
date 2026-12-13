"""
`load_kuairec` can't be tested against the real dataset in this
environment (no network access to the dataset's hosts), so this builds a
small CSV fixture matching KuaiRec's documented public schema — columns
confirmed from the dataset's own README/paper — and checks the loader's
parsing and derived-feature logic against it directly.
"""

import numpy as np
import pandas as pd

from orbit.data.loaders import REWATCH_AS_LIKE_THRESHOLD, load_kuairec


def _write_fixture(tmp_path):
    data_dir = tmp_path / "KuaiRec" / "data"
    data_dir.mkdir(parents=True)

    interactions = pd.DataFrame(
        {
            "user_id": [1, 1, 1, 2, 2, 3],
            "video_id": [10, 11, 10, 11, 12, 10],
            "play_duration": [9000, 3000, 18000, 500, 12000, 20000],
            "video_duration": [10000, 15000, 10000, 15000, 12000, 10000],
            "time": [0, 0, 0, 0, 0, 0],
            "date": [20250101] * 6,
            "timestamp": [1700000000, 1700000100, 1700000200, 1700000300, 1700000400, 1700000500],
            "watch_ratio": [0.9, 0.2, 1.8, 0.03, 1.0, 2.0],
        }
    )
    interactions.to_csv(data_dir / "small_matrix.csv", index=False)

    categories = pd.DataFrame({"video_id": [10, 11, 12], "feat": ["[1, 5]", "[5]", "[9]"]})
    categories.to_csv(data_dir / "item_categories.csv", index=False)

    return tmp_path / "KuaiRec"


def test_load_kuairec_parses_fixture_into_schema(tmp_path):
    kuairec_dir = _write_fixture(tmp_path)
    videos, users, interactions = load_kuairec(str(kuairec_dir), matrix="small")

    assert {v.video_id for v in videos} == {10, 11, 12}
    assert {u.user_id for u in users} == {1, 2, 3}
    assert len(interactions) == 6

    for v in videos:
        assert abs(np.linalg.norm(v.content_embedding) - 1.0) < 1e-5
        assert 0 <= v.category < 20
        assert 0.0 <= v.quality <= 1.0

    for u in users:
        assert abs(u.long_term_interest.sum() - 1.0) < 1e-5
        assert abs(np.linalg.norm(u.taste_embedding) - 1.0) < 1e-5


def test_load_kuairec_like_proxy_matches_rewatch_threshold(tmp_path):
    kuairec_dir = _write_fixture(tmp_path)
    _, _, interactions = load_kuairec(str(kuairec_dir), matrix="small")
    for inter in interactions:
        assert inter.liked == (inter.watch_ratio > REWATCH_AS_LIKE_THRESHOLD)


def test_load_kuairec_missing_files_raises_clear_error(tmp_path):
    import pytest

    with pytest.raises(FileNotFoundError):
        load_kuairec(str(tmp_path / "nonexistent"), matrix="small")
