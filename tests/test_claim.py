import os
import time
from concurrent.futures import ProcessPoolExecutor

import sample


def _try(path):
    return sample.claim(path)


def test_one_winner_among_racing_processes(tmp_path):
    path = tmp_path / "shard_00000.pt"
    with ProcessPoolExecutor(8) as ex:
        wins = list(ex.map(_try, [path] * 32))
    assert sum(wins) == 1


def test_fresh_claim_blocks_and_stale_claim_is_taken_over(tmp_path):
    path = tmp_path / "shard_00000.pt"
    assert sample.claim(path)
    assert not sample.claim(path)
    old = time.time() - sample.CLAIM_HOURS * 3600 - 60
    os.utime(path.with_suffix(".claim"), (old, old))
    assert sample.claim(path)
    assert list(tmp_path.iterdir()) == [path.with_suffix(".claim")]
