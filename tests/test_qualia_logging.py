from types import SimpleNamespace

from post_training.qualia_logging import QualiaGRPOTracker
from pretraining.qualia_callback import QualiaCampaignCallback


def test_pretraining_duplicate_log_is_ignored():
    callback = object.__new__(QualiaCampaignCallback)
    callback.nonfinite_logs = 0
    callback.written_rows = {("train", 1)}
    state = SimpleNamespace(is_world_process_zero=True, global_step=1)
    assert callback.on_log(None, state, None, logs={"loss": 1.0}) is None


def test_grpo_duplicate_log_is_ignored():
    tracker = object.__new__(QualiaGRPOTracker)
    tracker.nonfinite_losses = 0
    tracker.written_rows = {("train", 1)}
    assert tracker.log({"loss": 0.0}, 1) is None
