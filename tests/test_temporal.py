import pytest

from emberwatch.alerts import AlertConfig, Level
from emberwatch.temporal import N_FRAMES, SIM_FPS, summarise

FIRE = [("fire", 0.9, (0.1, 0.1, 0.3, 0.3))]


@pytest.mark.parametrize(("level", "episodes"), [(Level.WARNING, 2), (Level.ALARM, 1)])
def test_false_alarm_rate_counts_entries_into_the_threshold(level, episodes):
    # The first spell escalates from WARNING to ALARM. The second only reaches WARNING.
    frames = [FIRE, FIRE, [], FIRE] + [[] for _ in range(N_FRAMES - 4)]
    cfg = AlertConfig(window=1, min_hits=1, clear_frames=1, alarm_hold=2)
    result = summarise([{"kind": "neg", "dets": frames}], cfg, level=level)

    hours = N_FRAMES / SIM_FPS / 3600
    assert result["neg_hours"] == pytest.approx(hours)
    assert result["fa_per_hour_neg"] == pytest.approx(episodes / hours)
    assert result["fa_per_hour_all"] == pytest.approx(episodes / hours)
    assert result["fa_per_hour_neg_hazy"] is None


def test_recall_requires_a_new_crossing_at_or_after_onset():
    onset = 5
    cfg = AlertConfig(window=1, min_hits=1, clear_frames=1, alarm_hold=N_FRAMES + 1)
    early = [FIRE] * N_FRAMES
    late = [[] for _ in range(onset + 2)] + [FIRE] * (N_FRAMES - onset - 2)
    clips = [{"kind": "pos", "dets": frames, "onset": onset} for frames in (early, late)]
    result = summarise(clips, cfg)

    assert result["recall"] == pytest.approx(0.5)
    assert result["tta_median_s"] == pytest.approx(2 / SIM_FPS)
    assert result["tta_p90_s"] == pytest.approx(2 / SIM_FPS)
    assert result["fa_per_hour_all"] is None
