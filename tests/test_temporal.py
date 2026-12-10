import pytest

from emberwatch.alerts import AlertConfig, Level
from emberwatch.temporal import N_FRAMES, SIM_FPS, frame_level, summarise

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
    assert summarise([clips[0]], cfg)["tta_median_s"] is None
    assert summarise([clips[1]], cfg)["recall"] == 1.0


def test_frame_baseline_counts_frames_and_clips_at_class_thresholds():
    fire_at_threshold = ("fire", 0.5, (0.1, 0.1, 0.3, 0.3))
    smoke_at_threshold = ("smoke", 0.8, (0.1, 0.1, 0.3, 0.3))
    smoke_below_threshold = ("smoke", 0.7, (0.1, 0.1, 0.3, 0.3))

    def frames(detections):
        return [detections.get(i, []) for i in range(N_FRAMES)]

    clips = [
        {
            "kind": "neg",
            "dets": frames({0: [fire_at_threshold, smoke_at_threshold], 1: [fire_at_threshold]}),
        },
        {"kind": "neg_hazy", "dets": frames({0: [smoke_below_threshold]})},
        {"kind": "pos", "onset": 2, "dets": frames({0: FIRE, 2: [fire_at_threshold]})},
        {
            "kind": "pos",
            "onset": 4,
            "dets": frames({4: [smoke_below_threshold], 7: [smoke_at_threshold]}),
        },
        {"kind": "pos", "onset": 4, "dets": frames({0: FIRE})},
    ]

    thresholds = {"fire": 0.5, "smoke": 0.8}
    result = frame_level(clips, thresholds)

    assert result["false_alarm_frame_rate"] == pytest.approx(1 / N_FRAMES)
    assert result["fa_frames_per_hour"] == pytest.approx(SIM_FPS * 3600 / N_FRAMES)
    assert result["clip_false_alarm_rate"] == pytest.approx(0.5)
    assert result["recall"] == pytest.approx(2 / 3)
    assert result["tta_median_s"] == pytest.approx(1.5 / SIM_FPS)
    assert frame_level([clips[0], clips[2]], thresholds)["recall"] == 1.0
    assert frame_level([clips[0], clips[-1]], thresholds)["tta_median_s"] is None


def test_temporal_summary_counts_an_alert_at_onset_and_weights_negative_clip_types():
    cfg = AlertConfig(window=1, min_hits=1, clear_frames=1, alarm_hold=N_FRAMES + 1)
    onset = 5

    def pulse(i):
        return [[] for _ in range(i)] + [FIRE] + [[] for _ in range(N_FRAMES - i - 1)]

    clips = [
        {"kind": "pos", "onset": onset, "dets": pulse(onset)},
        {"kind": "pos", "onset": onset, "dets": pulse(onset + 4)},
        {"kind": "neg", "dets": pulse(0)},
        {"kind": "neg_fire_coloured", "dets": [[] for _ in range(N_FRAMES)]},
        {"kind": "neg_hazy", "dets": pulse(1)},
        {"kind": "neg_hazy", "dets": [[] for _ in range(N_FRAMES)]},
    ]

    result = summarise(clips, cfg)

    hours = N_FRAMES / SIM_FPS / 3600
    assert result["n_pos"] == 2
    assert result["recall"] == 1.0
    assert result["tta_median_s"] == pytest.approx(2 / SIM_FPS)
    assert result["tta_p90_s"] == pytest.approx(3.6 / SIM_FPS)
    assert result["fa_per_hour_neg"] == pytest.approx(1 / hours)
    assert result["fa_per_hour_neg_fire_coloured"] == 0.0
    assert result["fa_per_hour_neg_hazy"] == pytest.approx(1 / (2 * hours))
    assert result["fa_per_hour_all"] == pytest.approx(2 / (4 * hours))
