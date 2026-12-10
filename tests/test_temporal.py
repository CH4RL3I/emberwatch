import json
from collections import Counter

import numpy as np
import pytest

from emberwatch import temporal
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


def test_replay_preserves_smoke_growth_evidence_and_simulated_timestamps():
    small = [["smoke", 0.9, [0.1, 0.1, 0.2, 0.2]]]
    large = [["smoke", 0.8, [0.1, 0.1, 0.5, 0.5]]]
    cfg = AlertConfig(window=4, min_hits=2, growth_ratio=2.0, alarm_hold=10)

    alerts, levels, crossings = temporal.replay([small, small, large, large], cfg)

    assert levels == [Level.CLEAR, Level.WATCH, Level.WATCH, Level.WARNING]
    assert crossings == [(1, Level.WATCH), (3, Level.WARNING)]
    assert [(a.level, a.timestamp, a.frame_index) for a in alerts] == [
        (Level.WATCH, 0.5, 1),
        (Level.WARNING, 1.5, 3),
    ]
    assert alerts[0].evidence["smoke_growth"] is False
    assert alerts[1].evidence["smoke_growth"] is True
    assert alerts[1].evidence["max_smoke_score"] == 0.8


def test_make_clip_inpaints_both_regions_then_reveals_them_progressively(monkeypatch):
    size = 96
    image = np.full((size, size, 3), 40, dtype=np.uint8)
    image[12:37, 12:37] = 220
    image[48:85, 60:85] = 220
    boxes = [("fire", (0.125, 0.125, 0.375, 0.375)), ("smoke", (0.625, 0.5, 0.875, 0.875))]
    monkeypatch.setattr(temporal, "IMG_SIZE", size)
    monkeypatch.setattr(temporal, "load_image", {"scene.jpg": image}.__getitem__)

    frames, onset = temporal.make_clip("scene.jpg", boxes, seed=106)

    assert len(frames) == 60
    assert onset == 10
    assert all(frame.shape == image.shape and frame.dtype == np.uint8 for frame in frames)
    assert max(int(frame.max()) for frame in frames[:onset]) < 90
    bright_pixels = [np.count_nonzero(frames[i][..., 0] > 120) for i in (15, 20, 30)]
    assert 0 < bright_pixels[0] < bright_pixels[1] < bright_pixels[2]
    assert frames[30][24, 24, 0] > 180
    assert frames[30][66, 72, 0] > 180
    assert frames[30][48, 48, 0] < 80


def test_negative_clip_preserves_the_scene_and_varies_frame_to_frame(monkeypatch):
    size = 64
    image = np.full((size, size, 3), 90, dtype=np.uint8)
    image[20:40, 20:40] = 230
    monkeypatch.setattr(temporal, "IMG_SIZE", size)
    monkeypatch.setattr(temporal, "load_image", {"scene.jpg": image}.__getitem__)

    frames, onset = temporal.make_clip("scene.jpg", [], seed=17)
    repeated, _ = temporal.make_clip("scene.jpg", [], seed=17)

    assert onset is None
    assert len(frames) == 60
    np.testing.assert_array_equal(frames, repeated)
    assert all(frame.dtype == np.uint8 and frame.shape == image.shape for frame in frames)
    assert not np.array_equal(frames[0], frames[-1])
    assert min(frame[30, 30, 0] for frame in frames) > 180
    assert max(frame[4, 4, 0] for frame in frames) < 120


def test_build_clip_detections_samples_image_groups_and_caches_all_frames(monkeypatch, tmp_path):
    runs = tmp_path / "runs"
    runs.mkdir()
    hard = {
        "fire_coloured": [f"fire-coloured-{i}.jpg" for i in range(41)],
        "hazy": [f"hazy-{i}.jpg" for i in range(41)],
    }
    (runs / "hard_negatives.json").write_text(json.dumps(hard))
    eligible = [("smoke", (0.25, 0.25, 0.75, 0.75))]
    items = [
        ("large.jpg", eligible),
        ("also-large.jpg", [("fire", (0, 0, 0.125, 0.125)), *eligible]),
        ("area-cutoff.jpg", [("fire", (0, 0, 0.25, 0.08))]),
        ("clear-a.jpg", []),
        ("clear-b.jpg", []),
    ]
    selections = []
    batches = []

    def make_clip(name, boxes, seed):
        selections.append((name, boxes, seed))
        return [(name, i) for i in range(60)], 10 if boxes else None

    class Detector:
        def predict(self, frames):
            batches.append(frames)
            return [[["fire", i / 60, [0.1, 0.1, 0.3, 0.3]]] for _, i in frames]

    monkeypatch.setattr(temporal, "RUNS", runs)
    monkeypatch.setattr(temporal, "split_items", {"test": items}.__getitem__)
    monkeypatch.setattr(temporal, "make_clip", make_clip)

    clips = temporal.build_clip_detections(Detector(), n_pos=5, n_neg=1, seed=7)

    assert Counter(c["kind"] for c in clips) == {
        "pos": 2,
        "neg": 1,
        "neg_fire_coloured": 40,
        "neg_hazy": 40,
    }
    assert {c["image"] for c in clips if c["kind"] == "pos"} == {"large.jpg", "also-large.jpg"}
    assert {c["image"] for c in clips if c["kind"] == "neg"} <= {"clear-a.jpg", "clear-b.jpg"}
    for kind, names in hard.items():
        assert [c["image"] for c in clips if c["kind"] == f"neg_{kind}"] == names[:40]
    assert [name for name, _, _ in selections] == [clip["image"] for clip in clips]
    assert len({seed for _, _, seed in selections}) == len(clips)
    for name, boxes, _ in selections:
        assert boxes == dict(items).get(name, [])
    assert batches == [
        [(clip["image"], i) for i in range(start, start + 30)]
        for clip in clips
        for start in (0, 30)
    ]
    for clip in clips:
        assert clip["onset"] == (10 if clip["kind"] == "pos" else None)
        assert [frame[0][1] for frame in clip["dets"]] == [i / 60 for i in range(60)]
    assert json.loads((runs / "clip_dets.json").read_text()) == clips


@pytest.mark.parametrize(("cache_exists", "rebuild"), [(True, False), (False, False), (True, True)])
def test_temporal_report_uses_cache_or_builds_and_exports_both_sweeps(
    monkeypatch, tmp_path, cache_exists, rebuild
):
    thresholds = {"fire": 0.55, "smoke": 0.8}
    fire = {
        "kind": "pos",
        "onset": 10,
        "dets": [[]] * 10 + [[["fire", 0.6, [0.1, 0.1, 0.4, 0.4]]]] * 50,
    }
    smoke = {
        "kind": "pos",
        "onset": 10,
        "dets": [[]] * 10
        + [[["smoke", 0.85, [0.1, 0.1, 0.2, 0.2]]]] * 3
        + [[["smoke", 0.85, [0.1, 0.1, 0.5, 0.5]]]] * 47,
    }
    negative = {"kind": "neg", "onset": None, "dets": [[] for _ in range(60)]}
    clips = [fire, smoke, negative]
    (tmp_path / "eval.json").write_text(json.dumps({"thresholds": thresholds}))
    if cache_exists:
        cached_clips = [negative] if rebuild else clips
        (tmp_path / "clip_dets.json").write_text(json.dumps(cached_clips))
    calls = []
    detector = object()

    def load_detector():
        calls.append("load detector")
        return detector

    def build(model, n_pos=150, n_neg=120):
        calls.append((model, n_pos, n_neg))
        return clips

    monkeypatch.setattr(temporal, "RUNS", tmp_path)
    monkeypatch.setattr(temporal, "_detector", load_detector)
    monkeypatch.setattr(temporal, "build_clip_detections", build)

    result = temporal.run_temporal(rebuild=rebuild, n_pos=3, n_neg=4)

    assert calls == ([] if cache_exists and not rebuild else ["load detector", (detector, 3, 4)])
    assert result["thresholds"] == thresholds
    assert result["default"] == {"window": 6, "min_hits": 4}
    assert result["sim"] == {
        "fps": 2.0,
        "frames": 60,
        "onset": 10,
        "ramp": 20,
        "n_clips": {"pos": 2, "neg": 1, "neg_fire_coloured": 0, "neg_hazy": 0},
    }
    assert result["frame_level"]["recall"] == 1
    assert result["frame_level"]["tta_median_s"] == 0
    assert result["levels"]["WARNING"]["tta_median_s"] == 1.5
    assert result["levels"]["ALARM"]["tta_median_s"] == 4.0
    assert result["levels"]["ALARM"]["recall"] == 0.5
    assert result["levels"]["WARNING"]["fa_per_hour_all"] == 0
    assert [(r["window"], r["min_hits"], r["level"]) for r in result["sweep"]] == [
        (window, hits, level)
        for window, hits in (
            (1, 1),
            (2, 2),
            (3, 3),
            (4, 3),
            (6, 5),
            (8, 6),
            (10, 7),
            (12, 9),
            (16, 11),
        )
        for level in ("WATCH", "WARNING", "ALARM")
    ]
    expected_recalls = (
        (0.3, 1, 0.5),
        (0.4, 1, 0.5),
        (0.5, 1, 0.5),
        (0.6, 1, 0.5),
        (0.7, 0.5, 0),
        (0.8, 0.5, 0),
        (0.9, 0, 0),
    )
    assert [(r["thr"], r["level"], r["recall"]) for r in result["thr_sweep"]] == [
        (threshold, level, recall)
        for threshold, warning, alarm in expected_recalls
        for level, recall in (("WARNING", warning), ("ALARM", alarm))
    ]
    assert result["no_growth"]["recall"] == 0.5
    assert json.loads((tmp_path / "temporal.json").read_text()) == result
