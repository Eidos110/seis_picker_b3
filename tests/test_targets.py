"""Weak-label, Gaussian-target, augmentation and early-stopping tests."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from spicker.models.augment import add_noise, augment_batch, jitter_batch, scale_channels
from spicker.models.labels import (
    build_target,
    gaussian_target,
    label_phase,
    largest_cluster,
    weak_phase_label,
)
from spicker.models.train_utils import (
    EarlyStopping,
    combined_f1,
    picks_from_probabilities,
    shift_and_filter_times,
)


def make_record(
    p_cat: float = 10.0,
    s_cat: float = 25.0,
    p_offsets: tuple = (0.0, 0.05, 0.1),
    s_offsets: tuple = (0.0, 0.05, 0.1),
) -> dict:
    record = {
        "window_id": "w",
        "p_cat_offset_s": p_cat,
        "s_cat_offset_s": s_cat,
    }
    for model, value in zip(("phasenet", "eqtransformer", "gpd"), p_offsets):
        record[f"p_off_{model}"] = "" if value is None else value
        record[f"p_conf_{model}"] = 0.9 if value is not None else ""
    for model, value in zip(("phasenet", "eqtransformer", "gpd"), s_offsets):
        record[f"s_off_{model}"] = "" if value is None else value
        record[f"s_conf_{model}"] = 0.9 if value is not None else ""
    return record


def test_gaussian_target_peaks_on_the_label_sample():
    target = gaussian_target(3001, 10.0, 100.0, 0.1)
    assert target.shape == (3001,)
    assert int(np.argmax(target)) == 1000
    assert target[1000] == pytest.approx(1.0)
    assert target[1000 - 10] == pytest.approx(np.exp(-0.5))
    assert target[0] == 0.0


def test_gaussian_target_outside_window_is_zero():
    target = gaussian_target(3001, 45.0, 100.0, 0.1)
    assert not target.any()


def test_build_target_has_three_normalised_classes():
    target = build_target(
        3001, 10.0, 20.0, sampling_rate=100.0, sigma_p_s=0.1, sigma_s_s=0.1
    )
    assert target.shape == (3, 3001)
    assert target.dtype == np.float32
    np.testing.assert_allclose(target.sum(axis=0), 1.0, atol=2e-6)
    assert int(np.argmax(target[1])) == 1000
    assert int(np.argmax(target[2])) == 2000
    # Most samples are noise-only.
    assert float(target[0].mean()) > 0.98
    # An unlabelled phase leaves its channel empty.
    only_p = build_target(
        3001, 10.0, None, sampling_rate=100.0, sigma_p_s=0.1, sigma_s_s=0.1
    )
    assert not only_p[2].any()


def test_weak_label_prefers_the_largest_agreeing_cluster():
    record = make_record(p_offsets=(0.0, 0.06, 2.0))
    time, source, n_models = weak_phase_label(record, "P", allow_catalog=False)
    assert source == "consensus"
    assert n_models == 2
    assert time == pytest.approx(10.03)  # catalog 10 s + mean(0.00, 0.06)

    single = make_record(p_offsets=(0.4, None, None))
    time, source, n_models = weak_phase_label(single, "P")
    assert (source, n_models) == ("single", 1)
    assert time == pytest.approx(10.4)


def test_catalog_fallback_is_off_and_can_be_enabled():
    record = make_record(p_offsets=(None, None, None))
    assert weak_phase_label(record, "P")[0] is None
    time, source, _ = weak_phase_label(record, "P", allow_catalog=True)
    assert (time, source) == (10.0, "catalog")


def test_min_models_discards_single_model_labels():
    single = make_record(p_offsets=(0.2, None, None))
    time, source, n_models = weak_phase_label(single, "P", min_models=2)
    assert time is None and source == "none" and n_models == 0
    # A 2-of-3 agreement survives the consensus-only filter.
    consensus = make_record(p_offsets=(0.0, 0.05, 2.0))
    time, source, n_models = weak_phase_label(consensus, "P", min_models=2)
    assert source == "consensus" and n_models == 2
    assert time == pytest.approx(10.025)


def test_gpd_only_s_pick_can_be_excluded():
    record = make_record(s_offsets=(None, None, 1.0))
    assert weak_phase_label(record, "S")[0] == pytest.approx(26.0)
    config = {
        "models": ["phasenet", "eqtransformer", "gpd"],
        "min_confidence": 0.05,
        "agreement_s": 0.15,
        "allow_catalog": False,
        "sigma_s": {"consensus": 0.1, "single": 0.2, "catalog": 0.6},
    }
    time, source, _, sigma = label_phase(
        record, "S", {"excluded_models": ["gpd"]}, config
    )
    assert time is None and source == "none" and sigma == 0.0


def test_low_confidence_pick_is_ignored():
    record = make_record(p_offsets=(0.0, 0.05, 0.1))
    record["p_conf_phasenet"] = 0.01
    record["p_conf_eqtransformer"] = 0.01
    record["p_conf_gpd"] = 0.01
    assert weak_phase_label(record, "P")[0] is None


def test_largest_cluster_is_deterministic_on_size_ties():
    candidates = [("a", 0.0, 1.0), ("b", 5.0, 1.0)]
    cluster = largest_cluster(candidates, 0.15)
    assert cluster == [("a", 0.0, 1.0)]


def test_picks_from_probabilities_is_one_pick_per_phase():
    probs = np.zeros((3, 3001), dtype=np.float32)
    probs[0] = 1.0
    probs[1, 500] = 0.9
    probs[2, 1500] = 0.8
    picks = picks_from_probabilities(probs, 100.0, threshold=0.3)
    assert picks["p"] == pytest.approx(5.0)
    assert picks["s"] == pytest.approx(15.0)


def test_s_pick_must_follow_p_and_threshold_applies():
    probs = np.zeros((3, 3001), dtype=np.float32)
    probs[1, 1000] = 0.9
    probs[2, 500] = 0.95  # before P -> not eligible
    probs[2, 1200] = 0.2  # below threshold
    picks = picks_from_probabilities(probs, 100.0, threshold=0.3)
    assert picks["p"] == pytest.approx(10.0)
    assert picks["s"] is None

    empty = picks_from_probabilities(np.full((3, 3001), 0.33), 100.0, threshold=0.3)
    assert empty["p"] is not None  # argmax still has probability 0.33


def test_jitter_moves_a_spike_and_zero_fills():
    x = torch.zeros(1, 3, 3001)
    x[0, :, 100] = 1.0
    generator = torch.Generator().manual_seed(3)
    shifted, shifts = jitter_batch(x, 7, generator)
    shift = int(shifts[0])
    assert shifted.shape == x.shape
    assert shifted[0, 0, 100 + shift] == pytest.approx(1.0)
    assert shifted[0, 0, 100].item() == 0.0 if shift else True
    # Exactly one non-zero sample remains in each channel.
    assert int((shifted[0, 0] != 0).sum()) == 1


def test_augmentation_keeps_shape_and_noise_raises_variance():
    generator = torch.Generator().manual_seed(11)
    x = torch.randn(8, 3, 3001)
    x = (x - x.mean(-1, keepdim=True)) / (x.std(-1, keepdim=True) + 1e-10)
    noised, _ = add_noise(x, (20.0, 20.0), generator)
    assert noised.shape == x.shape
    assert float(noised.std()) > float(x.std())

    scaled, gain = scale_channels(x, (0.5, 0.5))
    assert float(gain[0, 0]) == pytest.approx(0.5)
    assert torch.allclose(scaled, x * 0.5)


def test_augment_batch_applies_standardisation_after_jitter():
    generator = torch.Generator().manual_seed(5)
    x = torch.randn(4, 3, 3001) * 7.0
    augmented, shifts = augment_batch(
        x,
        {"jitter_s": 0.2, "channel_gain": (1.0, 1.0), "noise_snr_db": (60.0, 60.0)},
        lambda batch: (batch - batch.mean(-1, keepdim=True))
        / (batch.std(-1, keepdim=True) + 1e-10),
        100.0,
        generator,
    )
    assert augmented.shape == x.shape
    assert shifts.shape == (4,)
    assert abs(float(augmented.std()) - 1.0) < 0.1


def test_shift_and_filter_times_follows_jitter():
    times = [10.0, 29.95, None]
    shifted = shift_and_filter_times(times, np.array([5, 10, 0]), 100.0, 30.01)
    assert shifted[0] == pytest.approx(10.05)
    assert shifted[1] is None  # pushed past the window edge
    assert shifted[2] is None


def test_early_stopping_patience_and_best_epoch():
    stopper = EarlyStopping(patience=2, min_delta=0.001)
    assert stopper.update(0.5, 1) is True
    assert stopper.update(0.6, 2) is True
    assert stopper.update(0.6005, 3) is False
    assert not stopper.stopped
    assert stopper.update(0.4, 4) is False
    assert stopper.stopped
    assert stopper.best_epoch == 2


def test_combined_f1_ignores_phases_without_references():
    scores = {
        "P": {"at_0.2s": {"n_reference": 10, "f1": 0.8}},
        "S": {"at_0.2s": {"n_reference": 0, "f1": 0.0}},
    }
    assert combined_f1(scores) == pytest.approx(0.8)
    scores["S"]["at_0.2s"] = {"n_reference": 10, "f1": 0.6}
    assert combined_f1(scores) == pytest.approx(0.7)
