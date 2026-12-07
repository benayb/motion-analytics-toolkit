import numpy as np

from motion_analytics_toolkit import detect_active_segments, find_threshold_crossing


def test_find_threshold_crossing_rising_and_falling():
    signal = np.array([0, 0, 5, 5, 5, 0, 0, 5, 0])
    rising = find_threshold_crossing(signal, threshold=1, direction="rising")
    falling = find_threshold_crossing(signal, threshold=1, direction="falling")

    assert list(rising) == [2, 7]
    assert list(falling) == [5, 8]


def test_find_threshold_crossing_both_is_sorted_union():
    signal = np.array([0, 5, 0, 5, 0])
    both = find_threshold_crossing(signal, threshold=1, direction="both")
    assert list(both) == sorted(both)
    assert len(both) == 4


def test_detect_active_segments_basic():
    # active samples at indices 2-5 (len 4) and 10-10 (len 1)
    signal = np.zeros(15)
    signal[2:6] = 10
    signal[10] = 10

    segments = detect_active_segments(signal, threshold=1, min_duration=2)
    assert segments == [(2, 6)]  # the length-1 segment is filtered out


def test_detect_active_segments_min_duration_keeps_short_segments_when_allowed():
    signal = np.zeros(10)
    signal[5] = 10
    segments = detect_active_segments(signal, threshold=1, min_duration=1)
    assert segments == [(5, 6)]


def test_detect_active_segments_merges_short_gaps():
    signal = np.zeros(20)
    signal[2:6] = 10
    signal[8:12] = 10  # gap of 2 samples (indices 6,7) between segments

    no_merge = detect_active_segments(signal, threshold=1, min_duration=1, merge_gap=0)
    merged = detect_active_segments(signal, threshold=1, min_duration=1, merge_gap=2)

    assert no_merge == [(2, 6), (8, 12)]
    assert merged == [(2, 12)]


def test_detect_active_segments_treats_nan_as_below_threshold():
    signal = np.array([np.nan, np.nan, 5.0, 5.0, np.nan])
    segments = detect_active_segments(signal, threshold=1, min_duration=1)
    assert segments == [(2, 4)]


def test_detect_active_segments_no_activity_returns_empty():
    signal = np.zeros(10)
    assert detect_active_segments(signal, threshold=1, min_duration=1) == []
