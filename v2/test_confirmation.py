"""Checks for the version 2 confirmation logic, using made-up scores.

No microphone or BirdNET model is needed (TensorFlow must still be installed,
because the monitor imports it). Run from the repository folder:
    python v2/test_confirmation.py
"""

import numpy as np

import bird_monitor_v2 as monitor


def feed(high_pattern):
    """Feed clips where label 0 is HIGH (0.9) or LOW (0.1) following the pattern."""
    state = monitor.new_state()
    for clip_number, is_high in enumerate(high_pattern, start=1):
        scores = np.array([0.9 if is_high else 0.1, 0.05])
        monitor.update_state(state, clip_number, clip_number - 1, clip_number + 2, scores)
    monitor.close_all_events(state)
    return state["finished_events"]


def check(name, pattern, expected_events):
    events = feed(pattern)
    assert len(events) == expected_events, f"{name}: expected {expected_events}, got {len(events)}"
    print(f"ok  {name}: {len(events)} detection(s)")
    return events


# One HIGH clip on its own is not enough.
check("single spike", [0, 0, 1, 0, 0, 0], 0)
# Two HIGH clips in a row confirm a detection.
check("two in a row", [0, 1, 1, 0, 0, 0], 1)
# HIGH, gap, HIGH is still 2 of the last 3.
events = check("gap of one", [1, 0, 1, 0, 0, 0], 1)
assert events[0]["first_clip"] == 1 and events[0]["start_s"] == 0, "event should start at the first HIGH clip"
assert events[0]["last_clip"] == 3
# A long call stays one detection, it is not counted again every second.
check("long call", [1, 1, 1, 1, 1, 1, 0, 0, 0], 1)
# Two calls with three quiet clips between them are two detections.
check("two calls", [1, 1, 0, 0, 0, 1, 1], 2)
print("All confirmation checks passed.")
