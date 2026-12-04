"""Apply the version 2 confirmation rule to a log from the ORIGINAL monitor.

The original bird_monitor.py saved the top four labels for every clip. This
script reads one of those CSV files and asks: if a label had to be HIGH in
CONFIRM_NEEDED of the last CONFIRM_WINDOW clips, how many confirmed
detections would there be, and how many single HIGH clips would be ignored?

Usage:
    python v2/rescore_log.py bird_logs/human_and_bird_sounds_20261120_101500_000000.csv

It only uses what the original log contains (the top four per clip), so a
label that was HIGH but outside the top four cannot be counted. With a
threshold of 0.70 that is very unlikely.
"""

import csv
import sys

CONFIRM_WINDOW = 3
CONFIRM_NEEDED = 2


def read_high_clips(path):
    """Return {clip number: set of common names that were HIGH in that clip}."""
    high = {}
    with open(path, encoding="utf-8") as file:
        for row in csv.DictReader(file):
            clip = int(row["clip"])
            if clip not in high:
                high[clip] = set()
            if row["meets_threshold"] == "True":
                high[clip].add(row["common_name"])
    return high


def rescore(high):
    clips = sorted(high)
    names = set()
    for clip in clips:
        names |= high[clip]

    summary = {}
    for name in sorted(names):
        high_clips = 0
        confirmed_clips = 0
        events = 0
        in_event = False
        for position, clip in enumerate(clips):
            is_high = name in high[clip]
            if is_high:
                high_clips += 1
            # The window is this clip and the CONFIRM_WINDOW - 1 clips before it.
            window = clips[max(0, position - CONFIRM_WINDOW + 1):position + 1]
            count = sum(1 for c in window if name in high[c])
            if is_high and count >= CONFIRM_NEEDED:
                confirmed_clips += 1
                if not in_event:
                    events += 1
                    in_event = True
            if count == 0:
                in_event = False
        summary[name] = {"high_clips": high_clips, "confirmed_clips": confirmed_clips, "events": events}
    return len(clips), summary


def main():
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python v2/rescore_log.py path/to/original_log.csv")
    clip_count, summary = rescore(read_high_clips(sys.argv[1]))
    print(f"{clip_count} clips. Rule: HIGH in {CONFIRM_NEEDED} of the last {CONFIRM_WINDOW} clips.\n")
    print(f"{'Label':<32}{'HIGH clips':>12}{'confirmed clips':>17}{'detections':>12}")
    for name, counts in sorted(summary.items(), key=lambda item: -item[1]["high_clips"]):
        print(f"{name:<32}{counts['high_clips']:>12}{counts['confirmed_clips']:>17}{counts['events']:>12}")


if __name__ == "__main__":
    main()
