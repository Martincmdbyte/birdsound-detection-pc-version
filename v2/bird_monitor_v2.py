"""Bird sound monitor, version 2.

The original bird_monitor.py is unchanged. Version 2 keeps the same BirdNET
model, three-second clips and one-second step, and adds:

1. Confirmed detections. A label counts as a detection only when it scores
   HIGH (>= MIN_SCORE) in at least CONFIRM_NEEDED of the last CONFIRM_WINDOW
   clips. One loud second that fools the model once is not enough.
2. Detection events. Because clips overlap by two seconds, one bird call is
   seen by several clips. Version 2 joins those clips into one event with a
   start, an end and a peak score, and saves the events to their own CSV.
3. Smoothed scores. Next to each label's score for this clip, the monitor
   shows and logs its average over the last SMOOTH_CLIPS clips. A steady
   average is easier to trust than one jumpy reading. The top four are still
   ranked by this clip's score, so the logs line up with the original's.
4. Audio level checks. Each clip's loudness is measured in dBFS. Very quiet
   clips (a muted or unplugged mic) and clipped clips (input too loud) are
   flagged, because the model's scores mean little in either case.
5. A WAV file mode. Run it on a recording instead of the microphone, and the
   same file always gives the same results:
       python v2/bird_monitor_v2.py path/to/recording.wav
   With no file name it listens to the microphone, like the original.

Version 2 was written with help from an AI assistant (Claude).
"""

import csv
import sys
import wave
from datetime import datetime
from pathlib import Path

import numpy as np
import tensorflow as tf

PROJECT_FOLDER = Path(__file__).resolve().parent.parent  # The repository folder.
MODEL_PATH = PROJECT_FOLDER / "BirdNET_6K_GLOBAL_MODEL.tflite"
LABELS_PATH = PROJECT_FOLDER / "labels_en.txt"
LOG_FOLDER = PROJECT_FOLDER / "bird_logs"

# Same settings as the original.
SESSION = "live"
MIN_SCORE = 0.70
WATCH_LIST = []  # Optional names for beep alerts.
BEEP = False
MODEL_RETURNS_LOGITS = True
SAMPLE_RATE = 48000
CLIP_SECONDS = 3

# New in version 2.
SMOOTH_CLIPS = 3     # Average each label over the last 3 clips.
CONFIRM_WINDOW = 3   # Look at the last 3 clips ...
CONFIRM_NEEDED = 2   # ... and confirm a label if it was HIGH in at least 2 of them.
QUIET_DBFS = -60.0   # Quieter than this: probably a muted or disconnected mic.
CLIPPED_LEVEL = 0.99  # A sample this close to full scale means the input is too loud.


# ---------------------------------------------------------------------------
# Setup (same checks as the original)
# ---------------------------------------------------------------------------


def load_labels():
    names = []
    with open(LABELS_PATH, encoding="utf-8-sig") as file:
        for line in file:
            label = line.strip()
            if not label:
                raise ValueError("The label file contains a blank line.")
            scientific, separator, common = label.partition("_")
            names.append((common.strip(), scientific.strip()) if separator else (label, ""))
    return names


def load_model(labels):
    model = tf.lite.Interpreter(model_path=str(MODEL_PATH))
    model.allocate_tensors()
    input_tensor = model.get_input_details()[0]
    output_tensor = model.get_output_details()[0]
    if tuple(input_tensor["shape"]) != (1, CLIP_SECONDS * SAMPLE_RATE) or input_tensor["dtype"] != np.float32:
        raise ValueError("This monitor expects a float32 waveform with 144,000 samples.")
    if tuple(output_tensor["shape"]) != (1, len(labels)):
        raise ValueError("The label count does not match the model's output.")
    return model, input_tensor["index"], output_tensor["index"]


def check_settings(labels):
    if not 0 <= MIN_SCORE <= 1:
        raise ValueError("MIN_SCORE must be between 0 and 1.")
    if not 1 <= CONFIRM_NEEDED <= CONFIRM_WINDOW:
        raise ValueError("CONFIRM_NEEDED must be between 1 and CONFIRM_WINDOW.")
    wanted = {name.strip().casefold() for name in WATCH_LIST}
    known = {name.casefold() for pair in labels for name in pair if name}
    if wanted - known:
        raise ValueError("Name missing from the labels file: " + ", ".join(sorted(wanted - known)))
    return wanted


# ---------------------------------------------------------------------------
# Scoring one clip
# ---------------------------------------------------------------------------


def score_clip(model, input_index, output_index, clip):
    model.set_tensor(input_index, clip.reshape(1, -1).astype(np.float32))
    model.invoke()
    scores = model.get_tensor(output_index)[0]
    if MODEL_RETURNS_LOGITS:
        scores = 1 / (1 + np.exp(-np.clip(scores, -80, 80)))
    if not np.isfinite(scores).all():
        raise ValueError("Model returned a non-finite score.")
    return scores


def audio_level(clip):
    """Loudness in dBFS: 0 is the loudest a sound card can record, -60 is very quiet.

    RMS (root mean square) is the usual way to measure average loudness.
    The tiny 1e-12 stops log10(0) from failing on pure silence, and the result
    is floored at -120 dBFS, which is already far below any real microphone.
    """
    rms = float(np.sqrt(np.mean(clip ** 2)))
    return max(20 * np.log10(rms + 1e-12), -120.0)


def level_note(clip, level):
    if level < QUIET_DBFS:
        return "quiet"
    if np.max(np.abs(clip)) >= CLIPPED_LEVEL:
        return "clipped"
    return "ok"


# ---------------------------------------------------------------------------
# Confirmation and events
# ---------------------------------------------------------------------------
# All of the monitor's memory lives in one dictionary called "state", so the
# same functions work for the microphone and for a WAV file.


def new_state():
    return {
        "recent_scores": [],  # Score arrays from the last SMOOTH_CLIPS clips.
        "recent_high": [],    # For the last CONFIRM_WINDOW clips: the set of HIGH label indexes.
        "recent_clips": [],   # For the same clips: (clip number, start second).
        "open_events": {},    # Label index -> the event that is still going on.
        "finished_events": [],
    }


def update_state(state, clip_number, start_s, end_s, scores):
    """Add one clip's scores. Returns (smoothed scores, newly confirmed label indexes)."""
    # 1. Smoothing: keep the last few score arrays and average them.
    state["recent_scores"].append(scores)
    if len(state["recent_scores"]) > SMOOTH_CLIPS:
        state["recent_scores"].pop(0)
    smoothed = np.mean(state["recent_scores"], axis=0)

    # 2. Which labels are HIGH in this clip? Every label is checked, not only the top four.
    high_now = set(np.flatnonzero(scores >= MIN_SCORE).tolist())
    state["recent_high"].append(high_now)
    state["recent_clips"].append((clip_number, start_s))
    if len(state["recent_high"]) > CONFIRM_WINDOW:
        state["recent_high"].pop(0)
        state["recent_clips"].pop(0)

    # 3. Count, for every label that was HIGH recently, how many recent clips it was HIGH in.
    counts = {}
    for high_set in state["recent_high"]:
        for index in high_set:
            counts[index] = counts.get(index, 0) + 1

    # 4. Start an event when a label reaches CONFIRM_NEEDED, or extend one that is open.
    newly_confirmed = set()
    for index, count in counts.items():
        if index in state["open_events"]:
            event = state["open_events"][index]
            if index in high_now:
                event["last_clip"] = clip_number
                event["end_s"] = end_s
                event["high_clips"] += 1
                event["peak_score"] = max(event["peak_score"], float(scores[index]))
        elif count >= CONFIRM_NEEDED and index in high_now:
            # The event began at the earliest recent clip where this label was HIGH.
            first_clip, first_start = clip_number, start_s
            for position in range(len(state["recent_high"])):
                if index in state["recent_high"][position]:
                    first_clip, first_start = state["recent_clips"][position]
                    break
            state["open_events"][index] = {
                "label_index": index,
                "first_clip": first_clip,
                "last_clip": clip_number,
                "start_s": first_start,
                "end_s": end_s,
                "high_clips": count,
                "peak_score": float(scores[index]),
            }
            newly_confirmed.add(index)

    # 5. Close an event once its label has not been HIGH in any of the recent clips.
    for index in list(state["open_events"]):
        if counts.get(index, 0) == 0:
            state["finished_events"].append(state["open_events"].pop(index))

    return smoothed, newly_confirmed


def close_all_events(state):
    for index in list(state["open_events"]):
        state["finished_events"].append(state["open_events"].pop(index))


# ---------------------------------------------------------------------------
# Where the audio comes from
# ---------------------------------------------------------------------------


def read_wav(path):
    """Read a 16-bit PCM WAV file as mono float32 at SAMPLE_RATE."""
    with wave.open(str(path), "rb") as file:
        if file.getsampwidth() != 2:
            raise SystemExit("Please use a 16-bit PCM WAV file.")
        channels = file.getnchannels()
        rate = file.getframerate()
        raw = file.readframes(file.getnframes())
    audio = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)  # Mix stereo down to mono.
    if rate != SAMPLE_RATE:
        # Simple linear resampling. Good enough for a test; for careful work,
        # convert the file to 48 kHz with an audio editor first.
        print(f"Resampling from {rate} Hz to {SAMPLE_RATE} Hz.")
        old_times = np.arange(len(audio)) / rate
        new_times = np.arange(int(len(audio) * SAMPLE_RATE / rate)) / SAMPLE_RATE
        audio = np.interp(new_times, old_times, audio).astype(np.float32)
    return audio


def seconds_from_wav(path):
    """Give the file one second at a time, like the microphone does."""
    audio = read_wav(path)
    for start in range(0, len(audio) - SAMPLE_RATE + 1, SAMPLE_RATE):
        yield audio[start:start + SAMPLE_RATE], False


def seconds_from_mic():
    import sounddevice as sd  # Only needed for the microphone, so imported here.
    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32") as mic:
        print("Listening. Press Ctrl+C to stop.")
        while True:
            block, overflow = mic.read(SAMPLE_RATE)
            yield block[:, 0], bool(overflow)


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------


def run(wav_path=None):
    for path in (MODEL_PATH, LABELS_PATH):
        if not path.is_file():
            raise SystemExit(f"Missing {path.name}. Put it in the repository folder or edit its path at the top.")
    labels = load_labels()
    model, input_index, output_index = load_model(labels)
    wanted = check_settings(labels)

    session = SESSION if wav_path is None else f"file {Path(wav_path).stem}"
    LOG_FOLDER.mkdir(parents=True, exist_ok=True)
    stamp = f"{datetime.now():%Y%m%d_%H%M%S_%f}"
    clip_log_path = LOG_FOLDER / f"v2_{session.replace(' ', '_')}_{stamp}_clips.csv"
    event_log_path = LOG_FOLDER / f"v2_{session.replace(' ', '_')}_{stamp}_detections.csv"
    print(f"Session: {session} | HIGH = score >= {MIN_SCORE:.2f} | "
          f"confirmed = HIGH in {CONFIRM_NEEDED} of the last {CONFIRM_WINDOW} clips")
    print(f"Saving to {clip_log_path.name} and {event_log_path.name} in {LOG_FOLDER}")

    source = seconds_from_mic() if wav_path is None else seconds_from_wav(wav_path)
    state = new_state()
    recent = []
    clips = 0
    seconds = 0  # Seconds of audio since the start (or since the last restart).
    level_counts = {"ok": 0, "quiet": 0, "clipped": 0}

    with open(clip_log_path, "x", newline="", encoding="utf-8") as file:
        log = csv.writer(file)
        log.writerow(["session", "clip", "window_start_s", "window_end_s", "wall_clock_end",
                      "audio_level_dbfs", "audio_check", "rank", "common_name", "scientific_name",
                      "model_score", "smoothed_score", "meets_threshold", "confirmed", "threshold"])
        try:
            for block, overflow in source:
                seconds += 1
                if overflow:
                    # Same as the original: a gap in the audio means the clip
                    # would join two moments that were not next to each other.
                    print("Missed some audio. Starting a fresh clip.")
                    recent.clear()
                    close_all_events(state)
                    finished = state["finished_events"]
                    state = new_state()
                    state["finished_events"] = finished
                    continue
                recent.append(block)
                if len(recent) < CLIP_SECONDS:
                    continue

                clip = np.concatenate(recent)
                recent.pop(0)  # Keep two seconds for the next clip.
                clips += 1
                start_s, end_s = seconds - CLIP_SECONDS, seconds
                wall_clock = datetime.now().astimezone().isoformat(timespec="milliseconds") if wav_path is None else ""

                level = audio_level(clip)
                check = level_note(clip, level)
                level_counts[check] += 1

                scores = score_clip(model, input_index, output_index, clip)
                smoothed, newly_confirmed = update_state(state, clips, start_s, end_s, scores)
                confirmed_now = set(state["open_events"])

                note = "" if check == "ok" else f"  [{check} audio, {level:.0f} dBFS]"
                print(f"\nClip {clips} | {start_s}s to {end_s}s{note}")
                top_four = np.argsort(-scores, kind="stable")[:4]
                for rank, index in enumerate(top_four, start=1):
                    common, scientific = labels[index]
                    high = scores[index] >= MIN_SCORE
                    mark = "CONFIRMED" if index in confirmed_now else ("HIGH" if high else "")
                    print(f"  {rank}. {common:<30} now {scores[index]:.3f}  avg {smoothed[index]:.3f}  {mark}")
                    log.writerow([session, clips, start_s, end_s, wall_clock, round(level, 1), check, rank,
                                  common, scientific, float(scores[index]), float(smoothed[index]),
                                  bool(high), index in confirmed_now, MIN_SCORE])
                for index in newly_confirmed:
                    print(f"  >>> Detection confirmed: {labels[index][0]}")
                file.flush()

                # Beep only when a detection is newly confirmed, not on every HIGH clip.
                alert = [i for i in newly_confirmed
                         if not wanted or labels[i][0].casefold() in wanted or labels[i][1].casefold() in wanted]
                if BEEP and alert:
                    import winsound
                    winsound.MessageBeep()
        except KeyboardInterrupt:
            pass

    close_all_events(state)
    write_events(event_log_path, session, state["finished_events"], labels)
    print(f"\nStopped. {clips} clips checked. Audio checks: {level_counts}.")
    print(f"{len(state['finished_events'])} confirmed detections saved to {event_log_path.name}:")
    for event in sorted(state["finished_events"], key=lambda e: e["start_s"]):
        print(f"  {event['start_s']:>5}s to {event['end_s']:>5}s  {labels[event['label_index']][0]:<30} "
              f"peak {event['peak_score']:.3f}  ({event['high_clips']} HIGH clips)")


def write_events(path, session, events, labels):
    with open(path, "x", newline="", encoding="utf-8") as file:
        log = csv.writer(file)
        log.writerow(["session", "common_name", "scientific_name", "start_s", "end_s",
                      "first_clip", "last_clip", "high_clips", "peak_score"])
        for event in sorted(events, key=lambda e: e["start_s"]):
            common, scientific = labels[event["label_index"]]
            log.writerow([session, common, scientific, event["start_s"], event["end_s"],
                          event["first_clip"], event["last_clip"], event["high_clips"],
                          round(event["peak_score"], 4)])


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else None)
