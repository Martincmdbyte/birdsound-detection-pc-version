"""Listen for bird calls through a PC microphone and log the four highest scores."""

import csv
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import sounddevice as sd
import tensorflow as tf

PROJECT_FOLDER = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_FOLDER / "BirdNET_6K_GLOBAL_MODEL.tflite"
LABELS_PATH = PROJECT_FOLDER / "labels_en.txt"
LOG_FOLDER = PROJECT_FOLDER / "bird_logs"

# For a playback experiment, change this to "human sound only", "bird sound only",
# or "human and bird sounds". Leave it alone for everyday listening.
SESSION = "live"
MIN_SCORE = 0.70
WATCH_LIST = []  # Optional names for beep alerts. All labels compete for the top four.
BEEP = False
MODEL_RETURNS_LOGITS = True  # Set False only if your model already applies sigmoid.
SAMPLE_RATE = 48000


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


def listen():
    for path in (MODEL_PATH, LABELS_PATH):
        if not path.is_file():
            raise SystemExit(f"Missing {path.name}. Put it beside this script or edit its path at the top.")
    labels = load_labels()
    model = tf.lite.Interpreter(model_path=str(MODEL_PATH))
    model.allocate_tensors()
    input_tensor = model.get_input_details()[0]
    output_tensor = model.get_output_details()[0]
    if tuple(input_tensor["shape"]) != (1, 3 * SAMPLE_RATE) or input_tensor["dtype"] != np.float32:
        raise ValueError("This monitor expects a float32 waveform with 144,000 samples.")
    if tuple(output_tensor["shape"]) != (1, len(labels)):
        raise ValueError("The label count does not match the model's output.")
    if not 0 <= MIN_SCORE <= 1:
        raise ValueError("MIN_SCORE must be between 0 and 1.")

    wanted = {name.strip().casefold() for name in WATCH_LIST}
    known = {name.casefold() for pair in labels for name in pair if name}
    if wanted - known:
        raise ValueError("Name missing from the labels file: " + ", ".join(sorted(wanted - known)))

    LOG_FOLDER.mkdir(parents=True, exist_ok=True)
    log_path = LOG_FOLDER / f"{SESSION.replace(' ', '_')}_{datetime.now():%Y%m%d_%H%M%S_%f}.csv"
    print(f"Session: {SESSION} | Showing four labels per clip | HIGH = score >= {MIN_SCORE:.2f}")
    print(f"Saving to {log_path}")

    recent = []
    last_matches = set()
    windows = 0
    rows = 0
    second = timedelta(seconds=1)

    with open(log_path, "x", newline="", encoding="utf-8") as file:
        log = csv.writer(file)
        log.writerow(["session", "clip", "window_start", "window_end", "rank", "common_name",
                      "scientific_name", "model_score", "meets_threshold", "threshold"])
        file.flush()
        try:
            with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32") as mic:
                print("Listening. Press Ctrl+C to stop.")
                end = datetime.now().astimezone()
                while True:
                    block, overflow = mic.read(SAMPLE_RATE)
                    if overflow:
                        print("Missed some audio. Starting a fresh clip.")
                        recent.clear()
                        last_matches.clear()
                        end = datetime.now().astimezone()
                        continue
                    end += second
                    recent.append(block[:, 0])
                    if len(recent) < 3:
                        continue

                    # Keep two seconds for the next clip so a call at the boundary isn't cut off.
                    clip = np.concatenate(recent)
                    recent.pop(0)
                    start = end - 3 * second
                    model.set_tensor(input_tensor["index"], clip.reshape(1, -1))
                    model.invoke()
                    scores = model.get_tensor(output_tensor["index"])[0]
                    if MODEL_RETURNS_LOGITS:
                        scores = 1 / (1 + np.exp(-np.clip(scores, -80, 80)))

                    if not np.isfinite(scores).all():
                        raise ValueError("Model returned a non-finite score.")

                    windows += 1
                    print(f"\nClip {windows} | {start:%H:%M:%S} to {end:%H:%M:%S}")
                    top_four = np.argsort(-scores, kind="stable")[:4]
                    matches = set()
                    for rank, index in enumerate(top_four, start=1):
                        common, scientific = labels[index]
                        score = float(scores[index])
                        high = score >= MIN_SCORE
                        mark = "HIGH" if high else "below threshold"
                        print(f"  {rank}. {common:<30} {score:.4f}  {mark}")
                        log.writerow([SESSION, windows, start.isoformat(timespec="milliseconds"),
                                      end.isoformat(timespec="milliseconds"), rank, common,
                                      scientific, score, high, MIN_SCORE])
                        if high and (not wanted or common.casefold() in wanted or scientific.casefold() in wanted):
                            matches.add(index)
                        rows += 1
                    file.flush()
                    if BEEP and matches - last_matches:
                        import winsound
                        winsound.MessageBeep()
                    last_matches = matches
        except KeyboardInterrupt:
            print(f"\nStopped. {windows} clips checked, {rows} ranked predictions saved.")


if __name__ == "__main__":
    listen()
