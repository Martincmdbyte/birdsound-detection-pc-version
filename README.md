# Birdsound Detection, PC Version

This is the PC version of my Raspberry Pi bird sound project. Run it on a computer with a microphone and it prints the four highest BirdNET scores every second. I wanted to see what the model heard when a second sound overlapped a bird call, so the monitor shows all four guesses, even when none reaches the detection threshold.

## Run it on your computer

I used Windows, Python 3.10, and TensorFlow 2.15.1. The monitor uses the pretrained BirdNET model; the microphone capture, ranking, and logging run locally.

1. Download or clone this repository. Place your BirdNET acoustic model and its matching English labels beside `bird_monitor.py`. The script looks for `BirdNET_6K_GLOBAL_MODEL.tflite` and `labels_en.txt`. If your files have different names or already live elsewhere, edit `MODEL_PATH` and `LABELS_PATH` at the top. The [BirdNET model archive](https://birdnet-team.github.io/BirdNET-Analyzer/stable/models.html) is the upstream source. Use the acoustic model that accepts 144,000 waveform samples and the labels in their original order; a location model or a list from another release won't work as a substitute.
2. Open a terminal in the project folder and activate your Python 3.10 environment. Run:

   ```console
   python -m pip install -r requirements.txt
   python bird_monitor.py
   ```

3. Allow microphone access. After three seconds the first four predictions appear. Press Ctrl+C to stop. Each run gets a CSV in `bird_logs/`; no audio is saved.

Each clip covers three seconds of mono audio at 48 kHz. The next clip starts one second later, so adjacent clips share two seconds. A score of **0.70 or higher** is marked `HIGH`. The rankings still show up below that threshold. If you want an audible alert on Windows, set `BEEP = True`; `WATCH_LIST` can restrict alerts to particular names without removing other predictions from the log. Leave the beep off during playback experiments so the microphone doesn't pick it up.

## What happened when two sounds overlapped?

I made a recording of myself whistling and used it as the **human sound**. I ran the monitor three times: first with the human sound only, then with the bird sound only, and finally with both playing. The labels I tracked were the ones that usually ranked first in the solo runs: `Human` for my whistle (87 of 101 windows) and `Blue Grosbeak` for the bird recording (81 of 103). These are the model's labels; I didn't independently verify the bird species.

| Playback | Three-second windows | Human ≥ 0.70 | Blue Grosbeak ≥ 0.70 | Both ≥ 0.70 in the same window |
| --- | ---: | ---: | ---: | ---: |
| Human sound only | 101 | 29 | 0 | 0 |
| Bird sound only | 103 | 0 | 33 | 0 |
| Human and bird sounds | 126 | 1 | 4 | 0 |

Both labels appeared in the top four together in 11 of the 126 mixed windows. The monitor can report several labels; in this test it never gave both target labels a high score in the same window. These counts describe overlapping windows from one playback experiment, not independent sightings or a general accuracy estimate.

To repeat the test, change the optional `SESSION` setting before each run. It only labels the log. Normal listening starts immediately with no menu.

## Version 2

[v2/](v2/) adds a more careful version of the monitor next to this original, which stays unchanged. A label is confirmed only when it scores HIGH in 2 of the last 3 clips. Overlapping HIGH clips are joined into one detection with a start and end time. Each clip also gets an audio level check, and the monitor can analyse a WAV file as well as the microphone. A separate script re-scores logs from this original monitor using the same rule. Version 2 was written with help from an AI assistant. See the [version 2 README](v2/README.md) for the reasons behind each change, a test run, and its trade-offs.
