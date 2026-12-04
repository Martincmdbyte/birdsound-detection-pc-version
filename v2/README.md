# Bird sound monitor, version 2

Version 2 sits beside the original [bird_monitor.py](../bird_monitor.py), which is unchanged. It uses the same BirdNET model, the same three-second clips with a one-second step, and the same 0.70 threshold. What changes is how it turns those scores into a decision.

Version 2 was written with help from an AI assistant (Claude). I reviewed and ran it, and the results below come from that run.

## Why change anything?

In the original, every clip that scored 0.70 or higher was marked `HIGH`. Because clips overlap by two seconds, one bird call shows up in several clips. A single odd sound, like a door or a cough, can also push one clip over the threshold once. The original README already notes that its counts are "overlapping windows ... not independent sightings". Version 2 fixes that directly.

## What changed, and why

| Change | Why it helps |
|---|---|
| **Confirmed detections**: a label must be HIGH in 2 of the last 3 clips (`CONFIRM_NEEDED`, `CONFIRM_WINDOW`) | A real call usually lasts long enough to appear in neighbouring clips. A one-clip spike is more likely to be a mistake. Set `CONFIRM_NEEDED = 1` to get the original behaviour back. |
| **Detection events**: neighbouring HIGH clips join into one event with a start, an end and a peak score, saved to a separate `_detections.csv` | One call is counted once, not once per overlapping clip. The events file can be read as a list of sightings. |
| **Smoothed score**: each label's average over the last 3 clips is printed and logged next to its current score | A steady average is easier to trust than one jumpy number. The top four are still ranked by the current clip's score, so the logs line up with the original. |
| **Audio level check**: each clip's loudness in dBFS, flagged `quiet` below −60 dBFS or `clipped` at full scale | If the mic is muted or the input is overloaded, the scores mean little. The flag shows up on screen and in the log. |
| **WAV file mode**: `python v2/bird_monitor_v2.py recording.wav` | Runs the same pipeline on a recording, one second at a time, so the playback experiment can be repeated exactly. It handles stereo files (mixed to mono) and other sample rates (simple linear resampling). |
| **Beep only on a new confirmed detection** | Fewer alerts for the same call. |
| **`rescore_log.py`** | Applies the 2-of-3 rule to a log from the original monitor, so the earlier playback experiment can be re-scored without recording again. |
| **`test_confirmation.py`** | Five small checks with made-up scores (a single spike, two in a row, a gap of one, a long call, two separate calls) that show the rule does what this table says. |

## Test run on a real recording

I ran version 2 on the 2-minute example soundscape from the [BirdNET-Analyzer repository](https://github.com/birdnet-team/BirdNET-Analyzer), using the BirdNET V2.4 global 6K model (FP32).

| | Original rule (any HIGH clip) | Version 2 (HIGH in 2 of 3) |
|---|---:|---:|
| Clips checked | 118 | 118 |
| HIGH clips | 5 | 5 |
| Reported detections | 5 HIGH clips across 3 labels | **1 detection**: Dark-eyed Junco, 42 s to 46 s, peak 0.884 |

The single-clip hits that version 2 did not confirm were Black-capped Chickadee (0 s), House Finch (85 s) and one earlier Dark-eyed Junco clip (35 s).

**Honest reading:** this recording has no per-second answer key, so I can't say which of those single hits were real birds. Version 2 is more cautious. It should give fewer false alarms, but it can also miss a short call heard in only one clip. That is the trade-off `CONFIRM_NEEDED` controls. To measure it properly, play a recording with known call times and compare the detections file against them.

## Run it

Use the same environment and model files as the original. Put `BirdNET_6K_GLOBAL_MODEL.tflite` and `labels_en.txt` in the repository folder, or edit the paths at the top of the script.

```console
python v2/bird_monitor_v2.py                    # listen to the microphone, Ctrl+C to stop
python v2/bird_monitor_v2.py my_recording.wav   # analyse a 16-bit WAV file
python v2/rescore_log.py bird_logs/<original log>.csv
python v2/test_confirmation.py                  # run from inside v2/
```

Each run writes two files to `bird_logs/`: `v2_..._clips.csv` (the top four per clip, with the smoothed score, audio level and confirmed flag) and `v2_..._detections.csv` (one row per confirmed detection). No audio is saved.

I tested this with TensorFlow 2.22 on Python 3.13 in WAV mode. The microphone path uses the same `sounddevice` calls as the original, but I have not run it on a live microphone.
