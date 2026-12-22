# Real-event and listening study handoff

## Data availability

The local manifests classify whole recordings. They do not supply verified
event onsets, offsets, affected frequencies or component diagnoses. The
[DCASE dataset inventory](https://dcase-repo.github.io/dcase_datalist/datasets_anomalous.html)
distinguishes strong annotations. [Domestic sound-event data](https://dcase.community/challenge2019/task-sound-event-detection-in-domestic-environments)
can support a timing or nuisance-control study. Its event categories cannot
be substituted for fan or pump faults. [MIMII DG](https://zenodo.org/records/6529888)
is a candidate for domain shift, without verified time-frequency fault
annotations here. No new recordings were downloaded or sent anywhere.

## Blinded pilot

Run python tools/research/annotations.py from the project root after full
training. This draws six recordings per clip label and machine type from
development id_04 with seed 2026, excluding the first eleven of each label
to avoid the earlier injection backgrounds. Each is a 10-second, 16 kHz
channel-zero copy. The pack is for local development review. Balanced clip
labels cannot establish an event prevalence in appliances.

- The review folder under ml/artifacts/annotation contains 24 anonymized
  filenames and blank.csv. Keep private.json and predictions.json outside
  annotators' view. Filenames conceal classes, not recognizable sounds.
- Two reviewers independently inspect raw audio and its spectrogram,
  without any heatmap, model score or class. Mark an observable change
  from the surrounding operating sound. Avoid mechanical interpretation.
  Record onset and offset in seconds and frequency limits in Hz. Duplicate
  the row for additional distinct intervals. Use event, none or uncertain.
  Leave numeric cells empty for the latter two decisions. Mark ambiguous
  background interference or missing operating context uncertain.
- Resolve disagreements without seeing predictions. Preserve both initial
  reviews plus an adjudicated copy under the ignored artifacts directory.
  Do not overwrite blank.csv or put recorded media in version control.
- Run python tools/research/annotations.py --adjudicated
  ml/artifacts/annotation/adjudicated.csv on one line. The tool refuses
  missing, pending, duplicate or invalid labels and changed source audio.
  It excludes uncertain clips, counts false triggers on reviewed negatives
  and assigns events one-to-one by maximum number of temporal matches at
  IoU >= .5, breaking ties by total overlap. Frequency IoU and temporal IoU
  are medians over matches only. Report detection misses alongside them.

## Listening and real device protocol

**The target host is a loud VM.** Record client-side near the appliance.
Background noise can invalidate comparisons. Check host capability and
HTTPS before mobile capture. Respect consent and exclude private speech.
Use comparable microphone distance, gain, load and operating conditions.
Do not create faults or change equipment for this test.

Have independent listeners rate clarity and added artifacts on held-out
examples. Randomize which model is presented first, include unchanged
level-matched repeat controls, and keep model labels concealed until all
ratings are final. The existing dashboard randomizes enhancement order,
but the original remains recognizable. Use a separate trial assignment
for unchanged repeats. Record listening hardware and exclude trials
with playback errors. Summarize paired preferences by independent listener
and source unit. Do not count clicks or repeats as independent listeners.

On actual low-power hardware measure end-to-end p50 and p95 using the same
10-second inputs after warmup. Log device, browser, provider, sample rate,
audio decoding, preprocessing, model, localization, enhancement and peak
memory. Keep cold load separate. Browser VM forward timing is insufficient
for the two-second laptop and five-second phone targets.

No external reviewer labels, listener preferences or physical device
timings have been supplied. The pack and frozen predictions are ready,
and none of those outcomes is claimed.
