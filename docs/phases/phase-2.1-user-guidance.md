# Phase 2.1 event confidence and safety

**Experimental.** No appliance type has confirmed detection or localization
performance. Neither catalog entry has human approval. No possible cause or
physical check is currently available to the user. The presentation layer
operates on CPU in the research checkout. No production app was launched.

## Confidence policy

The [registered display policy](../../experiments/phase-2/guidance-registry.json)
was recorded before testing. Its nominal tail fractions were chosen for
triage on healthy data. They have no validated false alarm interpretation.
The architecture registry has a different format and remains unchanged.

1. Use an identical frozen detector, feature pipeline and healthy-score
   transformation for the same asset, mode and recording duration. The
   caller must give these a common profile identifier and supply only
   quality-screened, user-declared healthy recordings. Never fit the
   transform on the analyzed clip. Build each reference with
   `Reference.measured(audio, positive_z_heatmap, profile)`.
2. Compare the localized event's maximum positive residual z with the
   maximum of that same statistic across each healthy recording. Comparing
   with full-recording maxima includes healthy clips without a triggered
   event. A matched duration matters because maxima depend on exposure.
   SHA-256 of canonical float32 mono samples excludes the analyzed clip
   and deduplicates identical references. Conflicting repeated scores or
   mismatched profiles raise errors. Re-encoded near-duplicates still need
   upstream provenance checks.
3. Percentile equals 100 times the number of strictly smaller healthy
   maxima divided by the distinct reference count. Ties count against
   elevation. Display wording rounds down. No AUC, accuracy, model quality
   score or failure probability enters this calculation.
4. Below 80, suppress the event. From 80 inclusive, display a possible
   event with re-record guidance. From 95 inclusive, permit elevated
   status with at least five references. One to four clips cap the tier
   at possible and require explicit low-reliability wording. Zero clips
   give zero_shot and insufficient_baseline_information without a percentile.
   Five clips allow only 20-point rank increments. Even 100% simply means
   the peak exceeded every available healthy maximum.
5. Keep system reliability experimental until pre-registered detection
   and localization confirmation passes for the relevant type. No runtime
   flag can promote system reliability in this output.

## Interface and evidence

Use [guidance.present](../../ml/src/pulsecheck_ml/evaluation/guidance.py)
as the presentation boundary. The older Analysis object is internal to
research. The [input schema](../../experiments/phase-2/guidance-input.schema.json)
expects machine type, duration, quality, reported danger signs, optional
hazard categories and measured regions. An empty hazard list explicitly
declares no known hazard. Omission defaults to restricted handling.
Do not allow user-entered scores or arbitrary cause text.

~~~python
from pathlib import Path
from pulsecheck_ml.evaluation.guidance import Reference, Request, present
from pulsecheck_ml.evaluation.output import Region

# measured_events comes from localization.events. Region derives duration.
regions = tuple(
    Region(**{k: v for k, v in e.items() if k != "duration_seconds"}) for e in measured_events
)
request = Request(
    machine_type=machine,
    recording_duration_seconds=duration,
    recording_quality=quality,
    danger_signs_reported=signs,
    hazards=hazards,
    events=regions,
)
refs = [Reference.measured(x, h, profile) for x, h in healthy_audio_and_maps]
result = present(request, audio, profile, refs, audit_path=Path("ml/artifacts/guidance.jsonl"))
payload = result.model_dump_json()
~~~

The [serialization contract](../../experiments/phase-2/output.schema.json)
contains baseline type, count and reliability, system status and note,
reported signs, analysis status, events, closing guidance and limitations.
Each event retains time and frequency bounds, peak z, duration, a measured
pattern and its evidence, percentile and tier, any permitted reviewed
entries and optional audio names. The caller must supply existing clips
named event_01_original.wav and event_01_enhanced.wav or the corresponding
one-based event number. Other names are withheld. No audio is created here.
Never use deserialized presentation data as authorization for advice.

A region lasting at least 250 ms with upper edge at most 250 Hz is labeled
low_frequency_increase. Otherwise, at the same minimum duration, bandwidth
of at least 2,000 Hz yields broadband_increase and at most 150 Hz yields
narrowband. All other regions are unclassified. These are provisional
descriptions of elevated residuals. They do not establish increased sound
power, periodicity, a harmonic source or a particular fault. Repetition rate
is null because the region alone cannot establish a pulse train.

## Catalog and review

The [YAML](../../ml/configs/user_guidance/possible_causes.yaml) and
[entry schema](../../ml/configs/user_guidance/possible_causes.schema.json)
require a unique ID, positive version, acoustic pattern, appliance types,
safety tier, association, suggested checks, power-off flag, source URL,
review status, reviewer and review date. The validator checks duplicate IDs,
closed wording, mandatory review metadata and safety constraints. Review
must occur in version control with a human reviewer and a nonfuture date.
Increment the version and reset to draft after edits. The software cannot
authenticate a named reviewer. The trusted catalog must remain read-only
to users. Both records have null reviewer and date.

| Entry | Pattern | Tier | Review | Scope of manufacturer source |
| --- | --- | --- | --- | --- |
| fan-low-001 v1 | low_frequency_increase | standard | draft | [Duux](https://duux.com/pages/faq/whisper-essence-vibration-cs) discusses visible vibration and imbalance in a particular fan. |
| pump-broad-001 v1 | broadband_increase | hazardous_appliance | draft | [Grundfos](https://www.grundfos.com/solutions/support/faq/the-pump-is-making-loud-noises--what-should-i-do-) lists trapped air as one possibility for loud pump noise. |

Neither reference validates the chosen frequency boundaries or a causal
inference from a residual map. Do not promote these mappings on that basis.

## Safety controls

| Rules | Enforcement |
| --- | --- |
| S1, S2 | Only reviewed entries from the fixed catalog matching appliance and measured pattern. Association text and checks are closed vocabularies. Normal guidance explains that harmless explanations are possible. |
| S3, S4, S5 | No contact instructions are supported, including those requesting power-off. The only external observation is at a distance. Contact, repairs and disassembly fail validation. |
| S6 | Gas power, pressure, high voltage, refrigerant, combustion, unknown hazards and all pumps bypass cause lookup. Restrict to repeat recording and referral. |
| S7 | Burning smell, smoke, sparks, gas odor, leaks, overheating or electrical tingling override baseline, quality and all suggestions. Stop using the appliance. Disconnect only without risk and seek professional or emergency help. Gas odor takes priority even with other signs. Leave immediately without operating switches or unplugging anything, then call the provider or emergency services from a safe location. |
| S8 | Clean status communicates only absence of detected unusual sound. Fixed limitations disclaim mechanical and safety assessment. |
| S9, S10 | Only elevated, acceptable-quality, unrestricted events may receive reviewed associations. Other nonemergency guidance requests a repeat and ends in manufacturer or technician referral. |
| S11 | Before returning any reviewed suggestions, append a JSON line per triggering event containing ID, measured evidence, percentile and every entry ID and version. Audit write failure blocks that output. Store the local audit outside Git. |

Escalation references include [PHMSA gas leak instructions](https://www.phmsa.dot.gov/safety-awareness/pipeline/pipeline-leak-recognition-and-what-do)
and [ESFI electrical shock guidance](https://www.esfi.org/kitchen-safety-tips/).
Emergency handling takes precedence over benign explanations and recording
requests. The application should collect danger signs before recording.

## Validation

The focused suite passed 38 tests including the legacy output check.
It covers real localization output on a synthetic heatmap, exact rank
boundaries, quality, all seven danger signs, all hazard categories, draft
suppression, catalog rejection, review metadata, skipped audio names,
prohibited language, unknown signs, schema parity, audit contents and
logging failure. A reviewed fixture exists only in test memory. No real
catalog status changed. Ruff and strict mypy passed. The first pytest run
encountered Windows permission errors creating temporary directories.
Use a fresh workspace temporary location in PowerShell.

~~~powershell
.venv/Scripts/ruff.exe check ml/src/pulsecheck_ml/evaluation/guidance.py ml/tests/test_guidance.py
.venv/Scripts/mypy.exe ml/src/pulsecheck_ml/evaluation/guidance.py
.venv/Scripts/python.exe -m pytest -q -o cache_dir=.pytest_cache --basetemp=".pytest_cache/guidance-$([guid]::NewGuid())" ml/tests/test_guidance.py ml/tests/test_output.py
~~~
