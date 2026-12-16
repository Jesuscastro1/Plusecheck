# Limitations and safety

The current repository is a scaffold, not a working diagnostic tool.
No model has been trained and no device, browser microphone, VM deployment,
PostgreSQL integration, latency or Docker startup has been validated.

The planned tool flags deviation from a machine's normal sound. A deviation is
not a confirmed fault. Background noise, microphone position, operating mode,
recording gain and changes in machine speed can all affect results.

The user's target host is a **loud VM**. Remind the user before launch. Capture
audio at the client near the asset and verify the intended environment; no
assumption has been made that the host itself supplies usable recordings.

The reference brief's initial quality thresholds (5 s minimum, clipping ratio
0.001, RMS -55 dBFS, silence ratio 0.5) are proposals, not tuned or validated
values. They are copied to `.env.example` for future implementation only.

Microphone access on phones will require HTTPS or a browser-recognized secure
context. HTTPS-on-LAN setup and iOS/Android manual checks are still future work.
Browser motion data is intended only for coarse vibration context, never the
v1 anomaly score.

PulseCheck is not a safety device and does not replace professional inspection.
Gas, high voltage and pressurized systems should be checked by a qualified person.
