# How a sound becomes evidence

Imagine a ten-second recording with a click at 3.2 seconds. A single recording label tells us nothing about which of its samples contains the change.

    160000 samples -> 400 short spectra -> 39 overlapping half-second windows
              |                                   |
       signed dB map                       window embeddings
              |                                   |
       connected regions                  pooled recording logit
              |                                   |
       playback and review                 offline evaluation

A Fourier transform asks how much of each frequency is present. A Hann taper softens boundaries. Short observations can localize a click in time but have limited frequency resolution. A 25 ms observation has a nominal spacing of 1/.025 = 40 Hz before padding. Mel filters combine nearby bins. When band power doubles, 10 log10(2) is about +3 dB. Half the power gives about -3 dB. A blue region can indicate a quieter sound. Play the reference to hear what used to be there.

A connected component is a set of adjacent highlighted cells. If signs mix, a quiet band beside a loud one can become a misleading single event. Splitting by sign helps. Crossing tones are harder because two sources may share a cell. A box does not prove source identity.

In multiple instance learning the recording is a bag. Mean pooling dilutes a single large logit. Max pooling can select an unrelated door slam. Attention learns weights that sum to one. If every window looks ordinary they still sum to one. Remove a highly weighted window and check what changes.

AUC measures ordering. Add 10 to every score on one machine and its within-machine AUC stays the same, while a threshold of 5 may now flag everything. Probability calibration asks another question. Among comparable examples assigned 0.7, how many actually have the label? A reliability plot compares these rates.

Study aliasing, spectral leakage, robust statistics, grouped validation, precision-recall curves and distribution shift. Inspect [the plots](diagnostics.png) and try explaining why the higher-recall method can be a worse listening aid.
