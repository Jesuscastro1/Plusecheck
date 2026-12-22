# Evidence for the PulseCheck research comparisons

The closest published comparison is DCASE 2020 development performance on
fan and pump units with healthy training examples from the tested IDs.
It cannot resolve the product question about a new appliance with no
reference recordings. All numbers below are reported results, separate
from PulseCheck measurements. Where a study gives no comparable cost in
the cited results, complexity is described by topology or feature size.

## Reconstruction and the choice of a bottleneck

[Ribeiro et al., 2020, sections 2-3 and Table 2](https://arxiv.org/pdf/2006.10417)
compare two normal-only reconstruction models on DCASE 2020 Task 2
(MIMII and ToyADMOS). Both optimize MSE with Adam and score reconstruction
error. The dense model takes five 128-band frames, uses four 512-unit layers
on either side and compresses to eight values. The CNN takes 32 frames
of 128 training-standardized log Mel energies, uses five convolutional
stages from 32 to 512 channels with BatchNorm and ReLU, compresses to
40 values, then expands with a dense layer before transposed convolutions.
The CNN uses 64 ms frames, 32 ms frame spacing and roughly 100 ms patch spacing.

| DCASE development mean over IDs | Baseline AUC / pAUC (%) | Dense (%) | CNN (%) |
| --- | --- | --- | --- |
| Fan | 65.83 / 52.45 | 72.03 / 53.25 | 66.78 / 52.63 |
| Pump | 72.89 / 59.99 | 73.06 / 60.94 | 72.07 / 60.96 |

The [authors' repository](https://github.com/APILASTRI/DCASE_Task2_UMINHO)
documents separate dense and convolutional workflows. In the latter,
`features.py`, `00_train.py` and `01_test.py` separate extraction, fitting and
per-WAV scoring. Development mode exports metrics per ID. Evaluation mode
has separate additional normal training data. This is a documentation
review. No external code was executed. The [challenge protocol](https://dcase.community/challenge2020/task-unsupervised-detection-of-anomalous-sounds)
explains why those averages cannot serve as untouched-unit evidence.

The paper's dense expansion breaks spatial continuity. PulseCheck's
1 x 1 compression keeps a two-dimensional latent grid and uses a larger
patch hop. Both changes require independent validation. Dense led on AUC
for these two types and the pump CNN even trailed the challenge baseline.
The table cannot isolate the effect of BatchNorm, resolution or compression.

## Operating conditions and healthy references

[MIMII DUE, Tables 1 and 4](https://arxiv.org/pdf/2105.02702) explicitly
changes operation and environment across domains. Sections 00-02 have
1,000 source and three target training normals per section. The dense AE
reconstructs five 128-bin log Mel frames through an eight-value bottleneck,
scoring mean reconstruction error. MobileNetV2 learns section identity from
64 frames and scores the mean negative logit of the correct section.
For fan section 01, source and target AUC were 0.674 and 0.500 for the
AE and 0.783 and 0.781 for MobileNetV2. Section 00 instead favored the AE
in both domains. A known section label and target examples change the task.
Report operating mode and unit separately, and test enrollment against
zero-shot on identical held-back clips.

[Liu et al., DCASE 2024, section 3 and Table 1](https://dcase.community/documents/challenge2024/technical_reports/DCASE2024_Liu_96_t2.pdf)
used spectral patch encoders including AST, SSAST and BEATs trained for
event classification and adapted to machine attributes. The ensemble
combines standardized nearest-neighbor scores from multiple encoders.
Development harmonic means were 72.85% source AUC, 59.09% target AUC and
55.39% pAUC. Fan target AUC was 41.38% against 55.24% for the MSE AE.
Development results informed detector choice. Multiple feature passes
and reference storage add costs. This supports checking every unit and
measuring reference memory, with no guarantee for a small personal bank.

For direct local evidence consult [the Attempt 4 review](attempt4/results.md).
Keep each user's healthy clips out of scoring and threshold evaluation.
Test a reference bank against a scalar calibration control. A positive
affine transformation preserves within-unit ranks, so calibration alone
can change alarm rates without changing AUC.

## Explanations, masks and localization

[Mai et al., DCASE 2022, Table 1 and Figure 3](https://dcase.community/documents/workshop2022/proceedings/DCASE2022Workshop_Mai_2.pdf)
fine-tuned an 87-million-parameter AudioSet transformer on DCASE 2021
machine and section labels using cross-entropy. One-neighbor distance
on 768-dimensional embeddings scored deviations. Across six source/target
subsections, mean AUC for 128-band Mel versus STFT was 74.5% versus
71.6% on fans and 69.3% versus 73.2% on pumps. Frequency filtering and
SLIME perturbations expose which regions influence the detector. The
opposite ranking by machine argues for reporting per-band sensitivity.
A model explanation does not identify an event boundary. Test residual
maps with known time and band masks, quiet controls and edge injections.

[Jansson et al., ISMIR 2017, equation 1 and Tables 4-5](https://archives.ismir.net/ismir2017/paper/000171.pdf)
use a fully convolutional U-Net with skip connections to map magnitude
spectrograms to masks. Paired commercial music versions supply supervision.
Training minimizes absolute deviation between masked input and target
magnitudes. Reconstruction uses mixture phase. On iKala, mean normalized
signal-to-distortion ratios were 14.435 dB for accompaniment and 11.094 dB
for voice. This is supervised source separation without an anomaly score.
A learned encoder-decoder adds inference work. PulseCheck can test the
masking operation alone on the original complex spectrum. A reconstruction
residual lacks a clean source target and may highlight recording artifacts.
Require matched-level listening and distortion checks before recommending it.

## Edge cost

[Zhang et al., Hello Edge, sections 4-5](https://arxiv.org/pdf/1711.07128)
tested depthwise separable CNNs on Google Speech Commands. They used MFCCs,
cross-entropy classification and speaker-disjoint 80/10/10 splits. Their
small DS-CNN achieved 94.4% keyword accuracy at 38.6 KB and 5.4 million
operations. This classifier has no anomaly score or synthesis stage.
These operations cannot be equated to convolution MACs per patch. Benchmark
DSP, model, overlap aggregation, references and synthesis separately on the
target device. Verify quantized score ordering and event agreement before
drawing deployment conclusions.

## Decision

Retain a matched V2 control. Separate detection quality, event accuracy and
listening benefit in model selection. None of these papers tests all three
on previously unheard household appliances. A clean unit split, a disjoint
personal enrollment condition and annotated events remain necessary.

## Phase 2.1 dense references before implementation

The DCASE 2020 [baseline settings](https://github.com/y-kawagu/dcase2020_task2_baseline/blob/master/baseline.yaml) and [network](https://github.com/y-kawagu/dcase2020_task2_baseline/blob/master/keras_model.py) use five 128-bin log-Mel frames (1024 FFT, 512 hop), four 128-wide layers each side of eight units, BN/ReLU and linear output. Adam MSE, batch 512, 100 epochs and 10% validation, with reconstruction MSE averaged across contexts. Ribeiro et al. sections 3.1-3.2 use overlapping one-second buffers for the dense system, five 64 ms frames at 32 ms spacing, Adam .001, up to 100 epochs, patience 10, batch 512 dense and 64 CNN. See Table 2 values above. These DCASE datasets and same-ID protocols differ from our held-out-unit MIMII subset. PulseCheck DN1 halves the bands, so published parameter estimates need independent verification.
