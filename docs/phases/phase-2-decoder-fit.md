# F6 healthy-only final decoder adaptation

## Results

Each cell gives mean ROC-AUC / standardized pAUC through 10% FPR. The
source row uses zero healthy recordings. Other rows average five draws.

| Healthy clips | Fan V2 | Fan V3.1 | Pump V2 | Pump V3.1 |
| --- | --- | --- | --- | --- |
| 0 | .9020 / .6976 | .8659 / .7166 | .2589 / .4779 | .2134 / .4754 |
| 1 | .9088 / .7096 | .8766 / .7199 | .2585 / .4779 | .2191 / .4744 |
| 3 | .9095 / .7122 | .8771 / .7194 | .2622 / .4781 | .2232 / .4746 |
| 5 | .9097 / .7131 | .8774 / .7199 | .2663 / .4782 | .2242 / .4745 |
| 10 | .9097 / .7129 | .8773 / .7198 | .2660 / .4783 | .2246 / .4746 |
| 20 | .9097 / .7133 | .8773 / .7199 | .2681 / .4784 | .2248 / .4746 |

At ten clips the [bias-only control](../../experiments/phase-2/enrollment.csv)
gave .9049, .8670, .2524 and .2195 AUC in the same column order. Updating
the whole output kernel improved each of these means, but pump rankings
remained severely inverted at every size. The highest individual pump AUC
was only .2788. Pump V3.1 partial AUC even fell slightly. Adding more than
five recordings changed fan mean AUC by less than .001.

This small adaptation is insufficient for pump 04. The matched
[personal spectral bank](phase-2-personal-folds.md) is a more promising
candidate on this particular unit. Results cover only one inspected unit
of each type and one source seed. They cannot establish a general enrollment
size or satisfy a zero-shot requirement.

## Fixed protocol

On the inspected fan and pump id_04 folds, start from the seed 42 V2
and V3.1 screen checkpoints. Freeze the encoder, source standardization,
all BatchNorm statistics and all decoder layers except the final 4 by 4
transposed convolution. Cache activations entering that layer for the
healthy bank only. Update its 512 kernel weights and one bias using
five full-batch Adam steps at learning rate 0.001 on standardized patch
MSE. This schedule was fixed before scoring. There is no early stopping,
threshold calibration or hyperparameter search.

Each draw starts with a fresh copy of the source head and a new optimizer.
Use the first 1, 3, 5, 10 or 20 ranked healthy recordings from each of
five frozen draws. Draws can overlap, and sizes are nested. The implementation
checks fold digest, source training and validation lists, disjoint paths,
normal labels, ranks, target ID and original state including running
statistics. It verifies that the adapted kernel actually changed.

For each checkpoint finish all 25 fits before evaluating any test recording.
The 26 heads including the original share a single evaluation pass through
the frozen trunk. Check parallel head outputs against each independent layer
on the first test clip and all original mean MSE scores against saved scores.
The 108 normal and 100 abnormal tests stay fixed. Predictions retain the
original score direction. Adapted weights are transient.

[Per-draw results](../../experiments/phase-2/decoder-fit.csv) contain the
source run fingerprint and 95% percentile intervals for AUC differences
from the unadapted model. Each interval uses 2,000 paired resamples of
recordings within class, conditional on the fitted head and machine.
No adjustments were made for multiple comparisons. The intervals exclude
model seed and enrollment selection uncertainty.

## Reproduce

After the screen checkpoints and enrollment.csv exist, run in PowerShell
from the repository root.

~~~powershell
$env:OPENBLAS_NUM_THREADS=1
$env:OMP_NUM_THREADS=1
.venv/Scripts/python.exe tools/research/decoder_fit.py
~~~

