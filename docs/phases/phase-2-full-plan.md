# Full-source exploratory control protocol

Compare V2 and V3.1 on the difficult development fold id_04 for fan and
pump. Use all 648 reference_train and 216 reference_validation clips per
type, never the target unit for fitting. Same frozen attempt4 fold hash,
legacy patch mean, seed 42, Adam .001, batch 64 and preprocessing as the
screen. Up to 100 epochs, stop after 10 epochs without improvement in
validation MSE. One CUDA worker capped at 20% memory. CPU is the default.
Compare paired AUC differences using 2,000 stratified resamples of the
same 208 test recordings. Secondary pAUC is standardized through FPR .1.
This joint change in training duration and data volume tests whether the
ranking survives the larger budget. It cannot isolate the two factors.
No selection or confirmation. Preserve the small-screen results separately.
