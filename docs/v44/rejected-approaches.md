# Decisions against promotion

- CC2 improved aggregate precision but missed seven of eight sustained reductions. CC4 and CC5 fragmented noise. CC6 alerted on nuisance transients.
- The reference medoids improved mean recall over the new matched control while missing the absolute false alarm budget.
- Platt scaling helped top-k and harmed both 64-bin CNNs. A single calibration machine is fragile.
- MIL training used too few distinct machines to support generalization. Do not fuse scores based on the target queries. No independent complementarity experiment has established a benefit.
- Do not optimize a new threshold on fan 00 or silently drop weak recordings.
