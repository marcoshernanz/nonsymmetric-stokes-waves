Curve of nonsymmetric waves on finite depth at the speed parameter of the wave w_1 of deep water
(nsw/verify_dseg.py): segments in mu = exp(-2h), h the depth of the conformal strip, joined to each other and to
w_1 (data/proof/p6a_i6.*) by `python -m nsw.verify_dseg join`.

- d0: mu in [0, e^-4] (h >= 2), 2400 modes.
- d1: mu in [e^-4, e^-3] (1.5 <= h <= 2), 3000 modes.
- d2: mu in [e^-3, e^-2] (1 <= h <= 1.5), 3000 modes.

Each segment has its data (.npz), the command and output of the preparation (_prepare.log), the result of the
proof (.json), its log (.log) and the time and memory of the run (.time).
