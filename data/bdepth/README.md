The bifurcation points of the chain as curves in the depth (nsw/verify_bdepth.py): for each of the stages P3, P3,6
and P6b, the zero of the desingularized system at s = 0 for all mu = exp(-2h) in [0, e^-2] (h >= 1, h the depth
of the conformal strip), in three segments in mu,

- <stage>_d0: mu in [0, e^-4] (h >= 2),
- <stage>_d1: mu in [e^-4, e^-3] (1.5 <= h <= 2),
- <stage>_d2: mu in [e^-3, e^-2] (1 <= h <= 1.5),

with the ends in mu the double-precision numbers nearest to e^-4, e^-3 and e^-2. The junctions with the
desingularized segment of the stage on deep water (data/seg/<stage>_00, at mu = 0), between the segments, and with
that at the depth 2 (data/hseg/<stage>_00, at mu = e^-4) are checked, together with the minimal periods and the
enclosures of the speed and the mean depth at h = 1, by

```
python -m nsw.verify_bchain <stage> data/bdepth/<stage>_chain.json
```

Each segment has its data (.npz), the command and output of the preparation (_prepare.log), the result of the
proof (.json), its log (.log) and the time and memory of the run (.time). All segments use N = 2400 modes and
Mg = 1200. The checks of tests/test_bdepth.py are in tests.json.
