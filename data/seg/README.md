The chain of bifurcations on deep water (nsw/verify_seg.py), from the flat surface to the nonsymmetric wave of
data/proof/p6a_i6, with the junctions checked by `python -m nsw.verify_chain data/seg/chain.json`.

The chain has four stages, stokes, p3, p36 and p6b, of 7, 3, 5 and 4 segments (the list CHAIN in
nsw/verify_chain.py). Each segment has its data (.npz), the result of the proof (.json), its log (.log) and the
time and memory of the run (.time); the output of the preparation of each stage is in <stage>_prepare.log. The
checks of tests/test_seg.py are in tests.json (with 300 modes in the second check on stokes_00, as explained in
tests/test_seg.py).

The data were prepared by the following commands. The Stokes stage starts at the flat surface; the start point of
each bifurcation stage is data/proof/<stage>.npz:

```
python -m nsw.segment stokes 2400 1200 data/seg '[{"form":"desing","a0":0,"a1":-0.01,"dx":10,"dg":4,"dB":8},{"form":"orig","ell":"height","a0":"auto","a1":0.05,"dx":10,"dg":4,"dB":10},{"form":"orig","a0":0.05,"a1":0.08,"dx":10,"dg":4,"dB":10},{"form":"orig","a0":0.08,"a1":0.105,"dx":10,"dg":4,"dB":10},{"form":"orig","a0":0.105,"a1":0.122,"dx":10,"dg":4,"dB":10},{"form":"orig","a0":0.122,"a1":0.13,"dx":10,"dg":4,"dB":10},{"form":"orig","a0":0.13,"a1":0.1355,"dx":10,"dg":4,"dB":10}]'
python -m nsw.segment p3 2400 1200 data/seg '[{"form":"desing","a0":0,"a1":1,"dx":6,"dg":3,"dB":6},{"form":"orig","a0":1e-5,"a1":3.5e-5,"dx":8,"dg":3,"dB":8},{"form":"orig","a0":3.5e-5,"a1":6.5e-5,"dx":8,"dg":3,"dB":8}]'
python -m nsw.segment p36 2400 1200 data/seg '[{"form":"desing","a0":0,"a1":1,"dx":6,"dg":3,"dB":6},{"form":"orig","a0":1e-5,"a1":2e-5,"dx":8,"dg":3,"dB":10},{"form":"orig","a0":2e-5,"a1":4e-5,"dx":8,"dg":3,"dB":10},{"form":"orig","a0":4e-5,"a1":8e-5,"dx":8,"dg":3,"dB":10},{"form":"orig","a0":8e-5,"a1":1.15e-4,"dx":8,"dg":3,"dB":10}]'
python -m nsw.segment p6b 2400 1200 data/seg '[{"form":"desing","a0":0,"a1":1,"dx":8,"dg":3,"dB":8},{"form":"orig","a0":1e-5,"a1":2e-5,"dx":8,"dg":3,"dB":10},{"form":"orig","a0":2e-5,"a1":4e-5,"dx":8,"dg":3,"dB":10},{"form":"orig","a0":4e-5,"a1":8.6e-5,"dx":10,"dg":4,"dB":10}]'
```

and each segment was proved by `python -m nsw.verify_seg prove data/seg/<name>.npz 2400 data/seg/<name>.json`.
