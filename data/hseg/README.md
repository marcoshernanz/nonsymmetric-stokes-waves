The chain of bifurcations on water of finite depth h = 2 (the depth of the conformal strip; nsw/verify_hseg.py),
from the flat surface to the wave of the curve in the depth (data/dseg/d1) at mu = exp(-4), with the junctions
checked by `python -m nsw.verify_hchain data/hseg data/dseg/d1 data/hseg/chain.json`.

The segments are those of the chain on deep water (data/seg), with a fifth segment in the last stage that
reaches lam = lam_1 (the list CHAIN_H in nsw/verify_hchain.py). Each segment has its data (.npz), the result of
the proof (.json), its log (.log) and the time and memory of the run (.time); the output of the preparation of
each stage is in <stage>_prepare.log. In a result, "proved" refers to the Newton-Kantorovich argument; the
properties of the solutions are the other fields (regular, graph, bottom, the modes, beta_zero, nonsymmetric),
which nsw/verify_hchain.py checks for every segment. The checks of tests/test_hseg.py are in tests.json.

The data were prepared by the following commands. The Stokes stage starts at the flat surface at the depth 2;
the start point of each bifurcation stage, data/proof/<stage>.npz, is continued in floating point through the
depths 8, 6, 4, 3 to 2:

```
python -m nsw.verify_hseg prepare stokes 2 2400 1200 data/hseg '[{"form":"desing","a0":0,"a1":-0.01,"dx":10,"dg":4,"dB":8},{"form":"orig","ell":"height","a0":"auto","a1":0.05,"dx":10,"dg":4,"dB":10},{"form":"orig","a0":0.05,"a1":0.08,"dx":10,"dg":4,"dB":10},{"form":"orig","a0":0.08,"a1":0.105,"dx":10,"dg":4,"dB":10},{"form":"orig","a0":0.105,"a1":0.122,"dx":10,"dg":4,"dB":10},{"form":"orig","a0":0.122,"a1":0.13,"dx":10,"dg":4,"dB":10},{"form":"orig","a0":0.13,"a1":0.1355,"dx":10,"dg":4,"dB":10}]'
python -m nsw.verify_hseg prepare p3 2 2400 1200 data/hseg '[{"form":"desing","a0":0,"a1":1,"dx":6,"dg":3,"dB":6},{"form":"orig","a0":1e-5,"a1":3.5e-5,"dx":8,"dg":3,"dB":8},{"form":"orig","a0":3.5e-5,"a1":6.5e-5,"dx":8,"dg":3,"dB":8}]' 8 6 4 3
python -m nsw.verify_hseg prepare p36 2 2400 1200 data/hseg '[{"form":"desing","a0":0,"a1":1,"dx":6,"dg":3,"dB":6},{"form":"orig","a0":1e-5,"a1":2e-5,"dx":8,"dg":3,"dB":10},{"form":"orig","a0":2e-5,"a1":4e-5,"dx":8,"dg":3,"dB":10},{"form":"orig","a0":4e-5,"a1":8e-5,"dx":8,"dg":3,"dB":10},{"form":"orig","a0":8e-5,"a1":1.15e-4,"dx":8,"dg":3,"dB":10}]' 8 6 4 3
python -m nsw.verify_hseg prepare p6b 2 2400 1200 data/hseg '[{"form":"desing","a0":0,"a1":1,"dx":8,"dg":3,"dB":8},{"form":"orig","a0":1e-5,"a1":2e-5,"dx":8,"dg":3,"dB":10},{"form":"orig","a0":2e-5,"a1":4e-5,"dx":8,"dg":3,"dB":10},{"form":"orig","a0":4e-5,"a1":8e-5,"dx":10,"dg":4,"dB":10},{"form":"orig","a0":8e-5,"a1":1.2e-4,"dx":10,"dg":4,"dB":10}]' 8 6 4 3
```

and each segment was proved by `python -m nsw.verify_hseg prove data/hseg/<name>.npz 2400 data/hseg/<name>.json`.
