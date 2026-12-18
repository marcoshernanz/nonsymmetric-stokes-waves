# Periodic gravity waves without a vertical axis of symmetry

Programs, data, results and LaTeX source for the paper *Periodic Gravity Waves Without a Vertical Axis of
Symmetry* (Marcos Hernanz, 2026). The PDF is [paper.pdf](paper.pdf); it and the LaTeX source were added in the
commit after the one that the paper cites, which holds everything else.

Two-dimensional periodic traveling gravity waves on water of infinite depth, in irrotational flow and without
surface tension, need not be symmetric. Zufiria computed such waves in 1987 (J. Fluid Mech. 181) at the end of a
chain of bifurcations that starts at the Stokes waves with six crests per period. The paper proves with computer
assistance, from the equation of Babenko:

- **Theorem 1.** Two nonsymmetric waves exist, at the speeds 0.442522... and 0.442279... (period 2π, unit
  gravity). Neither is even about any point; both are free of stagnation points and their surfaces are graphs.
- **Theorems 2 and 3.** A continuous curve of solutions leads from the flat surface through Stokes waves with six
  crests, a tripling of the period (P3), a doubling of the period (P3,6) and a symmetry-breaking bifurcation (P6b)
  to the first of these waves. The three bifurcations are nondegenerate.
- **Proposition 1.** The Stokes waves with six crests bifurcate into waves of six times their period (S6), and the
  period doubling of Chen and Saffman (S2) is proved a second time.
- **Proposition 2.** The waves of the first part of the curve lie on the primary branch of Stokes waves of Buffoni,
  Dancer and Toland.
- **Theorem 4.** On water of finite depth a continuous curve of nonsymmetric waves starts at the first wave and
  reaches every mean depth above 0.1609 times the wavelength.
- **Theorem 5.** A chain of the same structure, with its three nondegenerate bifurcations, exists at the depth 2 of
  the conformal strip and ends at the wave of Theorem 4 at that depth.
- **Theorem 6.** Each of the three bifurcation points continues along a curve of nondegenerate bifurcation points
  in the depth, down to the depth 1 of the conformal strip.

The proofs are Newton-Kantorovich arguments for all parameters in an interval at once, with approximate solutions
and preconditioners that are polynomials in the parameter, and a desingularization of each bifurcation that turns
it into a regular zero of an enlarged system. They are carried out in midpoint-radius and ball arithmetic.

## Layout

| Path            | Contents |
| --------------- | -------- |
| `paper.pdf`     | the paper |
| `paper/`        | LaTeX source of the paper (build with `latexmk` in `paper/`); `make_tables.py` writes its numbers and tables to `paper/generated` from `data/` and checks every result it reads; `figures/make_figures.py` draws its figures |
| `nsw/`          | the programs of the proofs and of the junctions |
| `data/`         | the data, results, logs and times of all 58 proofs and of the junctions (details in the `README.md` of `data/seg`, `data/dseg`, `data/hseg` and `data/bdepth`) |
| `second_proof/` | a second proof of Theorem 1 for the first wave, by separate programs in ball arithmetic that share no code with `nsw/` (see `second_proof/README.md`) |
| `tests/`        | independent floating-point checks of the proofs; their results are in the `tests.json` file of each data directory |
| `experiments/`  | the floating-point computations that located the chain and followed the branches from S2 and S6 |

## Setup

Python 3.12 and a C compiler:

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Run every command below from the root of the repository with `.venv/bin/python` as `python`. The rigorous matrix
product `nsw/kernel.c` is compiled on first use with the options `-O3 -std=c99 -fno-fast-math -ffp-contract=on`.
The runs of the paper used Apple clang 21 on macOS (arm64), Python 3.12.16, NumPy 2.5.4 and python-flint 0.9.0
(FLINT 3.6.0); no other compiler or system was tried. The programs refuse to run with `python -O`.

## What each claim is checked by

Every result file of a proof records the SHA-256 checksum of its input data, the SHA-256 checksums of the program files that the proving
process loaded (taken at the start and again at the end), the compiler with its options, and the versions of
Python, NumPy and FLINT. The junction programs read the result files of the proofs, require the properties that
the paper uses and compare the recorded checksums with the present programs.

| Claim | Proofs (program, results) | Junctions |
| ----- | ------------------------- | --------- |
| Theorem 1 | `nsw/prove_point.py` (runs `nsw/verify_point.py`): `data/proof/p6a_i6.json` (w1), `data/proof/p6a_i20.json` (w2); for w1 also `second_proof/` | |
| Theorems 2 and 3 | `nsw/verify_seg.py`: the 19 segments `data/seg/{stokes,p3,p36,p6b}_*.json`; the desingularized segments `p3_00`, `p36_00`, `p6b_00` start at the bifurcation points | `nsw/verify_chain.py`: `data/seg/chain.json` (19 junctions, the last one into w1) |
| Proposition 1 | `nsw/verify_seg.py`: `data/sub/s6_00.json`, `data/sub/s2_00.json` | `nsw/verify_sub.py join`: `data/sub/chain.json` |
| Proposition 2 | a proof by hand from the segments of the Stokes stage; `paper/make_tables.py` checks the facts about their ends that it uses | |
| Theorem 4 | `nsw/verify_dseg.py`: `data/dseg/d0.json`, `d1.json`, `d2.json`; the proofs at single depths `nsw/verify_depth.py`: `data/depth/h1.json`, `h2.json`, `h4.json` | `nsw/verify_dseg.py join`: `data/dseg/chain.json`; `paper/make_tables.py` encloses the mean depth at the last depth and joins the single depths to the curve |
| Theorem 5 | `nsw/verify_hseg.py`: the 20 segments `data/hseg/{stokes,p3,p36,p6b}_*.json` | `nsw/verify_hchain.py`: `data/hseg/chain.json` |
| Theorem 6 | `nsw/verify_bdepth.py`: the nine segments `data/bdepth/{p3,p36,p6b}_d{0,1,2}.json` | `nsw/verify_bchain.py`: `data/bdepth/{p3,p36,p6b}_chain.json` |

`paper/make_tables.py` is the last step: it checks that every result file it reads records a successful proof
with the properties that the paper uses, that the recorded checksums match the data, the result files and the
present programs, and the facts that the text states about the data, and it writes every number and table of the
paper. The section "Reproduction" of the paper gives the commands of each proof.

## Checks without rerunning the long proofs

Times are for a laptop with an Apple M4 processor.

| Command | Checks | Time |
| ------- | ------ | ---- |
| `python paper/make_tables.py` | all of the above for the stored results; it writes `paper/generated`, and `git status` then shows no change | a few seconds |
| `python -m nsw.verify_chain data/seg/chain.json` | the junctions of Theorem 2 again from the stored results; it writes `data/seg/chain.json`, and `git status` shows no change. The same holds for the junction commands of the next rows | 1 s |
| `python -m nsw.verify_dseg join data/dseg/chain.json data/proof/p6a_i6.npz data/proof/p6a_i6.json data/dseg/d0.npz data/dseg/d0.json data/dseg/d1.npz data/dseg/d1.json data/dseg/d2.npz data/dseg/d2.json` | the junctions of Theorem 4 (the exit status is 0 also when a junction fails; the file records `"ok": true` when all hold) | 1 s |
| `python -m nsw.verify_hchain data/hseg data/dseg/d1 data/hseg/chain.json` | the junctions of Theorem 5 | 1 s |
| `python -m nsw.verify_bchain p6b data/bdepth/p6b_chain.json` (and `p3`, `p36`) | the junctions of Theorem 6, for each stage | about 1 minute per stage |
| `python -m nsw.verify_sub join data/sub data/sub/chain.json` | the junctions of Proposition 1 | 1 s |
| `python -m nsw.verify_seg prove data/seg/stokes_01.npz 2400 /tmp/stokes_01.json` | one segment proof of Theorem 2 again; the result agrees with `data/seg/stokes_01.json` apart from the times and the recorded number of threads (4 in the stored runs, set by the environment variable `NSW_THREADS`, 6 by default) | 1 to 2 minutes |
| `second_proof/`, see its `README.md` | the second proof of Theorem 1 for w1 | about 10 minutes, less than 2 GB |

The junction programs are run in this order, each after the proofs whose results it reads, and
`paper/make_tables.py` last.

## Rerunning the proofs

```bash
python -m nsw.prove_point data/proof/p6a_i6.npz 3000 data/proof/p6a_i6.json
python -m nsw.verify_seg prove data/seg/p6b_03.npz 2400 data/seg/p6b_03.json
python -m nsw.verify_depth prove data/depth/h1.npz 3000 data/depth/h1.json
python -m nsw.verify_dseg prove data/dseg/d2.npz 3000 data/dseg/d2.json
python -m nsw.verify_hseg prove data/hseg/p6b_04.npz 2400 data/hseg/p6b_04.json
python -m nsw.verify_bdepth prove data/bdepth/p6b_d2.npz 2400 data/bdepth/p6b_d2.json
python -m nsw.verify_seg prove data/sub/s2_00.npz 2400 data/sub/s2_00.json
```

and the same for the other files of each directory: w2 with 3600 modes, the depth segment `d0` and the single
depths `h2` and `h4` with 2400. The floating-point checks are run by, for example,

```bash
python tests/test_seg.py data/seg/p6b_03.npz data/seg/p6b_03.json data/seg/tests.json
python tests/test_tail.py data/proof/p6a_i20.npz data/proof/p6a_i20.json data/proof/tests.json 4800
python tests/test_depth.py data/depth/h1.npz data/depth/h1.json data/depth/tests.json
python tests/test_dseg.py data/dseg/d2.npz data/dseg/d2.json data/dseg/tests.json
python tests/test_hseg.py data/hseg/p6b_04.npz data/hseg/p6b_04.json data/hseg/tests.json
python tests/test_bdepth.py data/bdepth/p6b_d2.npz data/bdepth/p6b_d2.json data/bdepth/tests.json
```

All 58 proofs were run one after the other on a laptop with an Apple M4 processor and 16 GB of memory, at the
lowest priority on a machine that ran other computations, in about 22 hours in all; the times and memory below are
those of that run, from the `.time` file beside each result (memory is the peak memory footprint reported by the
system). The segment proofs of the chain on deep water take from 2 minutes (Stokes waves) to 76 minutes
(nonsymmetric waves) each, with up to 9.3 GB. The proofs at single finite depths take 3 to 4 minutes each, with up
to 5.4 GB; their data are recomputed by the commands in `data/depth/*_prepare.log`. The three segments of the curve
in the depth take 49, 95 and 165 minutes, with up to 9.5 GB; their data are recomputed by the commands in
`data/dseg/*_prepare.log`. The 20 segments of the chain at the depth 2 take about 6.4 hours in all, the five
nonsymmetric ones 51 to 70 minutes each with up to 11.1 GB; the commands that recompute their data are in
`data/hseg/README.md`. The nine segments of the bifurcation points in the depth take about 4.6 hours in all, from 5
minutes (P3) to 83 minutes (P6b), with up to 6.6 GB; their data are recomputed by the commands in
`data/bdepth/*_prepare.log`. The segments of the period doubling and sextupling of the Stokes waves take 4 and 14
minutes, with up to 2.3 GB; their data are recomputed by the commands in `data/sub/*_prepare.log`. The proofs at the
two points of Theorem 1 take 3 and 6 minutes, with up to 6.3 GB. The data of the segments on deep water are
recomputed by the commands in `data/seg/README.md`.

The records of the floating-point checks in the `tests.json` files keep the radius `r` of the proof when the check
was run. The proofs were run again later from the same data, and their radii differ from the recorded ones by at
most 5e-8 relative (the tail bounds `eps` are the same); `paper/make_tables.py` compares the checks with the results
as they are now. The checks at the two points of Theorem 1 were run again, and those at the three single depths,
whose radii did not change, also record the present radii.

## Notes on the programs

- Where the rows of a product are divided by a weight (`nsw/opblocks.py`, `W_block`, and the same line in
  `nsw/depth.py` and the provers), the radius is computed as `(Cr / kw) * (1 + 2 * U) + ...`. The factor covers two of
  the at most four roundings of this expression. The others are covered by the radius `Cr` itself, which `mr.matmul`,
  the conversion from balls and the Chebyshev evaluation enlarge by more than their own error bounds need.
- `nsw/kernel.py` uses a compiled kernel that is already in `nsw/` (`_kernel_*.so`) if its name carries the checksum of
  the source, the compiler and the options; it does not check the content of that file. Delete it before a rerun.
- `data/proof/p3.json`, `p36.json` and `p6b.json` are records of earlier proofs at the bifurcation points
  (`nsw/verify_bif.py`). Nothing in the paper uses them as proofs; the `.npz` files of the same name are
  floating-point start data.
- `data/num/` holds floating-point continuations and their logs, among them those from which the data of the two
  points are prepared.

## Citation and licence

Cite the paper (see `CITATION.cff`). The programs and data are under the MIT licence (`LICENSE`).
