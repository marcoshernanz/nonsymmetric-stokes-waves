# A second proof of Theorem 1 for the first wave

A proof of Theorem 1 of the paper for the first wave `w_1` (existence within the stated distance of the
approximate solution, the conditions of regularity, no center of symmetry, minimal period 2 pi, and uniqueness
among the solutions with `b_6 = 0`) that is separate from the one in `nsw/`. It was written from the paper (the
statement and the description of the method) and from the coefficients of the approximate solution alone, without
access to the programs in `nsw/`, and it shares no code with them: nothing here imports `nsw`, and `nsw` imports
nothing from here. Every quantity that enters an inequality is computed with the ball arithmetic of Arb
(python-flint), the products of matrices included.

It covers Theorem 1 for `w_1` only: not the second wave, the chain of bifurcations or finite depth. It does not
prove Lemma 1 of the paper again (that a solution with these properties is a traveling wave whose surface has no
vertical axis of symmetry).

- `PROOF.md`: the statement proved, the argument, how each computed quantity is enclosed, the checks of the
  programs, and the comparison with the paper. The programs call it "the report".
- `input/w1.txt`: the speed parameter and the coefficients of the approximate solution as hexadecimal doubles;
  `input/w1.npz` holds the same numbers, and the programs compare the two. They are the numbers of
  `data/proof/p6a_i6.npz` (`paper/make_tables.py` compares them).
- `work/`: the programs, their logs and results.

## Running it

From `second_proof/work`, with the Python environment of the repository (`PY=../../.venv/bin/python`):

    $PY prove_linear.py 1500 2000 100 > linear_N1500_Mg2000.log
    $PY prove_point.py 1500 2000 > point_N1500_Mg2000_direct.log
    $PY refine.py 1500 2000 4500 > refine_Ms4500.log
    $PY prove_point.py 1500 2000 d_refined_Ms4500.txt > point_N1500_Mg2000_refined.log

- `prove_linear.py N Mg [chunk]`: the constants of the bound for the inverse, for the finite block of the modes
  up to `N` and a preconditioner `g` of degree `Mg`. It builds the approximate inverse `B` in floating point,
  stores it as `B_N*_Mg*.npy` (69 MB for `N = 1500`; not kept in the repository), and proves the bounds for the
  stored matrix, about which nothing is assumed. It takes about 10 minutes with 2 threads and 1.6 GB of memory,
  and can be interrupted and restarted. Another machine may produce another `B` in the last digits, and then
  slightly different bounds.
- `prove_point.py N Mg [dfile]`: the residual, the inequalities of the Newton-Kantorovich argument, the conditions
  of regularity, `a_6 != 0`, `a_1 != 0` and the twelve candidates for a center of symmetry (a few seconds). Without
  `dfile` the center is the approximate solution; with it the center is the approximate solution plus the
  correction in the file, and the derivative stays at the approximate solution.
- `refine.py N Mg Ms`: the correction with `Ms` modes, by a simplified Newton iteration in multiple precision
  (not rigorous, and it need not be).
- `common.py`: the exact loading of the data, the ball arithmetic of trigonometric polynomials, the equation,
  its linearization and the closed formula for the columns of the operator.

The stored results are for `N = 1500, Mg = 2000` (the configuration that the paper quotes) and for two
repetitions with other parameters, `N = 1000, Mg = 1500` and `N = 2000, Mg = 2000`. All three were run again on
2026-12-12 with the programs as they are now, from the stored `B` and without checkpoints, so that every column was
computed again.

## What a result file records

Every inequality of the argument is tested by `check` (in `common.py`), which raises an error when it fails, in
every mode of Python; the programs refuse to run with `python -O`. `prove_linear.py` writes
`linear_N*_Mg*.json`, and `prove_point.py` writes `result_N*_Mg*_{direct,refined}.json`, only after every check
has passed, with `"proved": true` and the SHA-256 checksums of `common.py`, `prove_linear.py`, `prove_point.py`
and `refine.py`, of `input/w1.txt` and `input/w1.npz`, of the preconditioner `g_Mg*.npz` and of the matrix `B`;
`prove_point.py` also records the checksums of the file of bounds it reads and of the refined approximation. It
requires that the file of bounds records `"proved": true`, the same programs and input, and the checksums of the
`B` and the preconditioner that it loads. The checksums of the programs and of the input are taken when a run
starts and again before it writes its result, and the run fails if they differ. The checkpoints of
`prove_linear.py` are used only by a run with the same `B`, preconditioner and programs. `paper/make_tables.py`
requires `"proved": true` in the three files of the configuration `N = 1500, Mg = 2000` and compares their
checksums with the present files.

## Checks (not part of the proof)

    $PY checks.py 2000 1500 > checks.log
    $PY checks2.py 1500 2000 > checks2.log
    $PY explore.py 1000 2000 400

`checks.py` compares the equation and its linearization as programmed with two other evaluations, the closed
formula for the columns with the direct one, and the bound for the tail with actual columns. `checks2.py` tests
the condition of Bernoulli on a grid, the identity that removes the unfolding parameter, the constant 3 of the
second derivative, and the stored `B` against the operator. `explore.py` is the first exploration in floating
point, a third implementation whose constants agree with the proved ones.
