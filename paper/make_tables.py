"""Numbers and tables of the paper, generated from the results of the proofs.

Reads data/seg/<segment>.{npz,json,time} for the segments of the chain (nsw/verify_chain.py, CHAIN),
data/seg/chain.json (the junctions), data/seg/tests.json (tests/test_seg.py), data/proof/p6a_i6.* and
data/proof/p6a_i20.* (the two points of Theorem 1) with data/proof/tests.json (tests/test_tail.py), data/dseg/*
(the segments in the depth of Theorem 4, their junctions and checks: nsw/verify_dseg.py, tests/test_dseg.py),
data/depth/* (the proofs at single depths: nsw/verify_depth.py, tests/test_depth.py), data/hseg/* (the chain at
the depth 2 of Theorem 5: nsw/verify_hseg.py, nsw/verify_hchain.py, tests/test_hseg.py), data/bdepth/* (the
bifurcation points in the depth of Theorem 6: nsw/verify_bdepth.py, nsw/verify_bchain.py, tests/test_bdepth.py),
data/sub/* (the period doubling and sextupling of Proposition 1: nsw/verify_sub.py, tests/test_seg.py), and
writes paper/generated/results.tex and
paper/generated/table_{points,segments,junctions,sub,dseg,depth,hseg,hpoints,bpoints,bdepth}.tex.

    python paper/make_tables.py

Every result file must be the proof of the data file next to it (its checksum), and all segment proofs must have
been run with the same programs (the checksums of the code that the proofs record).
"""
import json
import math
import os
import re
import shutil
import sys
import tempfile
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_EVEN
from fractions import Fraction

import numpy as np
from flint import arb, ctx

if not __debug__:
    raise SystemExit("the checks of this script are assert statements; do not run it with -O")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "generated")
sys.path.insert(0, ROOT)
from nsw import cheb, nk  # noqa: E402
from nsw import numerics as nm  # noqa: E402
from nsw.trig import lower, upper  # noqa: E402
from nsw.verify_chain import CHAIN, END, PERIOD_INDEX, SEGDIR, check_properties  # noqa: E402
from nsw.verify_hchain import CHAIN_H  # noqa: E402

ctx.prec = 128
ZUFIRIA = {"p3": "0.44255", "p36": "0.442510", "p6b": "0.442529"}  # Tables 1, 5, 6, the most modes
POINT = {"p3": "$P_3$", "p36": "$P_{3,6}$", "p6b": "$P_{6b}$"}
CLASSES = {"stokes": (r"$\{0\}$", r"$\E_6$"), "p3": (r"$\E_6$", r"$\E_2\ominus\E_6$"),
           "p36": (r"$\E_2$", r"$\E_1\ominus\E_2$"), "p6b": (r"$\E_1$", r"$\Od$")}
CNAME = {"p3": "cPthree", "p36": "cPthreesix", "p6b": "cPsixb"}
STAGE = {"stokes": "Stokes", "p3": "$P_3$", "p36": "$P_{3,6}$", "p6b": "$P_{6b}$"}
DEPTHS = ["h1", "h2", "h4"]                    # data/depth/<name>.{npz,json}
DSEGS = ["d0", "d1", "d2"]                     # data/dseg/<name>.{npz,json,time}, in the order of mu
HCHAIN = 2.0                                   # the depth of the chain in data/hseg (nsw/verify_hseg.py)
BSTAGES = ["p3", "p36", "p6b"]                 # data/bdepth/<stage>_<name>.{npz,json,time} (nsw/verify_bdepth.py)
BSEGS = ["d0", "d1", "d2"]
SUB = ["s6", "p3", "s2"]                       # data/sub (nsw/verify_sub.py), in the order of the Stokes curve
SUBPOINT = {"s6": "$S_6$", "p3": "$P_3$", "s2": "$S_2$"}
SUBNAME = {"s6": "Ssix", "p3": "Pthree", "s2": "Stwo"}
SUBCLASS = {"s6": r"$\E_1\ominus\E_6$", "p3": r"$\E_2\ominus\E_6$", "s2": r"$\Od_3$"}
# the ends of parameter intervals and the heights that the prose of the text gives in decimal form; they stand for
# the nearest doubles, which differ from them by less than 1e-16 (checked by double_of_decimal, as is every end
# that the tables print as an exact decimal)
TEXT_DECIMALS = ("0.1355", "-0.01", "1e-5", "4e-5", "8e-5", "12e-5")


def path(*parts):
    return os.path.join(ROOT, *parts)


def rounded(x, sig, mode, exact=True):
    """x rounded to sig significant digits, up (ROUND_CEILING) or down (ROUND_FLOOR), as a Decimal: the exact value
    of the double, or with exact=False its shortest decimal form (for the end points of parameter intervals, which
    are chosen as decimal numbers)."""
    d = Decimal(float(x)) if exact else Decimal(repr(float(x)))
    if d == 0:
        return d
    e = d.adjusted() - sig + 1
    return d.quantize(Decimal(1).scaleb(e), rounding=mode)


def tex_num(d, sci_below=1e-2, sci_above=1e4):
    """A Decimal in LaTeX: plain for moderate sizes, m\\cdot10^{e} otherwise."""
    if d == 0:
        return "0"
    if sci_below <= abs(d) < sci_above:
        return format(d.normalize(), "f") if d == d.to_integral() else format(d, "f")
    m, e = f"{d:e}".split("e")
    m = m.rstrip("0").rstrip(".")
    return rf"{m}\cdot10^{{{int(e)}}}"


def up(x, sig=2, **kw):
    return tex_num(rounded(x, sig, ROUND_CEILING), **kw)


def down(x, sig=2, **kw):
    return tex_num(rounded(x, sig, ROUND_FLOOR), **kw)


def nearest_double_to_exp(x, a):
    """True if the double x is the double nearest to exp(a) (a an integer or a ball), decided in ball arithmetic
    with 200 bits: |x - exp(a)| < ulp(x) / 2, where x is not a power of two.  No function of the system library is
    used (math.ulp and math.frexp are exact)."""
    prec, ctx.prec = ctx.prec, 200
    try:
        x = float(x)
        assert x > 0 and math.frexp(x)[0] != 0.5
        return bool(abs(arb(x) - arb(a).exp()) < arb(math.ulp(x)) / 2)
    finally:
        ctx.prec = prec


def lo_hi(b, digits):
    """The ball b as an interval with `digits` decimals, rounded outward (from doubles that bound the ball)."""
    q = Decimal(1).scaleb(-digits)
    lo = Decimal(lower(b)).quantize(q, rounding=ROUND_FLOOR)
    hi = Decimal(upper(b)).quantize(q, rounding=ROUND_CEILING)
    return lo, hi


def common_digits(b, max_digits=14):
    """The decimal digits of the ball b that all its points share, followed by \\ldots (no space before a comma)."""
    for d in range(max_digits, 0, -1):
        a = Decimal(lower(b)).quantize(Decimal(1).scaleb(-d), rounding=ROUND_FLOOR)
        c = Decimal(upper(b)).quantize(Decimal(1).scaleb(-d), rounding=ROUND_FLOOR)
        if a == c:
            return f"{a}\\ldots"
    raise ValueError(b)


def minutes(name, d=SEGDIR):
    """Elapsed time of the proof of a segment (the `real` seconds of /usr/bin/time -l)."""
    with open(path(d, name + ".time")) as f:
        m = re.search(r"([0-9.]+) real", f.read())
    return float(m.group(1)) / 60


BUILDS = {}


def current_code(code, name, main):
    """Assert that the recorded checksums of the programs are those of the files in nsw/ (and that the record
    names the files that every result must name: nsw/nk.py, current_code), and that it names the main program."""
    nk.current_code(code, name)
    assert main in code, f"{name}: not a result of nsw/{main}"


def note_build(res, name):
    """Record the description of the build of a proof (compiler, options, versions) for the final comparison."""
    b = res["kernel_build"]
    assert b["source_sha256"] == nk.sha256(path("nsw", "kernel.c")), f"{name}: another kernel.c"
    BUILDS[name] = b


def current_results(ch, name):
    """Assert that the recorded checksums of the result files of the segments are those of the files."""
    for f_, sha in ch["results"].items():
        assert sha == nk.sha256(path(f_)), f"{name}: {f_} has changed since the junctions were checked"


def load_seg(name, stage):
    with open(path(SEGDIR, name + ".json")) as f:
        res = json.load(f)
    assert res["proved"], name
    assert res["input_sha256"] == nk.sha256(path(SEGDIR, name + ".npz")), f"{name}: not the proof of the data"
    assert res["stage"] == stage, name
    check_properties(name, stage, res["form"], res)
    current_code(res["code_sha256"], name, "verify_seg.py")
    note_build(res, name)
    return res


def load_point(name):
    with open(path("data", "proof", name + ".json")) as f:
        res = json.load(f)
    assert res["proved"] and res["nonsymmetric"] and res["regular"] and res["graph"] and res["period_2pi"]
    assert res["beta_zero"]
    assert res["input_sha256"] == nk.sha256(path("data", "proof", name + ".npz")), name
    assert {"prove_point.py", "verify_point.py", "kernel.py", "__init__.py"} <= set(res["code_sha256"]), name
    current_code(res["code_sha256"], name, "prove_point.py")
    note_build(res, "data/proof/" + name)
    return res, np.load(path("data", "proof", name + ".npz"))


def double_of_decimal(s):
    """The double nearest to the decimal number s (a string), asserted in exact rational arithmetic to differ from
    it by less than 1e-16, as the text says of the decimal ends of parameter intervals and heights."""
    x = float(s)
    assert abs(Fraction(x) - Fraction(s)) < Fraction(1, 10 ** 16), f"{s}: the nearest double differs by 1e-16 or more"
    return x


def param_tex(x):
    if x == 0:
        return "0"
    d = rounded(x, 6, ROUND_FLOOR if x > 0 else ROUND_CEILING, exact=False)
    if Decimal(repr(x)) != d:                 # not exact in six digits: say so with \approx
        return r"{\approx}" + tex_num(rounded(x, 4, ROUND_HALF_EVEN), sci_below=1e-3)
    assert double_of_decimal(str(d)) == x     # the decimal printed stands for x (the text says so)
    return tex_num(d.normalize(), sci_below=1e-3)


def interval_tex(a0, a1):
    """The parameter interval [a0, a1]; small exact end points share a power of ten."""
    ends = [Decimal(repr(float(a))) for a in (a0, a1)]
    small = [d for d in ends if d != 0]
    if small and max(abs(d) for d in small) < Decimal("1e-3") and all(param_tex(float(d)).find("approx") < 0
                                                                     for d in ends):
        e = min(d.adjusted() for d in small)
        lo, hi = [tex_num(d.scaleb(-e).normalize(), sci_below=1e-3) for d in ends]
        return f"$[{lo}, {hi}]\\cdot10^{{{e}}}$"
    return f"$[{param_tex(a0)}, {param_tex(a1)}]$"


def midpoint_tex(lo, hi, decimals=7):
    """The interval [lo, hi] as c +- d with c rounded to `decimals` decimals and d rounded up to two digits."""
    lo, hi = Decimal(float(lo)), Decimal(float(hi))
    mid = (lo + hi) / 2
    c = mid.quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_EVEN)
    d = (hi - lo) / 2 + abs(mid - c)
    d = d.quantize(Decimal(1).scaleb(d.adjusted() - 1), rounding=ROUND_CEILING)
    assert c - d <= lo and hi <= c + d
    return rf"{tex_num(c.normalize(), sci_below=1e-3)}\pm{tex_num(d)}"


def macros(out):
    lines = []
    for k, v in out.items():
        lines.append(rf"\newcommand{{\{k}}}{{{v}}}")
    return "\n".join(lines) + "\n"


def main():
    """Write the numbers and tables to a temporary folder and move them to paper/generated only when every check
    has passed, so that a failed run leaves the previous files as they were."""
    global OUT
    final = OUT
    OUT = tempfile.mkdtemp(prefix=".generated-", dir=HERE)
    try:
        make()
        os.makedirs(final, exist_ok=True)
        for f_ in sorted(os.listdir(OUT)):
            os.replace(os.path.join(OUT, f_), os.path.join(final, f_))
    finally:
        shutil.rmtree(OUT, ignore_errors=True)
        OUT = final


def make():
    m = {}
    text_doubles = {s_: double_of_decimal(s_) for s_ in TEXT_DECIMALS}
    segs = [(stage, name, load_seg(name, stage)) for stage, names in CHAIN for name in names]
    codes = {json.dumps(r["code_sha256"], sort_keys=True) for _, _, r in segs}
    assert len(codes) == 1, "the segments were proved with different versions of the programs"
    with open(path(SEGDIR, "chain.json")) as f:
        chain = json.load(f)
    assert chain["ok"] and chain["chain"] == [[s, n] for s, n in CHAIN]
    current_code(chain["code_sha256"], "data/seg/chain.json", "verify_chain.py")
    assert "verify_chain.py" in chain["code_sha256"]
    for _, name, _ in segs:
        assert chain["inputs"][name] == nk.sha256(path(SEGDIR, name + ".npz")), name
    current_results(chain, "data/seg/chain.json")
    byname = {n: r for _, n, r in segs}
    assert sorted(chain["results"]) == sorted([f"{SEGDIR}/{n}.json" for _, n, _ in segs]
                                              + [END + ".npz", END + ".json"]), "the results of the junctions"

    # the two points of Theorem 1
    p1, d1 = load_point("p6a_i6")
    p2, d2 = load_point("p6a_i20")
    for key, res, d in [("Six", p1, d1), ("Twenty", p2, d2)]:
        lam = float(d["lam"])
        assert lam == res["lam"]
        m[f"lam{key}"] = repr(lam)
        m[f"c{key}"] = common_digits(arb(lam).sqrt())
        m[f"c{key}short"] = common_digits(arb(lam).sqrt(), 6)
        m[f"M{key}"] = str(res["M"])
        m[f"r{key}"] = up(res["r"])
        m[f"ru{key}"] = down(res["r_unique"])
        m[f"asym{key}"] = down(res["asymmetry_margin"])
        crests = nm.crest_heights(d["x"].astype(float), 6)
        assert len(crests) == 6
        h = [v for _, v in crests]
        m[f"crestspread{key}"] = tex_num(rounded(max(h) - min(h), 2, ROUND_HALF_EVEN))   # computed in the center
    m["rmaxwaves"] = up(max(p1["r"], p2["r"]), 1)

    # segments
    m["nseg"] = str(len(segs))
    m["hmax"] = up(max(r["h"] for _, _, r in segs))
    assert max(segs, key=lambda x: x[2]["h"])[1] == CHAIN[-1][1][-1], "the text says: largest h on the last segment"
    assert all(r["b"] <= 1e3 for st, _, r in segs if st == "stokes"), "the text says: b <= 1e3"
    assert all(1e4 <= r["b"] <= 1e6 for st, _, r in segs if st != "stokes"), "the text says: 1e4 <= b <= 1e6"
    m["rminmax"] = up(max(r["r"] for _, _, r in segs), 1)
    m["rplusmin"] = down(min(r["r_unique"] for _, _, r in segs), 1)
    m["totalhours"] = str(round(sum(minutes(n) for _, n, _ in segs) / 60))
    m["epsmax"] = up(max(r["eps"] for _, _, r in segs))
    with open(path(SEGDIR, "tests.json")) as f:
        tests = json.load(f)
    proofs = {name: r for _, name, r in segs}
    ratios = []
    for t in tests:                            # compared with the bounds of the proofs as they are now
        name = os.path.basename(t["data"])[:-4]
        assert t["sha256"] == nk.sha256(path(t["data"])), name
        ratios.append((t["tail"] / proofs[name]["eps"], t["dist"] / proofs[name]["r"]))
        assert max(ratios[-1]) <= 1, name
    assert sorted(os.path.basename(t["data"])[:-4] for t in tests) == sorted(proofs), "the text says: all segments"
    first = CHAIN[0][1][0]
    assert all(t["ts"] == [-1.0, -0.43, 0.27, 1.0] for t in tests), "the text names these parameters"
    assert all(t["N2"] == (300 if t["data"].endswith(first + ".npz") else 3600) for t in tests), "the text says"
    m["ntested"] = str(len(tests))
    m["tailratiomax"] = up(max(a for a, _ in ratios))
    m["distratiomax"] = up(max(b for _, b in ratios))

    # the same checks at the two points of Theorem 1 (tests/test_tail.py)
    with open(path("data", "proof", "tests.json")) as f:
        ptests = {os.path.basename(t["data"])[:-4]: t for t in json.load(f)}
    assert sorted(ptests) == ["p6a_i20", "p6a_i6"], "the text says: both points"
    pratios = []
    for name, res, M2 in [("p6a_i6", p1, 3600), ("p6a_i20", p2, 4800)]:
        t = ptests[name]
        assert t["sha256"] == nk.sha256(path(t["data"])) and t["M2"] == M2 > res["N"], f"{name}: the text says"
        assert t["eps"] == res["eps"] and t["r"] == res["r"], f"{name}: not the current proof"
        pratios.append((t["tail"] / res["eps"], t["dist"] / res["r"]))
        assert max(pratios[-1]) <= 1, name
    m["pointtailratiomax"] = up(max(a for a, _ in pratios))
    # The distance of the check is computed in double precision.  For w_2 its rounding errors are far below r_-;
    # for w_1 they are not (r_- is of order 1e-11), and the text gives the proved ratio of the second proof instead.
    assert p2["r"] > 1e-8 > 1e2 * p1["r"], "the text says: double precision resolves the distance for w_2 only"
    m["distratioTwenty"] = tex_num(rounded(pratios[1][1], 2, ROUND_HALF_EVEN))
    m["distratioSix"] = tex_num(rounded(pratios[0][1], 2, ROUND_HALF_EVEN))

    # the second proof of Theorem 1 for w_1 (second_proof/, separate programs in ball arithmetic)
    sp = path("second_proof")
    w1 = np.load(os.path.join(sp, "input", "w1.npz"))
    x1, M1 = d1["x"].astype(float), p1["M"]
    assert len(x1) == 2 * M1 + 1 and len(w1["a"]) == len(w1["b"]) == M1 + 1, "second proof: the degree"
    assert np.array_equal(w1["a"], x1[:M1 + 1]) and w1["b"][0] == 0 and np.array_equal(w1["b"][1:], x1[M1 + 1:])
    assert float(w1["lam"]) == p1["lam"], "second proof: not the data of w_1"
    with open(os.path.join(sp, "input", "w1.txt")) as f:
        rows = [ln.split() for ln in f if ln.strip() and not ln.startswith("#")]
    assert float.fromhex(rows[0][0]) == p1["lam"] and len(rows) == M1 + 2
    assert all(int(k) == i and float.fromhex(a) == w1["a"][i] and float.fromhex(b) == w1["b"][i]
               for i, (k, a, b) in enumerate(rows[1:])), "second proof: the text file is not the data of w_1"
    with open(os.path.join(sp, "work", "result_N1500_Mg2000_refined.json")) as f:
        s2 = json.load(f)
    with open(os.path.join(sp, "work", "result_N1500_Mg2000_direct.json")) as f:
        s1 = json.load(f)
    with open(os.path.join(sp, "work", "linear_N1500_Mg2000.json")) as f:
        s0 = json.load(f)

    def sp_sha(*parts):
        return nk.sha256(os.path.join(sp, *parts))

    sp_code = {f_: sp_sha("work", f_) for f_ in ("common.py", "prove_linear.py", "prove_point.py", "refine.py")}
    sp_input = {f_: sp_sha("input", f_) for f_ in ("w1.txt", "w1.npz")}
    for s_ in (s0, s1, s2):
        assert s_["proved"] is True and s_["python_optimize"] == 0, "second proof: not a successful run"
        assert s_["code_sha256"] == sp_code, "second proof: not a result of the present programs"
        assert s_["input_sha256"] == sp_input, "second proof: not a result for the present input"
        assert s_["bhash"] == s0["bhash"] and s_["g_sha256"] == s0["g_sha256"] == sp_sha("work", "g_Mg2000.npz")
        assert (s_["N"], s_["Mg"]) == (1500, 2000), "second proof: the configuration of the text"
    for s_ in (s1, s2):
        assert s_["linear_sha256"] == sp_sha("work", "linear_N1500_Mg2000.json"), "second proof: other bounds"
    assert s1["dfile_sha256"] is None and s2["dfile_sha256"] == sp_sha("work", s2["dfile"]), "second proof: centre"
    assert s2["M"] == M1 and s2["N"] == s1["N"] and s2["dfile"] and s1["dfile"] is None
    assert 0 < s2["dist_lower"] <= s2["dist_upper"] <= p1["r"], "second proof: the distance is not within r_-"
    # the zero of the proof of Theorem 1 lies in the ball of uniqueness of the second proof: the same function
    assert p1["r"] < s2["uniq_radius_about_wbar"] and s2["dist_upper"] < p1["r_unique"]
    assert s2["uniq_radius_about_wbar"] >= p1["r_unique"], "the text says: the same statement of uniqueness"
    assert min(s2["q_lower_w1"], s2["p_lower_w1"], s2["a6_lower"], s2["a1_lower"]) > 0
    assert len(s2["witnesses"]) == 12 and s2["asymmetry_margin"] == min(w["lower"] for w in s2["witnesses"]) > 0
    assert s1["r_minus"] > p1["r"], "the text says: one step of the second proof gives a larger radius"
    m["spN"] = str(s2["N"])
    m["spMs"] = str(s2["centre_degree"])
    m["spdistlo"] = down(s2["dist_lower"], 6)
    m["spdisthi"] = up(s2["dist_upper"], 7)
    m["spru"] = down(s2["uniq_radius_about_wbar"], 3)
    m["spq"] = down(s2["q_lower_w1"], 4)
    m["spp"] = down(s2["p_lower_w1"], 4)
    m["spasym"] = down(s2["asymmetry_margin"], 4)
    gap = s2["dist_lower"] - ptests["p6a_i6"]["dist"]
    assert 0 < gap < s2["dist_upper"] - ptests["p6a_i6"]["dist"] < 1.2 * gap, "the text says: about"
    m["distgapSix"] = tex_num(rounded(gap, 1, ROUND_HALF_EVEN))
    assert pratios[0][1] < 0.9 < 0.95 < s2["dist_lower"] / p1["r"], "the text contrasts the two ratios"
    m["spratio"] = tex_num(rounded(s2["dist_upper"] / p1["r"], 3, ROUND_HALF_EVEN))
    assert m["spratio"] == tex_num(rounded(s2["dist_lower"] / p1["r"], 3, ROUND_HALF_EVEN)), "the ratio as one number"

    rows = []
    prev = None
    for stage, name, r in segs:
        d = np.load(path(SEGDIR, name + ".npz"))
        form = "d" if r["form"] == "desing" else "o"
        interval = interval_tex(r['a0'], r['a1'])
        if stage != prev and prev is not None:
            rows.append(r"\midrule")
        rows.append(" & ".join([STAGE[stage] if stage != prev else "", form, interval, str(r["dx"]), str(r["dB"]),
                                f"${up(r['b'])}$", f"${up(r['eps'])}$", f"${up(r['h'])}$", f"${up(r['r'])}$",
                                f"${down(r['r_unique'])}$", str(math.ceil(minutes(name)))]) + r" \\")
        prev = stage
        assert int(d["dB"]) == r["dB"]
    rows.append(r"\midrule")
    for label, res in [(r"$w_1$", p1), (r"$w_2$", p2)]:
        seconds = float(re.match(r"\[\s*([0-9]+)s\]", res["log"][-1]).group(1))      # the time of the last line
        rows.append(" & ".join([label, "point", r"---", "---", "---", f"${up(res['b'])}$", f"${up(res['eps'])}$",
                                f"${up(res['h'])}$", f"${up(res['r'])}$", f"${down(res['r_unique'])}$",
                                str(math.ceil(seconds / 60))]) + r" \\")
    with open(os.path.join(OUT, "table_segments.tex"), "w") as f:
        f.write("\\small\\setlength{\\tabcolsep}{4pt}\n\\begin{tabular}{@{}llllllllllr@{}}\n\\toprule\n"
                "Stage & Sys. & Parameter & $d_x$ & $d_B$ & $b$ & $\\varepsilon$ & $h$ & $r_-$ & $r_+$ & Min \\\\\n"
                "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

    # bifurcation points: lam at s = 0 of the desingularized segment of the stage, within r
    rows = []
    cdeep = {}
    for stage, names in CHAIN[1:]:
        name = names[0]
        res = byname[name]
        d = np.load(path(SEGDIR, name + ".npz"))
        assert str(d["form"]) == "desing" and float(d["a0"]) == 0.0
        lam_bar = cheb.eval_coeffs(d["LAM"][:, None], arb(-1))
        lam = arb(float(lam_bar[0][0]), float(lam_bar[1][0])) + arb(0, res["r"])
        lo, hi = lo_hi(lam.sqrt(), 11)
        cp, cr = CLASSES[stage]
        rows.append(f"{POINT[stage]} & {cp} & {cr} & $[{lo}, {hi}]$ & ${ZUFIRIA[stage]}$ \\\\")
        m[CNAME[stage]] = common_digits(lam.sqrt())
        cdeep[stage] = lam.sqrt()
    with open(os.path.join(OUT, "table_points.tex"), "w") as f:
        f.write("\\begin{tabular}{lllll}\n\\toprule\nPoint & $\\cP$ & $\\cR$ & Speed $c$ & "
                "\\citet{zufiria1987} \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

    # junctions
    stage_of = {n: s for s, ns in CHAIN for n in ns}
    rows = []
    for j in chain["junctions"]:
        assert j["ok"] and j["dist"] + j["rho"] < j["r_unique"]
        assert j["r_unique"] == byname[j["target"]]["r_unique"], f"{j['label']}: not the radius of the proof"
        lab = j["label"]
        if lab.startswith("bifurcation point of "):
            kind, src = "(iii)", POINT[lab.split()[-1]]
        elif "->" in lab:
            a, b = [s.strip() for s in lab.split("->")]
            ra = byname[a]
            kind = "(ii)" if ra["form"] == "desing" else "(i)"
            src = r"\texttt{" + a.replace("_", r"\_") + "}"
        else:
            kind, src = "(iv)", "$w_1$"
        tgt = r"\texttt{" + j["target"].replace("_", r"\_") + "}"
        T = "$-1$" if j["t_lo"] == j["t_hi"] == -1 else f"${midpoint_tex(j['t_lo'], j['t_hi'])}$"
        rows.append(f"{kind} & {src} & {tgt} & {T} & ${up(j['dist'])}$ & ${up(j['rho'])}$ & "
                    f"${down(j['r_unique'])}$ \\\\")
        assert stage_of[j["target"]]
    labels = []                                # the junctions of the chain, in the order of verify_chain.py
    for i, (stage, names) in enumerate(CHAIN):
        labels += ([f"bifurcation point of {stage}"] if i else []) + [f"{x} -> {y}" for x, y in zip(names, names[1:])]
    assert [j["label"] for j in chain["junctions"]] == labels + [END], "the junctions of the chain"
    assert all(j["target"] == j["label"].split(" -> ")[1] for j in chain["junctions"] if " -> " in j["label"])
    m["njunctions"] = str(len(chain["junctions"]))
    last = chain["junctions"][-1]
    assert last["label"] == "data/proof/p6a_i6" and last["rho"] == p1["r"]
    assert p1["M"] > 2400 and all(r["N"] == 2400 for _, _, r in segs), "the text says: more modes for w_1"
    m["junctionratio"] = str(int(round((last["dist"] + last["rho"]) / last["rho"], -1)))   # left side of the junction / r_1
    with open(os.path.join(OUT, "table_junctions.tex"), "w") as f:
        f.write("\\small\n\\begin{tabular}{lllllll}\n\\toprule\nKind & From & Target & $T$ & Distance & "
                "$r_y$ & $r_+$ \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

    # the curve in the depth (Theorem 4): segments in mu = exp(-2H) and their junctions
    dsegs = []
    for name in DSEGS:
        with open(path("data", "dseg", name + ".json")) as f:
            r = json.load(f)
        for key in ("proved", "beta_zero", "nonsymmetric", "period_2pi", "regular", "graph", "bottom"):
            assert r[key] is True, (name, key)
        assert r["input_sha256"] == nk.sha256(path("data", "dseg", name + ".npz")), f"{name}: not the proof of the data"
        assert r["lam"] == p1["lam"], "the text says: lambda = lambda_1"
        dsegs.append((name, r))
    assert len({json.dumps(r["code_sha256"], sort_keys=True) for _, r in dsegs}) == 1, "different programs"
    current_code(dsegs[0][1]["code_sha256"], "data/dseg", "verify_dseg.py")
    for name, r in dsegs:
        note_build(r, "data/dseg/" + name)
    assert dsegs[0][1]["mu0"] == 0.0 and nearest_double_to_exp(dsegs[-1][1]["mu1"], -2)
    assert all(a["mu1"] == b["mu0"] for (_, a), (_, b) in zip(dsegs, dsegs[1:]))
    with open(path("data", "dseg", "chain.json")) as f:
        dch = json.load(f)
    assert dch["ok"] and [j["target"] for j in dch["junctions"]] == [f"data/dseg/{n}.npz" for n in DSEGS]
    assert dch["junctions"][0]["source"] == "data/proof/p6a_i6.npz"
    assert [j["source"] for j in dch["junctions"][1:]] == [f"data/dseg/{n}.npz" for n in DSEGS[:-1]]
    dbyname = dict(dsegs)
    for j, (name, r) in zip(dch["junctions"], dsegs):
        assert j["ok"] and j["dist"] + j["r_source"] < j["r_unique"] == r["r_unique"], f"{name}: junction"
        assert j["r_source"] == (p1["r"] if j["source"] == "data/proof/p6a_i6.npz"
                                 else dbyname[os.path.basename(j["source"])[:-4]]["r"]), f"{name}: not the radius"
    assert sorted(dch["inputs"]) == sorted([f"data/proof/p6a_i6.{e}" for e in ("npz", "json")]
                                           + [f"data/dseg/{n}.{e}" for n in DSEGS for e in ("npz", "json")])
    current_code(dch["code_sha256"], "data/dseg/chain.json", "verify_dseg.py")
    assert "verify_dseg.py" in dch["code_sha256"]
    for f_, sha in dch["inputs"].items():
        assert sha == nk.sha256(path(f_)), f_
    with open(path("data", "dseg", "tests.json")) as f:
        stests = {os.path.basename(t["data"])[:-4]: t for t in json.load(f)}
    assert sorted(stests) == sorted(DSEGS), "the text says: all segments in the depth"
    for name, r in dsegs:
        t = stests[name]
        assert t["sha256"] == nk.sha256(path(t["data"])) and t["M2"] == 3600 and t["ts"] == [-1.0, -0.43, 0.27, 1.0]
        assert t["tail"] <= r["eps"] and t["dist"] <= r["r"], name
    last = dsegs[-1][1]
    # Theorem 4 bounds d(e^-2): the last segment ends at mu1, the double nearest to e^-2, which exceeds e^-2, so
    # a_0 is enclosed at the parameter t* < 1 with mu(t*) = e^-2 (H = 1 exactly), with the radius r of the proof
    dl = np.load(path("data", "dseg", DSEGS[-1] + ".npz"))
    assert float(dl["mu1"]) == last["mu1"] and nearest_double_to_exp(last["mu1"], -2)
    prec, ctx.prec = ctx.prec, 200
    ts = (arb(-2).exp() - (arb(last["mu0"]) + arb(last["mu1"])) / 2) / ((arb(last["mu1"]) - arb(last["mu0"])) / 2)
    ctx.prec = prec
    assert ts > -1 and ts < 1
    am, ar = cheb.eval_coeffs(dl["X"][:, :1], ts)
    dend = 1 - arb(float(am[0]), float(ar[0])) + arb(0, last["r"])
    assert abs(upper(dend) - last["depth_end_upper"]) < 1e-12, "d(e^-2) and the enclosure at t = 1 differ"
    m["dend"] = up(upper(dend), 5)
    m["dendratio"] = up(upper(dend / (2 * arb.pi())), 4)
    m["ndseg"] = str(len(dsegs))
    m["dsegemax"] = up(max(r["e"] for _, r in dsegs), 1)
    m["dsegjoindist"] = up(dch["junctions"][0]["dist"], 1)
    m["dsegtailratiomax"] = up(max(stests[n]["tail"] / r["eps"] for n, r in dsegs))
    m["dsegdistratiomax"] = up(max(stests[n]["dist"] / r["r"] for n, r in dsegs))
    m["dsegspreadmax"] = up(max(stests[n]["bernoulli_spread"] for n, _ in dsegs), 1)
    interp = []
    for name, _ in dsegs:
        with open(path("data", "dseg", name + "_prepare.log")) as f:
            interp.append(float(re.search(r"interpolation error ([0-9.e+-]+)", f.read()).group(1)))
    m["dseginterp"] = up(max(interp), 1)
    m["dseghours"] = str(round(sum(minutes(n, os.path.join("data", "dseg")) for n, _ in dsegs) / 60))

    def H_tex(mu):
        if mu == 0:
            return r"\infty"
        H = -0.5 * math.log(mu)                     # for the display only; an exact value is checked below
        if abs(H - round(H, 2)) < 1e-12:
            H100 = round(100 * H)
            assert nearest_double_to_exp(mu, -arb(H100) / 50), "the caption says: the double nearest to e^(-2H)"
            return f"{H100 / 100:g}"
        return rf"{{\approx}}{H:.4f}"

    rows = []
    for name, r in dsegs:
        rows.append(" & ".join([f"$[{H_tex(r['mu1'])}, {H_tex(r['mu0'])}]$", str(r["M"]), str(r["dx"]),
                                str(r["dB"]), str(r["D"]), f"${up(r['e'], 1)}$", f"${up(r['h'])}$",
                                f"${up(r['r'])}$", f"${down(r['r_unique'])}$", f"${down(r['asymmetry_margin'])}$",
                                str(math.ceil(minutes(name, os.path.join("data", "dseg"))))]) + r" \\")
    with open(os.path.join(OUT, "table_dseg.tex"), "w") as f:
        f.write("\\small\n\\begin{tabular}{llllllllllr}\n\\toprule\n"
                "$H$ & $M$ & $d_x$ & $d_B$ & $D$ & $e_\\sigma$ & $h$ & $r_-$ & $r_+$ & Asymmetry & Min \\\\\n"
                "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

    # finite depth at single points
    deps = []
    for name in DEPTHS:
        with open(path("data", "depth", name + ".json")) as f:
            r = json.load(f)
        for key in ("proved", "beta_zero", "nonsymmetric", "period_2pi", "regular", "graph", "bottom",
                    "depth_positive"):
            assert r[key] is True, (name, key)
        assert r["input_sha256"] == nk.sha256(path("data", "depth", name + ".npz")), f"{name}: not the proof of the data"
        d = np.load(path("data", "depth", name + ".npz"))
        assert float(d["lam"]) == r["lam"] == p1["lam"], "the text says: lambda = lambda_1"
        assert r["M"] == r["N"] == nm.nmodes(d["x"]) and r["Mg"] == r["M"] // 2
        deps.append((float(d["h"]), r))
    assert len({json.dumps(r["code_sha256"], sort_keys=True) for _, r in deps}) == 1, "different programs"
    current_code(deps[0][1]["code_sha256"], "data/depth", "verify_depth.py")
    for H, r in deps:
        note_build(r, f"data/depth/H={H:g}")
    assert {H: r["M"] for H, r in deps} == {1.0: 3000, 2.0: 2400, 4.0: 2400}, "the text says"
    deps.sort(key=lambda x: x[0])
    with open(path("data", "depth", "tests.json")) as f:
        dtests = {os.path.basename(t["data"])[:-4]: t for t in json.load(f)}
    assert sorted(dtests) == sorted(DEPTHS), "the text says: all depths"
    for name in DEPTHS:
        t, r = dtests[name], json.load(open(path("data", "depth", name + ".json")))
        assert t["sha256"] == nk.sha256(path(t["data"])) and t["M2"] == 3600, name
        assert t["tail"] <= r["eps"] and t["dist"] <= r["r"], name
        assert r["c_lower"] <= math.sqrt(t["c2"]) <= r["c_upper"], name
    # the zero of a proof at a single depth H is the wave of the curve of Theorem 4 at mu = e^(-2H): a junction with
    # the segment that contains this mu, at the parameter t* with mu(t*) = e^(-2H), as in kind (iv).  The systems
    # are the same, (w, beta) -> (F_H(w, lam_1) + beta sin(6u), b_6(w)), with the norm ||w||_X + |beta| and beta = 0
    # in both centers, and the distance of the centers plus the radius of the proof must be below the radius of
    # uniqueness of the segment
    djratio = []
    hname = {float(np.load(path("data", "depth", n + ".npz"))["h"]): n for n in DEPTHS}
    for H, r in deps:
        name = hname[H]
        xp = np.load(path("data", "depth", name + ".npz"))["x"]
        prec, ctx.prec = ctx.prec, 200
        mu = (arb(-2) * arb(H)).exp()
        hits = []
        for sname, sr in dsegs:
            ts = (mu - (arb(sr["mu0"]) + arb(sr["mu1"])) / 2) / ((arb(sr["mu1"]) - arb(sr["mu0"])) / 2)
            if ts > -1 and ts < 1:
                hits.append((sname, sr, ts))
        ctx.prec = prec
        assert hits, f"{name}: mu = exp(-2H) is inside no segment of the curve in the depth"
        sname, sr, ts = hits[0]
        ds = np.load(path("data", "dseg", sname + ".npz"))
        assert float(ds["lam"]) == r["lam"] == sr["lam"], "the proofs are at different speeds"
        wm, wr = cheb.eval_coeffs(ds["X"], ts)
        Ms, Mp = (len(wm) - 1) // 2, (len(xp) - 1) // 2
        assert len(wm) == 2 * Ms + 1 and len(xp) == 2 * Mp + 1
        dist = arb(0)
        for k in range(max(Ms, Mp) + 1):
            idx = [(k, k)] if k == 0 else [(k, k), (Ms + k, Mp + k)]         # a_k and b_k in the two centers
            for i_s, i_p in idx:
                cs = arb(float(wm[i_s]), float(wr[i_s])) if k <= Ms else arb(0)
                cp = arb(float(xp[i_p])) if k <= Mp else arb(0)
                dist += max(k, 1) * abs(cs - cp)
        left = dist + arb(r["r"])
        assert left.is_finite() and upper(left) < sr["r_unique"], f"{name}: the junction with {sname} fails"
        djratio.append(upper(left / arb(sr["r_unique"])))
        print(f"junction of data/depth/{name} with data/dseg/{sname}: distance {upper(dist):.3e} + r {r['r']:.3e} < "
              f"r_+ {sr['r_unique']:.3e}")
    m["depthjunctionmax"] = up(max(djratio))
    m["Hlist"] = ", ".join(f"{H:g}" for H, _ in deps)
    m["depthtailratiomax"] = up(max(t["tail"] / json.load(open(path("data", "depth", n + ".json")))["eps"]
                                    for n, t in dtests.items()))
    m["depthdistratiomax"] = up(max(t["dist"] / json.load(open(path("data", "depth", n + ".json")))["r"]
                                    for n, t in dtests.items()))
    m["depthspreadmax"] = up(max(t["bernoulli_spread"] for t in dtests.values()), 1)
    m["depthhmax"] = up(max(r["h"] for _, r in deps))
    m["dratiomin"] = down(min(lower(arb(r["depth_lower"]) / (2 * arb.pi())) for _, r in deps))
    m["dratiomax"] = up(max(upper(arb(r["depth_upper"]) / (2 * arb.pi())) for _, r in deps))
    rows = []
    for H, r in deps:
        dd = arb(r["depth_lower"]).union(arb(r["depth_upper"]))
        cc = arb(r["c_lower"]).union(arb(r["c_upper"]))
        rows.append(" & ".join([f"${H:g}$", f"${common_digits(dd)}$", f"${common_digits(cc)}$",
                                f"${common_digits(dd / (2 * arb.pi()), 4)}$", str(r["M"]), f"${up(r['h'])}$",
                                f"${up(r['r'])}$", f"${down(r['r_unique'])}$", f"${down(r['asymmetry_margin'])}$"])
                    + r" \\")
    with open(os.path.join(OUT, "table_depth.tex"), "w") as f:
        f.write("\\small\n\\begin{tabular}{lllllllll}\n\\toprule\n"
                "$H$ & $d$ & $c$ & $d/(2\\pi)$ & $M$ & $h$ & $r_-$ & $r_+$ & Asymmetry \\\\\n"
                "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

    # the chain on finite depth (Theorem 5): segments, junctions, bifurcation points and checks
    hd = os.path.join("data", "hseg")
    hsegs = []
    for stage, names in CHAIN_H:
        for name in names:
            with open(path(hd, name + ".json")) as f:
                r = json.load(f)
            assert r["proved"] and r["regular"] and r["graph"] and r["bottom"], name
            assert r["input_sha256"] == nk.sha256(path(hd, name + ".npz")), f"{name}: not the proof of the data"
            assert r["depth"] == HCHAIN and float(np.load(path(hd, name + ".npz"))["h"]) == HCHAIN, name
            assert r["N"] == 2400, "the text says: 2400 modes"
            assert r["stage"] == stage, name
            check_properties(name, stage, r["form"], r)
            hsegs.append((stage, name, r))
    # the text (Section 5.1): the original segments start at a = 1e-5; on finite depth the last original segment of
    # the last stage is replaced by two, on [4, 8] 1e-5 and [8, 12] 1e-5
    hends = {n: (r["a0"], r["a1"]) for _, n, r in hsegs}
    assert all(byname[ns[1]]["a0"] == text_doubles["1e-5"] for _, ns in CHAIN[1:]), "the text says: from a = 1e-5"
    assert all(hends[ns[1]][0] == text_doubles["1e-5"] for _, ns in CHAIN_H[1:]), "the text says: from a = 1e-5"
    assert [hends["p6b_03"], hends["p6b_04"]] == [(text_doubles["4e-5"], text_doubles["8e-5"]),
                                                  (text_doubles["8e-5"], text_doubles["12e-5"])], "[4,8], [8,12] 1e-5"
    assert len({json.dumps(r["code_sha256"], sort_keys=True) for _, _, r in hsegs}) == 1, "different programs"
    current_code(hsegs[0][2]["code_sha256"], "data/hseg", "verify_hseg.py")
    for _, name, r in hsegs:
        note_build(r, "data/hseg/" + name)
    with open(path(hd, "chain.json")) as f:
        hch = json.load(f)
    assert hch["ok"] and hch["depth"] == HCHAIN and hch["chain"] == [[s, n] for s, n in CHAIN_H]
    current_code(hch["code_sha256"], "data/hseg/chain.json", "verify_hchain.py")
    assert "verify_hchain.py" in hch["code_sha256"]
    for _, name, _ in hsegs:
        assert hch["inputs"][name] == nk.sha256(path(hd, name + ".npz")), name
    current_results(hch, "data/hseg/chain.json")
    assert sorted(hch["results"]) == sorted(f"{hd}/{n}.json" for _, n, _ in hsegs), "the results of the junctions"
    hbyname = {n: r for _, n, r in hsegs}
    for j in hch["junctions"]:
        assert j["ok"] and j["r_unique"] == hbyname[j["target"]]["r_unique"], f"{j['label']}: not the radius of the proof"
        assert j["dist"] + j["rho"] < j["r_unique"], j["label"]
    hlabels = []                               # the junctions of the chain, in the order of verify_hchain.py
    for i, (stage, names) in enumerate(CHAIN_H):
        hlabels += ([f"bifurcation point of {stage}"] if i else []) + [f"{x} -> {y}" for x, y in zip(names, names[1:])]
    assert [j["label"] for j in hch["junctions"][:-1]] == hlabels, "the junctions of the chain"
    assert all(j["target"] == j["label"].split(" -> ")[1] for j in hch["junctions"] if " -> " in j["label"])
    assert hch["junctions"][-1]["label"].startswith("data/dseg/d1 at t* = ") and \
        hch["junctions"][-1]["target"] in CHAIN_H[-1][1], "the junction with the curve in the depth"
    # verify_hchain proves -1 < t* < 1 with 200 bits; the recorded ends are rounded outward to doubles
    assert hch["end"] == "data/dseg/d1" and -1 <= hch["end_t"][0] <= hch["end_t"][1] <= 1, "the text says: d1"
    for ext in (".npz", ".json"):
        assert hch["inputs"]["data/dseg/d1" + ext] == nk.sha256(path("data/dseg/d1" + ext)), "d1 has changed"
    with open(path(hd, "tests.json")) as f:
        htests = {os.path.basename(t["data"])[:-4]: t for t in json.load(f)}
    assert sorted(htests) == sorted(n for _, n, _ in hsegs), "the text says: all segments on finite depth"
    hproofs = {n: r for _, n, r in hsegs}
    for name, t in htests.items():
        assert t["sha256"] == nk.sha256(path(t["data"])) and t["ts"] == [-1.0, -0.43, 0.27, 1.0]
        assert t["N2"] == (300 if name == CHAIN[0][1][0] else 3600), name
        assert t["tail"] <= hproofs[name]["eps"] and t["dist"] <= hproofs[name]["r"], name
    m["Hchain"] = f"{HCHAIN:g}"
    m["nhseg"] = str(len(hsegs))
    m["hseghmax"] = up(max(r["h"] for _, _, r in hsegs))
    m["hsegrmax"] = up(max(r["r"] for _, _, r in hsegs), 1)
    m["hsegrplusmin"] = down(min(r["r_unique"] for _, _, r in hsegs), 1)
    m["hseghours"] = str(round(sum(minutes(n, hd) for _, n, _ in hsegs) / 60))
    m["hsegtailratiomax"] = up(max(htests[n]["tail"] / r["eps"] for n, r in hproofs.items()))
    m["hsegdistratiomax"] = up(max(htests[n]["dist"] / r["r"] for n, r in hproofs.items()))
    m["hsegspreadmax"] = up(max(t["bernoulli_spread"] for t in htests.values()), 1)
    m["hnjunctions"] = str(len(hch["junctions"]))
    hlast = hch["junctions"][-1]
    assert all(j["ok"] and j["dist"] + j["rho"] < j["r_unique"] for j in hch["junctions"])
    assert hlast["label"].startswith("data/dseg/d1") and hlast["rho"] == dsegs[1][1]["r"]
    # the parameter a = ell(w_H) of the end point in its segment (the text: near, three digits)
    he = hproofs[hlast["target"]]
    a_end = (he["a0"] + he["a1"]) / 2 + (he["a1"] - he["a0"]) / 2 * (hlast["t_lo"] + hlast["t_hi"]) / 2
    m["hendell"] = tex_num(rounded(a_end, 3, ROUND_HALF_EVEN))
    dlast = chain["junctions"][-1]
    de = proofs[dlast["target"]]
    a_deep = (de["a0"] + de["a1"]) / 2 + (de["a1"] - de["a0"]) / 2 * dlast["t_hi"]
    assert a_end > 1.2 * a_deep, "the text: P-6a reaches lam_1 farther from P6b than on deep water"
    hratios = [(j["dist"] + j["rho"]) / j["r_unique"] for j in hch["junctions"]]
    assert max(hratios) == hratios[-1], "the text: the largest ratio is at the last junction"
    m["hjunctionmarginmax"] = up(max(hratios))
    rows = []
    prev = None
    for stage, name, r in hsegs:
        form = "d" if r["form"] == "desing" else "o"
        if stage != prev and prev is not None:
            rows.append(r"\midrule")
        rows.append(" & ".join([STAGE[stage] if stage != prev else "", form, interval_tex(r["a0"], r["a1"]),
                                str(r["dx"]), str(r["dB"]), f"${up(r['b'])}$", f"${up(r['eps'])}$",
                                f"${up(r['h'])}$", f"${up(r['r'])}$", f"${down(r['r_unique'])}$",
                                str(math.ceil(minutes(name, hd)))]) + r" \\")
        prev = stage
    with open(os.path.join(OUT, "table_hseg.tex"), "w") as f:
        f.write("\\small\\setlength{\\tabcolsep}{4pt}\n\\begin{tabular}{@{}llllllllllr@{}}\n\\toprule\n"
                "Stage & Sys. & Parameter & $d_x$ & $d_B$ & $b$ & $\\varepsilon$ & $h$ & $r_-$ & $r_+$ & Min \\\\\n"
                "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    rows = []
    hshift = {}
    for stage, _ in CHAIN[1:]:
        v = hch["points"][stage]
        sl = arb(v["sqrt_lam"][0]).union(arb(v["sqrt_lam"][1]))
        cc = arb(v["c"][0]).union(arb(v["c"][1]))
        dd = arb(v["mean_depth"][0]).union(arb(v["mean_depth"][1]))
        assert sl.overlaps(cc), "the text says: c and lam^(1/2) agree within the enclosures"
        assert abs(float(dd.mid()) / (2 * math.pi) - 0.32) < 0.005, "the text: a mean depth of about 0.32 wavelengths"
        # the shift of the speed from deep water to the depth H (the text: about, two digits)
        shift = cc - cdeep[stage]
        assert shift > 0 and shift.rad() < 1e-2 * abs(shift.mid()), stage
        m["hshift" + CNAME[stage][1:]] = tex_num(rounded(float(shift.mid()), 2, ROUND_HALF_EVEN))
        hshift[stage] = float(shift.mid())
        rows.append(f"{POINT[stage]} & ${m[CNAME[stage]]}$ & ${common_digits(cc)}$ & ${common_digits(dd)}$ \\\\")
    gap = float((cdeep["p6b"] - cdeep["p36"]).mid())
    assert 0.3 < hshift["p36"] / gap < 0.37 and 0.22 < hshift["p6b"] / gap < 0.28, "the text: a third, a quarter"
    assert hshift["p3"] < 0.2 * hshift["p6b"], "the text: P3 moves much less"
    with open(os.path.join(OUT, "table_hpoints.tex"), "w") as f:
        f.write("\\begin{tabular}{llll}\n\\toprule\nPoint & $c$, $H=\\infty$ & "
                f"$c$, $H={HCHAIN:g}$ & $d$, $H={HCHAIN:g}$ \\\\\n"
                "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

    # the bifurcation points in the depth (Theorem 6): segments, junctions, speeds at H = 1 and checks
    bd = os.path.join("data", "bdepth")
    bsegs = []
    for stage in BSTAGES:
        for name in BSEGS:
            stem = f"{stage}_{name}"
            with open(path(bd, stem + ".json")) as f:
                r = json.load(f)
            for key in ("proved", "regular", "graph", "bottom"):
                assert r[key] is True, (stem, key)
            assert stage != "p6b" or r["beta_zero"] is True, stem
            assert r["stage"] == stage, stem
            # the minimal period of the Stokes waves p at the point (stages p3, p36: 2 pi / 6 and 2 pi / 2), of
            # p in the last stage and of the kernel function r of all stages
            assert np.gcd.reduce(sorted(set(r["nonzero_modes_of_p_le_12"]))) == {"p3": 6, "p36": 2, "p6b": 1}[stage] \
                and r["nonzero_modes_of_r_le_12"], f"{stem}: minimal period"
            assert np.gcd.reduce(sorted(set(r["nonzero_modes_of_p_le_12"]) | set(r["nonzero_modes_of_r_le_12"]))) \
                == PERIOD_INDEX[stage], f"{stem}: minimal period"
            assert r["input_sha256"] == nk.sha256(path(bd, stem + ".npz")), f"{stem}: not the proof of the data"
            assert r["N"] == r["M"] == 2400 and r["Mg"] == 1200, "the text says: 2400 and 1200 modes"
            assert (r["dx"], r["dB"], r["D"]) == ((10, 8, 10) if name == BSEGS[-1] else (8, 6, 8)), "the text says"
            bsegs.append((stage, stem, r))
    assert len({json.dumps(r["code_sha256"], sort_keys=True) for _, _, r in bsegs}) == 1, "different programs"
    current_code(bsegs[0][2]["code_sha256"], "data/bdepth", "verify_bdepth.py")
    for _, stem, r in bsegs:
        note_build(r, "data/bdepth/" + stem)
    bchains = {}
    for stage in BSTAGES:
        with open(path(bd, f"{stage}_chain.json")) as f:
            ch = json.load(f)
        assert ch["ok"] and ch["stage"] == stage
        for f_, sha in ch["inputs"].items():
            assert sha == nk.sha256(path(f_)), f_
        current_code(ch["code_sha256"], f"data/bdepth/{stage}_chain.json", "verify_bchain.py")
        assert "verify_bchain.py" in ch["code_sha256"]
        assert all(j["ok"] and j["dist"] + j["r_source"] < j["r_unique"] for j in ch["junctions"])
        assert [j["kind"] for j in ch["junctions"]] == ["deep water", "next", "next", "fixed depth"]
        assert [p["depth"] for p in ch["points"]] == [1.0]
        bchains[stage] = ch
    stems = {stem: r for _, stem, r in bsegs}
    for stage, stem, r in bsegs:
        if stem.endswith(BSEGS[0]):
            assert r["mu0"] == 0.0
        if stem.endswith(BSEGS[-1]):
            assert nearest_double_to_exp(r["mu1"], -2), "the text says: the double nearest to e^-2"
    with open(path(bd, "tests.json")) as f:
        btests = {os.path.basename(t["data"])[:-4]: t for t in json.load(f)}
    assert sorted(btests) == sorted(stems), "the text says: all segments of Theorem 6"
    for stem, t in btests.items():
        assert t["sha256"] == nk.sha256(path(t["data"])) and t["N2"] == 3600 and t["ts"] == [-1.0, -0.43, 0.27, 1.0]
        assert t["tail"] <= stems[stem]["eps"] and t["dist"] <= stems[stem]["r"], stem
    m["nbseg"] = str(len(bsegs))
    m["bseghours"] = str(round(sum(minutes(n, bd) for _, n, _ in bsegs) / 60))
    m["bseghmax"] = up(max(r["h"] for _, _, r in bsegs))
    m["bsegrmax"] = up(max(r["r"] for _, _, r in bsegs), 1)
    m["bsegrplusmin"] = down(min(r["r_unique"] for _, _, r in bsegs), 1)
    m["bsegtailratiomax"] = up(max(btests[n]["tail"] / r["eps"] for n, r in stems.items()))
    m["bsegdistratiomax"] = up(max(btests[n]["dist"] / r["r"] for n, r in stems.items()))
    m["bsegspreadmax"] = up(max(t["bernoulli_spread"] for t in btests.values()), 1)
    interp = []
    for stem in stems:
        with open(path(bd, stem + "_prepare.log")) as f:
            interp.append(float(re.search(r"interpolation error ([0-9.e+-]+)", f.read()).group(1)))
    m["bseginterp"] = up(max(interp), 1)
    m["bjunctionmarginmax"] = up(max((j["dist"] + j["r_source"]) / j["r_unique"]
                                     for ch in bchains.values() for j in ch["junctions"]))
    bdend = max(ch["points"][0]["mean_depth"][1] for ch in bchains.values())
    m["bdend"] = up(bdend, 5)
    m["bdendratio"] = up(upper(arb(bdend) / (2 * arb.pi())), 4)
    rows = []
    cH1 = {}
    for stage in BSTAGES:
        v = bchains[stage]["points"][0]
        cc = arb(v["c"][0]).union(arb(v["c"][1]))
        dd = arb(v["mean_depth"][0]).union(arb(v["mean_depth"][1]))
        c2 = hch["points"][stage]
        c2 = arb(c2["c"][0]).union(arb(c2["c"][1]))
        shift = cc - cdeep[stage]
        assert shift > 0 and shift.rad() < 1e-2 * abs(shift.mid()) and cc > c2 > cdeep[stage], stage
        m["bshift" + CNAME[stage][1:]] = tex_num(rounded(float(shift.mid()), 2, ROUND_HALF_EVEN))
        cH1[stage] = cc
        rows.append(f"{POINT[stage]} & ${m[CNAME[stage]]}$ & ${common_digits(c2)}$ & ${common_digits(cc)}$ & "
                    f"${common_digits(dd)}$ \\\\")
    # the text: at H = 1 the speeds lie in the same order as on deep water
    order = sorted(BSTAGES, key=lambda s: float(cdeep[s].mid()))
    assert all(cdeep[a] < cdeep[b] and cH1[a] < cH1[b] for a, b in zip(order, order[1:])), "the order changes"
    # the discussion: at H = 1 the difference of the speeds of P3 and P3,6 is about a third of that on deep water
    ratio = (cH1["p3"] - cH1["p36"]) / (cdeep["p3"] - cdeep["p36"])
    assert ratio > 0.28 and ratio < 0.36, ratio
    with open(os.path.join(OUT, "table_bpoints.tex"), "w") as f:
        f.write("\\begin{tabular}{lllll}\n\\toprule\nPoint & $c$, $H=\\infty$ & "
                f"$c$, $H={HCHAIN:g}$ & $c$, $H=1$ & $d$, $H=1$ \\\\\n"
                "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    rows = []
    prev = None
    for stage, stem, r in bsegs:
        if stage != prev and prev is not None:
            rows.append(r"\midrule")
        rows.append(" & ".join([STAGE[stage] if stage != prev else "", f"$[{H_tex(r['mu1'])}, {H_tex(r['mu0'])}]$",
                                str(r["dx"]), str(r["dB"]), str(r["D"]), f"${up(r['e'], 1)}$",
                                f"${up(r['eps'])}$", f"${up(r['h'])}$", f"${up(r['r'])}$",
                                f"${down(r['r_unique'])}$", str(math.ceil(minutes(stem, bd)))]) + r" \\")
        prev = stage
    with open(os.path.join(OUT, "table_bdepth.tex"), "w") as f:
        f.write("\\small\n\\begin{tabular}{llllllllllr}\n\\toprule\n"
                "Stage & $H$ & $d_x$ & $d_B$ & $D$ & $e_\\sigma$ & $\\varepsilon$ & $h$ & $r_-$ & $r_+$ & Min \\\\\n"
                "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

    # the bifurcation points S6 and S2 on the Stokes waves (nsw/verify_sub.py) and P3 between them
    sd = path("data", "sub")
    with open(os.path.join(sd, "chain.json")) as f:
        sub = json.load(f)
    assert sub["ok"] and sub["order_s6_p3_s2"] and sub["points"]["s2"]["r_crest_nonzero"]
    current_code(sub["code_sha256"], "data/sub/chain.json", "verify_sub.py")
    assert "verify_sub.py" in sub["code_sha256"]
    for f_, sha in sub["inputs"].items():
        assert sha == nk.sha256(path(f_)), f"{f_} has changed since the junctions of data/sub were checked"
    PERIOD_INDEX.update(s2=3, s6=1)                # as in nsw/verify_sub.py
    assert all(j["target"] == CHAIN[0][1][-1] for j in sub["points"].values()), "the text says: the last Stokes segment"
    with open(os.path.join(sd, "tests.json")) as f:
        stests = {os.path.basename(t["data"])[:-4]: t for t in json.load(f)}
    assert sorted(stests) == ["s2_00", "s6_00"], "the text says: both segments"
    last_stokes = byname[CHAIN[0][1][-1]]
    # the facts about the Stokes stage that the text states (Section 2 and the proofs of Propositions 3 and 4):
    # s runs from 0 to -0.01 on the first segment (the double -0.01); on the later segments the parameter is the
    # truncated height, at most the double 0.1355, where the last segment ends; the truncation omits only modes
    # above N = M, so the height differs from it by at most 2 r_-/(N+1) < 1e-12, and the steepness stays below 0.13
    stokes = [byname[n] for n in CHAIN[0][1]]
    end_first, end_last = text_doubles["-0.01"], text_doubles["0.1355"]
    assert stokes[0]["form"] == "desing" and stokes[0]["a0"] == 0.0 and stokes[0]["a1"] == end_first, "s to -0.01"
    assert last_stokes["a1"] == end_last and all(max(r["a0"], r["a1"]) <= end_last for r in stokes[1:]), "<= 0.1355"
    for r in stokes[1:]:
        assert r["form"] == "orig" and r["N"] == r["M"], "the truncation omits only modes above N = M"
        # with 1e-16 for the difference of the double 0.1355 from the decimal, so that the height differs from the
        # decimal 0.1355 by less than 1e-12 at the end
        assert 2 * arb(r["r"]) / (r["N"] + 1) + arb("1e-16") < arb("1e-12"), "the text says: 2 r_-/(N+1) < 1e-12"
        assert (arb(max(r["a0"], r["a1"])) + 2 * arb(r["r"]) / (r["N"] + 1)) * 3 / arb.pi() < arb("0.13"), "steepness"
    assert sub["inputs"][f"{SEGDIR}/{CHAIN[0][1][-1]}.json"] == nk.sha256(path(SEGDIR, CHAIN[0][1][-1] + ".json"))
    for stage in SUB:
        name = f"{stage}_00"
        d = sd if stage != "p3" else path(SEGDIR)
        with open(os.path.join(d, name + ".json")) as f:
            r = json.load(f)
        assert r["proved"] and r["input_sha256"] == nk.sha256(os.path.join(d, name + ".npz"))
        assert r["input_sha256"] == sub["points"][stage]["input_sha256"] and r["r"] == sub["points"][stage]["r"]
        assert json.dumps(r["code_sha256"], sort_keys=True) in codes, f"{name}: proved with other programs"
        if stage != "p3":                          # p3_00 is a segment of the chain, recorded above
            note_build(r, "data/sub/" + name)
        assert r["form"] == "desing" and r["a0"] == 0.0 and r["a1"] == 1.0 and r["N"] == 2400
        assert r["stage"] == stage and all(f"{d_}/{name}.{e}" in sub["inputs"] for e in ("npz", "json")
                                           for d_ in ["data/sub" if stage != "p3" else SEGDIR]), name
        check_properties(name, stage, r["form"], r)
        assert sub["points"][stage]["r_unique"] == r["r_unique"], f"{stage}: not the radius of the proof"
        if stage != "p3":
            t = stests[name]
            assert t["sha256"] == nk.sha256(t["data"] if os.path.isabs(t["data"]) else path(t["data"]))
            assert max(t["tail"] / r["eps"], t["dist"] / r["r"]) <= 1, name
            m[f"submin{SUBNAME[stage]}"] = str(math.ceil(minutes(name, sd)))
            m[f"subr{SUBNAME[stage]}"] = up(r["r"])
            m[f"subru{SUBNAME[stage]}"] = down(r["r_unique"])
    subres = [json.load(open(os.path.join(sd, f"{st}_00.json"))) for st in SUB if st != "p3"]
    m["subbmax"] = up(max(r["b"] for r in subres))
    m["subhmax"] = up(max(r["h"] for r in subres))
    m["subtailratiomax"] = up(max(stests[f"{st}_00"]["tail"] / r["eps"] for st, r in zip(["s6", "s2"], subres)))
    m["subdistratiomax"] = up(max(stests[f"{st}_00"]["dist"] / r["r"] for st, r in zip(["s6", "s2"], subres)))
    rows = []
    for stage in SUB:
        j = sub["points"][stage]
        q = Decimal(1).scaleb(-11)
        clo = Decimal(j["c_lo"]).quantize(q, rounding=ROUND_FLOOR)
        chi = Decimal(j["c_hi"]).quantize(q, rounding=ROUND_CEILING)
        q = Decimal(1).scaleb(-9)
        slo = Decimal(j["steepness_lo"]).quantize(q, rounding=ROUND_FLOOR)
        shi = Decimal(j["steepness_hi"]).quantize(q, rounding=ROUND_CEILING)
        rows.append(f"{SUBPOINT[stage]} & {SUBCLASS[stage]} & $[{clo}, {chi}]$ & $[{slo}, {shi}]$ & "
                    f"${midpoint_tex(j['t_lo'], j['t_hi'])}$ \\\\")
        lo6 = Decimal(j["steepness_lo"]).quantize(Decimal("1e-6"), rounding=ROUND_FLOOR)
        hi6 = Decimal(j["steepness_hi"]).quantize(Decimal("1e-6"), rounding=ROUND_FLOOR)
        assert lo6 == hi6, "six decimals of the steepness are not determined"
        m[f"steep{SUBNAME[stage]}"] = str(lo6)
    assert m["steepStwo"] == "0.128903", "the text compares S2 with 0.128903"
    # S2 is the first period doubling of "Turning points and instability of Stokes waves" (its Theorem 6 and the
    # first row of its table of period doublings).  There the Stokes wave has the period 2 pi, so that the
    # steepness is the same and the speed is 6^(1/2) times the speed here
    first_steep, first_speed = "0.12890309735034", "1.084140128566"
    j = sub["points"]["s2"]
    assert Decimal(j["steepness_lo"]) <= Decimal(first_steep) <= Decimal(j["steepness_hi"]), "S2: the steepness"
    assert (Decimal(lower(arb(j["c_lo"]) * arb(6).sqrt())) <= Decimal(first_speed)
            <= Decimal(upper(arb(j["c_hi"]) * arb(6).sqrt()))), "S2: the speed"
    m["firstStwosteep"], m["firstStwospeed"] = first_steep, first_speed
    m["stokesendsteep"] = str(Decimal(lower(arb(last_stokes["a1"]) * 3 / arb.pi())).quantize(
        Decimal("1e-4"), rounding=ROUND_FLOOR))
    with open(os.path.join(OUT, "table_sub.tex"), "w") as f:
        f.write("\\small\\setlength{\\tabcolsep}{4pt}\n\\begin{tabular}{@{}lllll@{}}\n\\toprule\n"
                "Point & $\\cR$ & Speed $c$ & Steepness & $t_*$ \\\\\n"
                "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

    # the build of the proofs: every result of the paper was computed with the same compiled matrix product
    # (source, compiler, options) and the same versions of the interpreter and of the libraries
    assert len(BUILDS) == 58, f"the text says: 58 proofs, not {len(BUILDS)}"
    npoints = sum(name.startswith("data/proof/") for name in BUILDS)
    ndepths = sum(name.startswith("data/depth/") for name in BUILDS)
    assert (npoints, ndepths) == (2, 3), "the text says: 53 segments, three proofs at single depths and two points"
    m["nsegproofs"] = str(len(BUILDS) - npoints - ndepths)
    keys = ("source_sha256", "compiler", "flags", "python", "numpy", "python_flint", "flint", "machine", "threads",
            "optimize", "system")
    kinds = {tuple(b[k] for k in keys) for b in BUILDS.values()}
    assert len(kinds) == 1, f"the proofs were run with different builds: {kinds}"
    b = next(iter(BUILDS.values()))
    assert b["optimize"] == 0, "the proofs were run with python -O"
    cc = re.fullmatch(r"Apple clang version ([0-9.]+) \(clang-[0-9.]+\)", b["compiler"])
    assert cc and b["flags"] == "-O3 -std=c99 -fno-fast-math -ffp-contract=on -shared -fPIC", "the text names them"
    m["ccversion"], m["pyversion"], m["npversion"] = cc.group(1), b["python"], b["numpy"]
    m["pyflintversion"], m["flintversion"], m["kthreads"] = b["python_flint"], b["flint"], str(b["threads"])
    m["nproofs"] = str(len(BUILDS))
    # memory of the runs, from the files of /usr/bin/time -l (bytes)
    rss, foot = [], []
    for d in ("seg", "hseg", "dseg", "bdepth", "sub", "depth", "proof"):
        for f_ in sorted(os.listdir(path("data", d))):
            if f_.endswith(".time"):
                with open(path("data", d, f_)) as fh:
                    txt = fh.read()
                rss.append(int(re.search(r"(\d+)\s+maximum resident set size", txt).group(1)))
                foot.append(int(re.search(r"(\d+)\s+peak memory footprint", txt).group(1)))
    assert len(rss) == 58, "one file of times per proof"
    m["maxrss"] = up(max(rss) / 2 ** 30, 2)
    m["maxfootprint"] = up(max(foot) / 2 ** 30, 3)

    with open(os.path.join(OUT, "results.tex"), "w") as f:
        f.write("% generated by make_tables.py; do not edit\n" + macros(m))
    for k, v in m.items():
        print(f"{k:16s} {v}")


if __name__ == "__main__":
    main()
