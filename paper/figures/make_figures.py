"""Figures of the paper: figures/chain.pdf and figures/waves.pdf.

Reads the data of the segments of the chain (data/seg/*.npz, the centers zbar(t) of the proofs), the two points of
Theorem 1 (data/proof/p6a_i6.npz, data/proof/p6a_i20.npz) and the floating-point continuation of the nonsymmetric
branch (data/num/p6a_N1200.npz, experiments/follow_p6a.py).

    python paper/figures/make_figures.py
"""
import os
import sys

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from nsw import numerics as nm  # noqa: E402
from nsw.cheb import eval_float  # noqa: E402
from nsw.verify_chain import CHAIN, SEGDIR  # noqa: E402

# categorical slots 1-4 of the reference palette, one per branch, in the order of the chain
COLOR = {"stokes": "#2a78d6", "p3": "#eb6834", "p36": "#1baf7a", "p6b": "#eda100"}
INK, MUTED = "#0b0b0b", "#52514e"
C0 = 0.4425                                     # reference speed of the panels near the bifurcation points
# position of the direct label of a new branch: fraction along its samples, offset in points, alignment
LABEL = {"p3": (0.45, (4, 4), "left", "bottom"), "p36": (0.55, (-4, 4), "right", "bottom"),
         "p6b": (0.3, (5, 2), "left", "bottom")}
NAME = {"stokes": "Stokes", "p3": "P-3", "p36": "P-6", "p6b": "P-6a"}
plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8.5, "axes.titlesize": 8.5,
    "axes.labelsize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.linewidth": 0.5,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5, "axes.edgecolor": MUTED, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.labelcolor": INK, "lines.linewidth": 1.4, "axes.spines.top": False,
    "axes.spines.right": False, "pdf.fonttype": 42,
})


def r_norm(x, stage):
    """Y-norm of the part of w in the complement R of the stage (the order parameter of its bifurcation)."""
    N = nm.nmodes(x)
    k = np.arange(1, N + 1)
    a, b = x[1:N + 1], x[N + 1:]
    if stage == "p3":
        return np.abs(a[(k % 6 == 2) | (k % 6 == 4)]).sum()
    if stage == "p36":
        return np.abs(a[k % 2 == 1]).sum()
    if stage == "p6b":
        return np.abs(b).sum()
    raise ValueError(stage)


def value(x, u):
    N = nm.nmodes(x)
    k = np.arange(1, N + 1)
    return x[0] + np.cos(np.outer(u, k)) @ x[1:N + 1] + np.sin(np.outer(u, k)) @ x[N + 1:]


def samples(name, n=41):
    """(c, w) at n parameters of the segment, w = p + s r for the desingularized system."""
    d = np.load(os.path.join(ROOT, SEGDIR, name + ".npz"))
    a0, a1 = float(d["a0"]), float(d["a1"])
    out = []
    for t in np.cos(np.linspace(np.pi, 0, n)):
        p = eval_float(d["P"], t)
        lam = float(eval_float(d["LAM"][:, None], t)[0])
        w = p + ((a0 + a1) / 2 + (a1 - a0) / 2 * t) * eval_float(d["R"], t) if str(d["form"]) == "desing" else p
        out.append((np.sqrt(lam), w))
    return out


def stage_samples(stage, n=41):
    names = dict(CHAIN)[stage]
    return [s for name in names for s in samples(name, n)]


def bif_point(stage):
    """(c, w) of the bifurcation point that starts the stage: s = 0 of its first segment."""
    return samples(dict(CHAIN)[stage][0], n=2)[0]


def chain_figure(out):
    fig, axes = plt.subplots(2, 2, figsize=(6.1, 4.3))
    st = stage_samples("stokes")
    c = np.array([s[0] for s in st])
    h = np.array([value(w, np.array([np.pi / 6]))[0] - value(w, np.array([0.0]))[0] for _, w in st])
    ax = axes[0, 0]
    ax.plot(np.r_[1 / np.sqrt(6), c], np.r_[0, h], color=COLOR["stokes"])
    cp, wp = bif_point("p3")
    hp = value(wp, np.array([np.pi / 6]))[0] - value(wp, np.array([0.0]))[0]
    ax.plot([1 / np.sqrt(6)], [0], "o", ms=3.5, color=INK)
    ax.plot([cp], [hp], "o", ms=3.5, color=INK)
    ax.annotate("$P_3$", (cp, hp), xytext=(0, -7), textcoords="offset points", ha="center", va="top")
    ax.annotate("flat surface", (1 / np.sqrt(6), 0), xytext=(6, 2), textcoords="offset points", va="bottom")
    ax.text(0.427, 0.088, "Stokes waves", color=INK, ha="left", va="top")
    ax.set_xlabel("speed $c$")
    ax.set_ylabel(r"height $w(\pi/6)-w(0)$")
    ax.set_title("(a) Stokes waves of period $\\pi/3$", loc="left")

    panels = [(axes[0, 1], "p3", "stokes", "(b) period tripling at $P_3$"),
              (axes[1, 0], "p36", "p3", "(c) period doubling at $P_{3{,}6}$"),
              (axes[1, 1], "p6b", "p36", "(d) symmetry breaking at $P_{6b}$")]
    X = lambda c: (np.asarray(c) - C0) * 1e5            # noqa: E731
    Y = lambda y: np.asarray(y) * 1e3                   # noqa: E731
    for ax, new, old, title in panels:
        co = np.array([s[0] for s in stage_samples(old, n=201)])
        cn_w = stage_samples(new)
        cn = np.array([s[0] for s in cn_w])
        yn = np.array([r_norm(w, new) for _, w in cn_w])
        cb, _ = bif_point(new)
        lo, hi = min(cn.min(), cb) - 4e-6, max(cn.max(), cb) + 4e-6
        if new == "p6b":
            lo = cn.min() - 8e-6
        ax.plot(X(co), np.zeros(len(co)), color=COLOR[old], solid_capstyle="butt")
        ax.plot(X(cn), Y(yn), color=COLOR[new])
        ax.plot(X([cb]), [0], "o", ms=3.5, color=INK)
        lab = {"p3": "$P_3$", "p36": "$P_{3{,}6}$", "p6b": "$P_{6b}$"}[new]
        ax.annotate(lab, (X(cb), 0), xytext=(0, -6), textcoords="offset points", ha="center", va="top")
        if new == "p6b":                   # the numerical continuation and the wave w_1
            d = np.load(os.path.join(ROOT, "data", "num", "p6a_N1200.npz"))
            cc = np.sqrt(d["lam"])
            yy = np.array([r_norm(x, "p6b") for x in d["X"]])
            keep = (cc > lo - 2e-6) & (cc < cn.min() + 1e-6)
            ax.plot(X(cc[keep]), Y(yy[keep]), color=COLOR[new], lw=1.0, dashes=(3, 2))
            w1 = np.load(os.path.join(ROOT, "data", "proof", "p6a_i6.npz"))
            c1, y1 = np.sqrt(float(w1["lam"])), r_norm(w1["x"].astype(float), "p6b")
            ax.plot(X([c1]), Y([y1]), "o", ms=4.5, mfc="white", mec=INK, mew=0.8, zorder=3)
            ax.annotate("$w_1$", (X(c1), Y(y1)), xytext=(0, -7), textcoords="offset points", ha="center",
                        va="top")
        nxt = {"p3": "p36", "p36": "p6b"}.get(new)
        if nxt:                            # the next bifurcation point, on the new branch
            cq, wq = bif_point(nxt)
            ax.plot(X([cq]), Y([r_norm(wq, new)]), "o", ms=3.5, color=INK, zorder=3)
            lab = {"p36": "$P_{3{,}6}$", "p6b": "$P_{6b}$"}[nxt]
            ax.annotate(lab, (X(cq), Y(r_norm(wq, new))), xytext=(0, 6), textcoords="offset points",
                        ha="center", va="bottom")
        ax.set_xlim(X(lo), X(hi))
        ymax = Y(yn.max()) * 1.25
        ax.set_ylim(-0.2 * ymax, ymax)
        ax.set_xlabel(r"$10^{5}\,(c-%s)$" % C0)
        ax.set_ylabel(r"$10^{3}\,\Vert w_{\mathcal{R}}\Vert_Y$")
        ax.set_title(title, loc="left")
        # direct labels of the two branches
        fx, (ox, oy), ha, va = LABEL[new]
        i = int(fx * (len(cn) - 1))
        ax.annotate(NAME[new], (X(cn[i]), Y(yn[i])), xytext=(ox, oy), textcoords="offset points", ha=ha, va=va,
                    color=INK)
        left = cb - lo > hi - cb
        ax.annotate(NAME[old], (X(lo if left else hi), 0), xytext=(3 if left else -3, 3),
                    textcoords="offset points", ha="left" if left else "right", va="bottom", color=INK)
    fig.tight_layout(pad=0.4, h_pad=0.9, w_pad=1.2)
    fig.savefig(out)
    plt.close(fig)


def surface(x, n=1 << 15):
    """The surface (x(u), y(u)) = (u + Hw(u), w(u)) on a grid of u in [-pi, pi)."""
    u = -np.pi + 2 * np.pi * np.arange(n) / n
    N = nm.nmodes(x)
    hx = np.r_[0.0, -x[N + 1:], x[1:N + 1]]
    w = nm.to_grid(x, n)
    Hw = nm.to_grid(hx, n)
    shift = n // 2                                   # the grid of to_grid starts at u = 0
    return u, u + np.roll(Hw, shift), np.roll(w, shift)


def crests_from_left(x):
    """Abscissas and elevations of the six crests, ordered from x = -pi (u in [-pi, pi))."""
    N = nm.nmodes(x)
    hx = np.r_[0.0, -x[N + 1:], x[1:N + 1]]
    out = []
    for uc, yc in nm.crest_heights(x, 6):
        uc = (uc + np.pi) % (2 * np.pi) - np.pi
        out.append((uc + value(hx, np.array([uc]))[0], yc))
    return sorted(out)


def waves_figure(out):
    w2 = np.load(os.path.join(ROOT, "data", "proof", "p6a_i20.npz"))["x"].astype(float)
    w1 = np.load(os.path.join(ROOT, "data", "proof", "p6a_i6.npz"))["x"].astype(float)
    fig, axes = plt.subplots(1, 2, figsize=(6.1, 2.15), gridspec_kw=dict(width_ratios=[1.55, 1]))
    ax = axes[0]
    u, X, Y = surface(w2)
    ax.plot(X, Y, color=COLOR["p6b"])
    for j, (xc, yc) in enumerate(crests_from_left(w2)):
        ax.annotate(str(j + 1), (xc, yc), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                    fontsize=7.5)
    ax.set_xlim(-np.pi, np.pi)
    ax.set_xticks([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi], [r"$-\pi$", r"$-\pi/2$", "0", r"$\pi/2$", r"$\pi$"])
    ax.set_ylim(Y.min() - 0.01, Y.max() + 0.035)
    ax.set_xlabel("$x$")
    ax.set_ylabel("$y$")
    ax.set_title("(a) the surface of $w_2$", loc="left")
    ax = axes[1]
    for x, lab, mfc in [(w2, "$w_2$", COLOR["p6b"]), (w1, "$w_1$", "white")]:
        e = np.array([yc for _, yc in crests_from_left(x)])
        ax.plot(np.arange(1, 7), 1e3 * (e - e.mean()), "o", ms=4.5, mfc=mfc, mec=COLOR["p6b"], mew=1.0, label=lab,
                ls="none")
    ax.axhline(0, color=MUTED, lw=0.4)
    ax.set_xticks(range(1, 7))
    ax.set_xlim(0.5, 6.5)
    ax.set_xlabel("crest")
    ax.set_ylabel(r"$10^{3}\,$(elevation $-$ mean)")
    ax.set_title("(b) the crest elevations", loc="left")
    ax.legend(frameon=False, loc="upper left", handletextpad=0.2, borderaxespad=0.2, ncol=2)
    ymin, ymax = ax.get_ylim()
    ax.set_ylim(ymin, ymax + 0.35 * (ymax - ymin))
    fig.tight_layout(pad=0.4, w_pad=1.5)
    fig.savefig(out)
    plt.close(fig)


if __name__ == "__main__":
    chain_figure(os.path.join(HERE, "chain.pdf"))
    waves_figure(os.path.join(HERE, "waves.pdf"))
