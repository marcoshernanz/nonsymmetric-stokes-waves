# A second proof of Theorem 1 for the first wave (j = 1)

This proof was written from the paper (the statement of Theorem 1 and the description of the method) and from the
coefficients of the approximate solution in `input/w1.txt` alone, without access to the programs in `nsw/`, and it
shares no code with them. The certified part is Arb ball arithmetic (python-flint 0.9.0) throughout. It covers
Theorem 1 for the first wave only: not the second wave, the chain of bifurcations or finite depth. "The paper"
below is the paper of this repository; its lemmas are cited by their numbers there.

## (a) The statement proved

Notation of the paper. Y and X are the spaces of real f = a₀ + Σ_{k≥1}(a_k cos ku + b_k sin ku) with ‖f‖_Y = |a₀| + Σ(|a_k|+|b_k|) and ‖f‖_X = |a₀| + Σ k(|a_k|+|b_k|). F(w,λ) = λ|D|w − w − w|D|w − ½|D|(w²). λ₁ is the double `0x1.910d26a2c8c3cp-3`, nearest to 0.19582586464193408, with √λ₁ = 0.442522162882192915…. w̄₁ is the trigonometric polynomial of degree M = 3000 with the double coefficients of `w1.txt`; b₆(w̄₁) = 0 and a₆(w̄₁) = −0.0494898….

**Theorem A.** There is w₁ ∈ X with F(w₁, λ₁) = 0 and b₆(w₁) = 0 such that:

1. 1.926310·10⁻¹¹ ≤ ‖w₁ − w̄₁‖_X ≤ 1.926322·10⁻¹¹, in particular < 2·10⁻¹¹ = r₁.
2. λ₁ − 2w₁ ≥ 0.021648 and 1 + |D|w₁ ≥ 0.79875 on the whole circle.
3. w₁ is not even about any point u₀. An axis would have to be one of the twelve points mπ/6 (mod 2π), and for each there is k ∈ {4,5} with |Im(ŵ_k e^{iku₀})| ≥ 3.808·10⁻⁵ (table in §9), where evenness would give 0.
4. a₁(w₁) ≠ 0 (|a₁(w₁)| ≥ 4.4416·10⁻⁵), so the minimal period is 2π. w₁ is the only w ∈ X with F(w,λ₁) = 0, b₆(w) = 0 and ‖w − w̄₁‖_X < 5.128·10⁻⁸.

Constants of the argument. The primary configuration is N = 1500, M_g = 2000; the other two columns are complete independent repetitions. All entries are rigorous upper bounds unless marked ≥.

| quantity | N=1500, M_g=2000 | N=1000, M_g=1500 | N=2000, M_g=2000 |
|---|---|---|---|
| ‖g q̄ − 1‖_Y | 5.546·10⁻⁸ | 3.550·10⁻⁶ | 5.546·10⁻⁸ |
| ‖g(1+\|D\|w̄)‖_Y, ‖g w̄′‖_Y, ‖g‖_Y | 160.399, 60.187, 51.3883 | 160.399, 60.187, 51.3882 | as N=1500 |
| ε (tail) | 0.146959 | 0.220370 | 0.110238 |
| ω = ‖I − B W₁₁‖ | 1.545·10⁻⁷ | 7.088·10⁻⁸ | 4.055·10⁻⁸ |
| ‖B‖ | 232670.0 | 232484.8 | 232673.6 |
| n₂₁ = ‖W₂₁‖ | 0.070866 | 0.106477 | 0.053105 |
| ‖B W₁₂‖ | 0.033038 | 0.089484 | 0.024542 |
| σ = ε + n₂₁e₁₂ | 0.149301 | 0.229898 | 0.111541 |
| κ ≥ ‖W⁻¹‖ | 252692.3 | 267505.3 | 246922.1 |
| γ = 3‖g‖_Y | 154.1647 | 154.1645 | 154.1647 |
| K = κγ | 3.89563·10⁷ | 4.12398·10⁷ | 3.80667·10⁷ |
| **centre w̄₁ (δ = 0):** ϑ | 2.16952·10⁻¹¹ | 2.46016·10⁻¹¹ | 2.08075·10⁻¹¹ |
| h = Kϑ | 8.452·10⁻⁴ | 1.0146·10⁻³ | 7.921·10⁻⁴ |
| r₋ | 2.17043·10⁻¹¹ | 2.46141·10⁻¹¹ | 2.08158·10⁻¹¹ |
| r₊ ≥ | 5.13179·10⁻⁸ | 4.84722·10⁻⁸ | 5.25186·10⁻⁸ |
| **centre w̄₁ + d:** δ = ‖d‖_X | 1.9263159389·10⁻¹¹ | same | same |
| ϑ | 5.1253·10⁻¹⁷ | 5.9710·10⁻¹⁷ | 4.8671·10⁻¹⁷ |
| Kδ | 7.5042·10⁻⁴ | 7.9441·10⁻⁴ | 7.3329·10⁻⁴ |
| r₋ | 5.1291·10⁻¹⁷ | 5.9757·10⁻¹⁷ | 4.8706·10⁻¹⁷ |
| r₊ ≥ | 5.13011·10⁻⁸ | 4.84583·10⁻⁸ | 5.25009·10⁻⁸ |
| ‖w₁ − w̄₁‖_X ∈ | [1.926310, 1.926322]·10⁻¹¹ | [1.926309, 1.926322]·10⁻¹¹ | [1.926311, 1.926321]·10⁻¹¹ |
| uniqueness radius about w̄₁ ≥ | 5.12819·10⁻⁸ | 4.84390·10⁻⁸ | 5.24816·10⁻⁸ |
| λ₁ − 2w̄₁ ≥, 1+\|D\|w̄₁ ≥ | 0.0216485, 0.798755 | same | same |
| asymmetry margin | 3.80818·10⁻⁵ | same | same |

Margins in the primary configuration:
- ω ≤ 1.5·10⁻⁷ against 1, and σ ≤ 0.149 against 1.
- The Newton–Kantorovich quantities are of order 10⁻³ against 1.
- λ₁ − 2w̄₁ ≥ 0.0216 against the needed 2R = 3.9·10⁻¹¹.
- 1 + |D|w̄₁ ≥ 0.7987 against R = 1.93·10⁻¹¹.
- |a₆(w̄₁)| = 0.0495 against R/6, and |a₁(w̄₁)| = 4.44·10⁻⁵ against R.
- The asymmetry witnesses are ≥ 3.8·10⁻⁵ against R/(2k) ≤ 2.5·10⁻¹².

The three configurations prove the same w₁, because each solution lies in the uniqueness ball of the others.

## (b) The mathematical argument

### 1. Elementary facts

Basis functions are 1, cos ku, sin ku (k ≥ 1). The frequency of a basis function h is j(h) and its weight is ω(h) = max(j(h),1) = ‖h‖_X; ‖h‖_Y = 1. Both norms are weighted ℓ¹ norms of the coefficients. So ‖T‖ = sup_h ‖Th‖/‖h‖ over basis functions for a bounded operator, and an estimate proved for basis functions extends by absolute convergence.

- **(E1)** sup|f| ≤ ‖f‖_Y ≤ ‖f‖_X and ‖fh‖_Y ≤ ‖f‖_Y‖h‖_Y. A product of basis functions of frequencies j, l is ½(±e ± e′) with e, e′ basis functions of frequencies |j−l| and j+l, or zero: cos·cos = ½cos(j−l) + ½cos(j+l), sin·sin = ½cos(j−l) − ½cos(j+l), sin(j)cos(l) = ½sin(j+l) + ½sin(j−l).
- **(E2)** ‖|D|f‖_Y ≤ ‖f‖_X and ‖f′‖_Y ≤ ‖f‖_X; X ⊂ C¹.
- **(E3)** Λ, the multiplier max(|k|,1), is an isometry of X onto Y.
- **(E4)** For k, k′ ∈ X, ‖|D|(kk′)‖_Y ≤ ‖k‖_X‖k′‖_X. For basis functions, ‖|D|(hh′)‖_Y ≤ ½(|j−l| + j + l) = max(j,l) ≤ ω(h)ω(h′).

Hence F(·,λ): X → Y, and F(w+k,λ) = F(w,λ) + L_w k + ½Q[k,k] exactly, with L_w k = λ|D|k − k − k|D|w − w|D|k − |D|(wk) and Q[k,k′] = −k|D|k′ − k′|D|k − |D|(kk′).

- **(E5)** ‖Q[k,k′]‖_Y ≤ 3‖k‖_X‖k′‖_X. For basis functions |D|h = j(h)h, so Q[h,h′] = −(j+l)hh′ − |D|(hh′) and ‖Q[h,h′]‖_Y ≤ j + l + max(j,l). If j,l ≥ 1 this is ≤ 3max(j,l) ≤ 3jl; if j = 0 it is 2l ≤ 3ω(h)ω(h′); if j = l = 0 it is 0. The paper uses 4; the value 3 is attained at h = h′ = cos u.

### 2. The system and why β = 0

𝒳 = X × ℝ with ‖(k,β)‖ = ‖k‖_X + |β|, and 𝒴 = Y × ℝ. Let

G(w,β) = (F(w,λ₁) + β sin 6u, b₆(w)), DG(w,β)(k,β′) = (L_w k + β′ sin 6u, b₆(k)), D²G[(k,β₁),(k′,β₂)] = (Q[k,k′], 0).

**Lemma B.** If w ∈ X, G(w,β) = 0 and a₆(w) ≠ 0, then β = 0 and F(w,λ₁) = 0.

*Proof.* Let ⟨f,h⟩ be the mean of fh; for f,h ∈ Y, ⟨f,h⟩ = Σ_k f̂_k conj(ĥ_k). For w ∈ X: w′ ∈ Y has coefficients ikŵ_k; v = w² ∈ C¹ with v′ = 2ww′ and Σ|k||v̂_k| < ∞ by (E4); k|ŵ_k| is bounded and summable.
- ⟨w,w′⟩ = mean of (w²)′/2 = 0.
- ⟨|D|w,w′⟩ = −iΣ k|k||ŵ_k|² = 0, since the terms k and −k cancel.
- ⟨w|D|w,w′⟩ = ½⟨|D|w,v′⟩ = −(i/2)Σ k|k| ŵ_k conj(v̂_k), and ½⟨|D|v,w′⟩ = −(i/2)Σ k|k| v̂_k conj(ŵ_k). Their sum is −iΣ k|k| Re(ŵ_k conj v̂_k) = 0, again by cancellation of k and −k.

All series converge absolutely. So ⟨F(w,λ),w′⟩ = 0 for every w ∈ X. Since w′ = Σ k(−a_k sin ku + b_k cos ku), ⟨sin 6u,w′⟩ = −3a₆(w). Hence 0 = ⟨F(w,λ₁) + β sin 6u, w′⟩ = −3βa₆(w). ∎

### 3. Newton–Kantorovich with the derivative frozen at another point

**Proposition NK.** Let G: 𝒳 → 𝒴 satisfy G(z+e) = G(z) + DG(z)e + ½Q[e,e] with Q bounded symmetric bilinear, A: 𝒴 → 𝒳 bounded and injective, z̄, z* ∈ 𝒳, and W = A DG(z̄) invertible with

‖W⁻¹‖ ≤ κ, ‖AQ[e,e′]‖ ≤ γ‖e‖‖e′‖, ‖W⁻¹AG(z*)‖ ≤ ϑ, ‖z* − z̄‖ ≤ δ.

Put K = κγ. If 0 < r₋ < r₊ satisfy

(i) ϑ + K(δr₋ + r₋²/2) ≤ r₋, (ii) K(δ + r₋) < 1, (iii) K(δ + (r₋+r₊)/2) ≤ 1,

then G has a zero z with ‖z − z*‖ ≤ r₋, and it is the only zero with ‖z − z*‖ < r₊.

*Proof.* With d = z* − z̄, DG(z*) = DG(z̄) + Q[d,·]. So T(e) := e − W⁻¹AG(z*+e) = −W⁻¹A(G(z*) + Q[d,e] + ½Q[e,e]). Zeros z*+e of G are exactly the fixed points of T, since W⁻¹ and A are injective. ‖T(e)‖ ≤ ϑ + K(δ‖e‖ + ‖e‖²/2), and T(e) − T(e′) = −W⁻¹A(Q[d,e−e′] + ½Q[e+e′,e−e′]) gives ‖T(e) − T(e′)‖ ≤ K(δ + (‖e‖+‖e′‖)/2)‖e−e′‖. By (i) T maps the closed r₋-ball into itself, and by (ii) it contracts there, so a fixed point e exists. If e′ is a fixed point with ‖e′‖ < r₊, then ‖e−e′‖ ≤ K(δ + (r₋+‖e′‖)/2)‖e−e′‖ with a factor < 1 by (iii), so e′ = e. ∎

For δ = 0 this is the usual statement, with r∓ = (1 ∓ √(1−2h))/K and h = Kϑ. The program takes r₋, r₊ from the roots of Kr²/2 − (1−Kδ)r + ϑ, moved inward by a relative 2⁻¹⁰⁰, and then checks (i), (ii), (iii) directly in ball arithmetic.

Consequences with z̄ = (w̄₁,0), z* = (w̄₁+d,0), δ = ‖d‖_X: δ − r₋ ≤ ‖z − z̄‖ ≤ δ + r₋, and z is the only zero in the open ball of radius r₊ − δ about z̄.

### 4. The preconditioner and the operator W

Let q̄ = λ₁ − 2w̄₁. Let g be the real trigonometric polynomial of degree M_g with the doubles of `work/g_Mg2000.npz`, a floating-point approximation of 1/q̄ about which nothing is assumed. A(f,y) = (Λ⁻¹(gf), y).

The program proves ‖gq̄ − 1‖_Y < 1. Then |g q̄ − 1| < 1 pointwise by (E1), so g has no zero and **A is injective**. By (E1), (E3), (E5), ‖AD²G[e,e′]‖ = ‖gQ[k,k′]‖_Y ≤ 3‖g‖_Y‖e‖‖e′‖, so **γ = 3‖g‖_Y**.

W = A DG(z̄): W(k,β′) = (Λ⁻¹(g(Lk + β′ sin 6u)), b₆(k)), with L = L_{w̄₁}.

**Lemma C (columns).** Let ŵ_m be the coefficient of e^{imu} in w̄₁, p = 1 + 2Σ_{m>0} mŵ_m e^{imu} (= 1 + |D|w̄₁ − iw̄₁′), and for j ≥ 0

K_j = −2Σ_{m<−j}(|m| − j)ŵ_m e^{imu} (K_j = 0 for j ≥ M).

Then L(e^{iju}) = (jq̄ − p + K_j)e^{iju}. Since L is real, gL cos(ju) = Re(T_j e^{iju}) and gL sin(ju) = Im(T_j e^{iju}), with T_j = g(jq̄ − p + K_j).

*Proof.* With k = e^{iju}: k|D|w̄₁ = Σ|m|ŵ_m e^{i(m+j)u}, w̄₁|D|k = jΣŵ_m e^{i(m+j)u}, |D|(w̄₁k) = Σ|m+j|ŵ_m e^{i(m+j)u}. So Le^{iju} = Σ_m c_m e^{i(m+j)u} with c_m = (λ₁j−1)δ_{m0} − (|m| + j + |m+j|)ŵ_m. If m+j ≥ 0 then |m| + j + |m+j| = 2j + (|m|+m); if m+j < 0 it equals 2|m| = 2j + (|m|+m) + 2(|m|−j). Finally Σ_m[(λ₁j−1)δ_{m0} − 2jŵ_m]e^{imu} = jq̄ − 1 and Σ_m(|m|+m)ŵ_m e^{imu} = p − 1. ∎

In the real basis: let x, y be the coefficients of e^{iku}, e^{−iku} (k ≥ 1) of T_j e^{iju}. Then Re(T_j e^{iju}) has a_k = Re x + Re y, b_k = Im y − Im x, and Im(T_j e^{iju}) has a_k = Im x + Im y, b_k = Re x − Re y. For k = 0, a₀ = Re x resp. Im x. This is `Cols.real_columns`.

### 5. The tail (a version of the paper's Lemma 7 that is valid for N < M)

Fix N ≥ 6. Let 𝒳_N = {(k,β): deg k ≤ N} and 𝒳_∞ = {(k,0): k has no modes ≤ N}; the norm is additive on 𝒳 = 𝒳_N ⊕ 𝒳_∞. Let ρ_J = Σ_{n>J}(n−J)(|a_n|+|b_n|) with the coefficients of w̄₁; it decreases in J.

**Lemma D.** For x ∈ 𝒳_∞, ‖(W−I)x‖ ≤ ε‖x‖ with

ε = ‖gq̄ − 1‖_Y + (‖g(1+|D|w̄₁)‖_Y + ‖gw̄₁′‖_Y + ‖g‖_Y ρ_{N+1})/(N+1).

*Proof.* Take x = (h,0), h = cos ju or sin ju with j > N; then b₆(h) = 0. With p = p_r − iw̄₁′ and p_r = 1+|D|w̄₁, Lemma C gives

gL cos ju = g[(jq̄ − p_r)cos ju − w̄₁′ sin ju + Re(K_j e^{iju})],
gL sin ju = g[(jq̄ − p_r)sin ju + w̄₁′ cos ju + Im(K_j e^{iju})].

Since 2ŵ_{−n} = a_n + ib_n, K_j e^{iju} = −Σ_{n>j}(n−j)(a_n + ib_n)e^{−i(n−j)u}. Its real and imaginary parts have Y-norm ≤ ρ_j ≤ ρ_{N+1}. As h = Λ⁻¹(jh), the function component of (W−I)(h,0) is Λ⁻¹ of j(gq̄−1)h − gp_r h ∓ gw̄₁′h̃ + g·(Re or Im of K_j e^{iju}), where h̃ is the other basis function of frequency j. By (E3), (E1) its X-norm is ≤ j‖gq̄−1‖_Y + ‖gp_r‖_Y + ‖gw̄₁′‖_Y + ‖g‖_Y ρ_{N+1} ≤ jε = ε‖h‖_X. ∎

‖Λ⁻¹f‖_X = ‖f‖_Y for every f, so the degree of g plays no role here.

### 6. The finite block and the inverse of W

Coordinates on 𝒳_N are c = (a₀, 1·a₁, …, N·a_N, 1·b₁, …, N·b_N, β) ∈ ℝⁿ, n = 2N+2. Then ‖(k,β)‖ = ‖c‖₁, operator norms are maximal absolute column sums, and the coordinates of Λ⁻¹f are the Y-coefficients of f.

Let W̃₁₁ be the matrix of the block W₁₁. Its column for the unit vector h/ω(h) holds the Y-coefficients of degree ≤ N of gLh divided by ω(h), and the last entry b₆(h)/ω(h), which is 1/6 for sin 6u and 0 otherwise. The β column holds the Y-coefficients of degree ≤ N of g sin 6u and a last entry 0.

Let B be any real n × n matrix; in the proof it is the doubles of `work/B_N1500_Mg2000.npy`. The program computes:
- ω ≥ ‖I − BW̃₁₁‖₁ and ‖B‖₁.
- n₂₁ ≥ ‖W₂₁‖: the maximum over the n unit vectors of Σ_{k>N}(|a_k|+|b_k|) of the full function column.
- e₁₂ᴮ ≥ ‖BW̃₁₂‖: the maximum over j > N, h ∈ {cos ju, sin ju}, of ‖B·(coordinates of the 𝒳_N-part of W(h,0))‖₁/j. Only N < j ≤ N+M+M_g contribute. For larger j, K_j = 0 and T_j e^{iju} has only frequencies ≥ j − M − M_g > N.

**Lemma E.** Let ω < 1, b = ‖B‖₁/(1−ω), e₁₂ = e₁₂ᴮ/(1−ω), σ = ε + n₂₁e₁₂. If σ < 1, W is bijective and

‖W⁻¹‖ ≤ κ := max( b(1 + (1+e₁₂)n₂₁/(1−σ)), (1+e₁₂)/(1−σ) ).

For v = v₁ + v₂: ‖W⁻¹v‖ ≤ t₁ + (1+e₁₂)(‖v₂‖ + t₂₁)/(1−σ), with t₁ = ‖Bv₁‖₁/(1−ω) and t₂₁ = ‖W₂₁(Bv₁)‖ + n₂₁ ω/(1−ω) ‖Bv₁‖₁.

*Proof.* C = BW̃₁₁ has ‖I−C‖ ≤ ω < 1, so C is invertible with ‖C⁻¹‖ ≤ 1/(1−ω) and ‖C⁻¹−I‖ ≤ ω/(1−ω). Square factors of an invertible product are invertible, so W₁₁⁻¹ = C⁻¹B. Thus:
- ‖W₁₁⁻¹‖ ≤ b and ‖W₁₁⁻¹W₁₂‖ = ‖C⁻¹(BW₁₂)‖ ≤ e₁₂.
- ‖W₁₁⁻¹v₁‖ ≤ t₁.
- ‖W₂₁W₁₁⁻¹v₁‖ ≤ t₂₁, by C⁻¹ = I + (C⁻¹−I); it is also ≤ n₂₁b‖v₁‖.

Let S = W₂₂ − W₂₁W₁₁⁻¹W₁₂ on 𝒳_∞. For x₂ ∈ 𝒳_∞, (W₂₂−I)x₂ is the 𝒳_∞-part of (W−I)x₂, so by Lemma D ‖(S−I)x₂‖ ≤ (ε + n₂₁e₁₂)‖x₂‖ = σ‖x₂‖. Hence S is invertible with ‖S⁻¹‖ ≤ 1/(1−σ).

Given v, put x₂ = S⁻¹(v₂ − W₂₁W₁₁⁻¹v₁) and x₁ = W₁₁⁻¹(v₁ − W₁₂x₂). Then W₁₁x₁ + W₁₂x₂ = v₁ and W₂₁x₁ + W₂₂x₂ = W₂₁W₁₁⁻¹v₁ + Sx₂ = v₂, so W is onto. If Wx = 0 then x₁ = −W₁₁⁻¹W₁₂x₂ and Sx₂ = 0, so x = 0. The bounds follow from ‖x₂‖ ≤ (‖v₂‖ + ‖W₂₁W₁₁⁻¹v₁‖)/(1−σ) and ‖x₁‖ ≤ ‖W₁₁⁻¹v₁‖ + e₁₂‖x₂‖. ∎

This differs from the paper's Lemma 6, which needs ε·max(1,‖W₂₁W₁₁⁻¹‖) < 1. Here ‖W₂₁B‖ is large (about 160 at N = 1000 in floating point), while ‖W₂₁‖ and ‖BW₁₂‖ are small. The product n₂₁e₁₂ ≤ 0.01 is what makes a block of N = 1000 or 1500 sufficient, and the product W₂₁B is never needed.

### 7. Existence, enclosure of the distance, uniqueness

**Linear constants (N = 1500, M_g = 2000).** ‖gq̄−1‖_Y ≤ 5.546·10⁻⁸ < 1, ε ≤ 0.146959, ω ≤ 1.545·10⁻⁷, ‖B‖₁ ≤ 232670.0, n₂₁ ≤ 0.070866, e₁₂ᴮ ≤ 0.033038. Hence b ≤ 232670.04, σ ≤ 0.149301 < 1, κ ≤ 252692.3, γ ≤ 154.1647, K ≤ 3.89563·10⁷.

**Step 1 (centre w̄₁).** v = AG(z̄) = (Λ⁻¹(gF(w̄₁,λ₁)), 0).
- ‖F(w̄₁,λ₁)‖_Y ≤ 3.4116·10⁻¹³, of which 3.18·10⁻¹³ is in the modes above 3000.
- ‖v₁‖ ≤ 1.180·10⁻¹³, ‖v₂‖ ≤ 1.4385·10⁻¹¹, ‖Bv₁‖ ≤ 4.2274·10⁻¹², ‖W₂₁Bv₁‖ ≤ 5.72·10⁻¹⁶.
- So ϑ ≤ 2.16952·10⁻¹¹ and h ≤ 8.452·10⁻⁴.

Proposition NK with δ = 0 holds with r₋ = 2.17043·10⁻¹¹ and r₊ = 5.13179·10⁻⁸. This already proves existence, with radius 2.1705·10⁻¹¹, and uniqueness.

**Step 2 (better centre, same W).** Let d be the trigonometric polynomial of degree 4500 with the doubles of `work/d_refined_Ms4500.txt` (b₆(d) = 0), and z* = (w̄₁+d, 0).
- δ = ‖d‖_X = 1.92631593887·10⁻¹¹ (enclosed to 16 digits).
- ‖F(w̄₁+d,λ₁)‖_Y ≤ 2.081·10⁻¹⁸, ‖v₁‖ ≤ 1.79·10⁻²⁸, ‖v₂‖ ≤ 4.2206·10⁻¹⁷, ‖Bv₁‖ ≤ 1.70·10⁻²⁸.
- So ϑ ≤ 5.1253·10⁻¹⁷ and Kδ ≤ 7.5042·10⁻⁴.

(i)–(iii) hold with r₋ = 5.1291·10⁻¹⁷ and r₊ = 5.13011·10⁻⁸. So there is a zero z = (w₁,β) with ‖z − z*‖ ≤ 5.13·10⁻¹⁷, hence

1.926310·10⁻¹¹ ≤ δ − r₋ ≤ ‖w₁ − w̄₁‖_X + |β| ≤ δ + r₋ ≤ 1.926322·10⁻¹¹,

and z is the only zero of G in the open ball of radius r₊ − δ ≥ 5.12819·10⁻⁸ about z̄.

**β = 0.** |a₆(w₁) − a₆(w̄₁)| ≤ ‖w₁−w̄₁‖_X/6 and |a₆(w̄₁)| = 0.04948…, so |a₆(w₁)| ≥ 0.049489867 > 0. Lemma B gives β = 0 and F(w₁,λ₁) = 0; the second component gives b₆(w₁) = 0. Put R = 1.926322·10⁻¹¹ ≥ ‖w₁−w̄₁‖_X.

**Uniqueness.** If F(w,λ₁) = 0, b₆(w) = 0 and ‖w − w̄₁‖_X < 5.12819·10⁻⁸, then (w,0) is a zero of G in that ball, so w = w₁.

### 8. Regularity

For a trigonometric polynomial f and the grid u_l = 2πl/G, every u is within π/G of a grid point, so min f ≥ min_l f(u_l) − (π/G)‖f′‖_Y. With G = 2¹⁵:
- f = λ₁ − 2w̄₁: grid minimum ≥ 0.02207938; ‖f′‖_Y = 2Σk(|a_k|+|b_k|); (π/G)‖f′‖_Y ≤ 4.31·10⁻⁴. So λ₁ − 2w̄₁ ≥ 0.0216485.
- f = 1 + |D|w̄₁: grid minimum ≥ 0.81689773; ‖f′‖_Y = Σk²(|a_k|+|b_k|); (π/G)‖f′‖_Y ≤ 1.815·10⁻². So 1 + |D|w̄₁ ≥ 0.798755.

By (E1), (E2), |2(w₁−w̄₁)| ≤ 2R and ||D|(w₁−w̄₁)| ≤ R pointwise. Hence λ₁ − 2w₁ > 0.021648 and 1 + |D|w₁ > 0.79875.

### 9. No centre of symmetry, minimal period

If w₁(u₀+u) = w₁(u₀−u) for all u, then u ↦ w₁(u₀+u) is real and even, so ŵ_k e^{iku₀} is real for all k, with ŵ_k = (a_k − ib_k)/2. For k = 6, ŵ₆ = a₆(w₁)/2 is real and nonzero, so e^{6iu₀} is real and u₀ ∈ (π/6)ℤ.

For each m = 0..11 the program finds k ≤ 60 with |Im(ŵ̄_k e^{ikmπ/6})| − R/(2k) > 0. Since |ŵ_k − ŵ̄_k| ≤ R/(2k), Im(ŵ_k e^{ikmπ/6}) ≠ 0, a contradiction.

| u₀ | 0 | π/6 | 2π/6 | 3π/6 | 4π/6 | 5π/6 |
|---|---|---|---|---|---|---|
| k | 4 | 5 | 5 | 5 | 5 | 4 |
| Im(ŵ̄_k e^{iku₀}) | −3.808183·10⁻⁵ | −8.345568·10⁻⁵ | +1.099464·10⁻⁴ | −1.069771·10⁻⁴ | +7.534339·10⁻⁵ | +9.288137·10⁻⁵ |
| \|Im(ŵ_k e^{iku₀})\| ≥ | 3.808182·10⁻⁵ | 8.345567·10⁻⁵ | 1.099464·10⁻⁴ | 1.069771·10⁻⁴ | 7.534338·10⁻⁵ | 9.288137·10⁻⁵ |

For u₀ + π (m = 6..11) the same k and absolute values occur; the sign flips for k = 5.

Minimal period: |a₁(w̄₁)| = 4.4417·10⁻⁵ > R, so ŵ₁ ≠ 0. A period L satisfies ŵ_k(e^{ikL}−1) = 0 for all k, and k = 1 gives L ∈ 2πℤ.

### 10. Taken from the paper without a new proof

The paper's Lemma 1 is not re-proved: that a solution with (3) is a traveling wave, that the surface has a vertical axis iff w is even about a point, and that the periods of surface and w coincide. Items 1–4 are its hypotheses.

## (c) How the computed quantities are enclosed

- **Inputs.** `w1.txt` is parsed with `float.fromhex` and compared entry by entry with `w1.npz`. Doubles convert exactly to Arb. The coefficients of g and d and the entries of B are doubles read from files and converted exactly; 2000 random entries of the Arb matrix are compared back.
- **Functions.** A real trigonometric polynomial is the Laurent polynomial Σ c_k e^{iku} in an `acb_poly`. Sums, products, |D| and d/du are ball operations, so every coefficient ball contains the exact coefficient. Cosine and sine coefficients are read from the half k ≥ 0, which is valid because the functions are real.
- **Norms and comparisons.** Norms are sums of the balls |a_k|, |b_k|; upper bounds are `arb.upper()`. Comparisons of balls are true only if they hold for all points; this was tested.
- **F(w̄₁), F(w̄₁+d), g·F.** Laurent products at 192 bits.
- **ε.** The four norms and ρ_{N+1}, at 128 bits.
- **Columns of W.** T_j = j·(gq̄) − gp + g·K_j by Lemma C, with one product g·K_j per j < M. For j ≤ N the whole column is formed: rows ≤ N go to the matrix, the rest gives n₂₁. For N < j ≤ N+M+M_g the rows ≤ N are formed.
- **ω and e₁₂ᴮ.** Columns go into `arb_mat` slabs of 200 columns and are multiplied by the `arb_mat` of B with Arb's `arb_mat_mul` at 128 bits. Absolute column sums of (product − identity columns), resp. of the product, are added in balls, and the maximum of the upper end points is kept. ‖B‖₁ comes from exact column sums. No floating-point matrix arithmetic enters any bound.
- **Tail.** Lemma D is a hand bound for all j > N. The columns of W₁₂ that are not identically zero are finitely many and all are computed.
- **ϑ.** Bv₁ by `arb_mat`. W₂₁(Bv₁) is the modes > N of g·(Lk̂ + β̂ sin 6u) for the function with coordinates Bv₁, using the direct transcription of L, not the column formula. ‖v₂‖ is a sum over all modes > N of g·F.
- **Newton–Kantorovich.** (i)–(iii) are evaluated in balls with the upper bounds K, ϑ, δ.
- **Regularity.** Grid values by Arb's rigorous DFT (`acb.dft`), cross-checked at five points by Horner evaluation.
- **Asymmetry.** sin and cos of kmπ/6 by `arb.sin_cos_pi_fmpq`.
- **Trust base.** FLINT/Arb as shipped with python-flint 0.9.0, CPython, and the about 500 lines of `common.py`, `prove_linear.py` and `prove_point.py`. NumPy/LAPACK/FFT only construct g, B and d.
- **Printed numbers.** Doubles moved outward until Arb confirms they bound the ball. The linear constants are also stored exactly as integer mantissa and exponent.

## (d) Checks of the programs (`work/checks.log`, `work/checks2.log`)

1. F(w̄₁) by Laurent products against F by a rigorous DFT with pointwise products: all balls overlap, midpoints differ by ≤ 1.4·10⁻³⁸.
2. L_w k by direct transcription against (F(w+k) − F(w−k))/2, exact since F is quadratic, for random k of degree 50 and 3500: ≤ 2·10⁻³⁵, balls overlap.
3. The closed column formula against g·L(cos ju), g·L(sin ju) by route 2, all rows, for j ∈ {0,1,2,5,6,7,100,1499,1500,1501,2999,3000,3001,4000,6500}: ≤ 1.5·10⁻³⁷, balls overlap. This covers j < M (term K_j), j = M and j > M.
4. Lemma D against actual columns for about 110 sampled j > N: the largest ratio actual/bound is 0.727.
5. L_w k against a double-precision FFT evaluation (third implementation): agreement to 5·10⁻¹¹ on values up to 2·10³.
6. The assembled matrix against the direct operator: ‖W₁₁(By) − y‖₁/‖y‖₁ ≈ 6·10⁻¹³ for random y. In the proof run ‖W₁₁(Bv₁) − v₁‖ ≈ 8·10⁻²⁷ against ‖v₁‖ ≈ 10⁻¹³. This also tests the β column and the b₆ row.
7. The constant 3 in (E5): the maximum over all pairs of basis functions of degree ≤ 12 is exactly 3; 200 random pairs give ≤ 1.54.
8. ⟨F(w),w′⟩ = 0 and ⟨sin 6u,w′⟩ = −3a₆ on random w: exactly zero in ball arithmetic.
9. Bernoulli condition, independent of Eq. (1) as transcribed: |(λ₁ − 2w)((1+|D|w)² + w′²) − λ₁| on 2¹⁴ grid points is ≤ 1.14·10⁻¹² for w̄₁ and ≤ 3.9·10⁻¹⁸ for w̄₁+d.
10. Three complete runs with different (N, M_g) and different B give overlapping enclosures of ‖w₁ − w̄₁‖_X; ‖B‖ is stable in N.
11. The first floating-point exploration (`explore.py`, own FFT-based matrix) at N = 1000 gave ‖B‖ = 232484.78, ‖BW₁₂‖ = 0.0895, ε = 0.2204. The rigorous values are 232484.8, 0.0895, 0.2204.

## (e) What was not proved

Of items 1–4 nothing is missing. Limits:
- The paper's Lemma 1 was not re-proved (§10).
- The radius 2·10⁻¹¹ is obtained by the two-step argument. The one-step argument centred at w̄₁ gives 2.1705·10⁻¹¹ (N = 1500), 2.4615·10⁻¹¹ (N = 1000) and 2.0816·10⁻¹¹ (N = 2000), all above 2·10⁻¹¹.
- The paper's block N = 3000 was not run; it was not needed.
- Nothing about w₂, the other theorems, or the curve of Theorem 2.

## (f) Differences from what the paper states for w₁

The programs and parts (a) to (e) were finished before this comparison was made. The column "paper" of the table is
taken from the text of the paper; observations 1 and 2 were completed afterwards with the result file and the
floating-point check of the main proof (`data/proof/p6a_i6.json`, `tests/test_tail.py`).

| item | paper | here | comment |
|---|---|---|---|
| r₁ | 2·10⁻¹¹ | true distance ∈ [1.926310, 1.926322]·10⁻¹¹ | confirmed, margin 3.7 %; the one-step bound here is 2.1705·10⁻¹¹ |
| uniqueness radius | 4.1·10⁻⁸ | 5.128·10⁻⁸ (5.248·10⁻⁸ at N = 2000) | confirmed; rests on γ = 3‖g‖_Y. With 4‖g‖_Y the κ here gives 3.85·10⁻⁸, because κ = 2.53·10⁵ here exceeds the ≈ 2.37·10⁵ implied by the paper's h and r₊ |
| ε | 0.074 (N = 3000) | 0.1470 (N = 1500); the formula here at N = 3000 gives 0.07351 | agree |
| b | 2.4·10⁵ (N = 3000, rounded up) | 232484.8, 232670.1, 232673.6 for N = 1000, 1500, 2000 | consistent |
| h | 9.5·10⁻⁴ | 8.45·10⁻⁴ (one step) | different γ, κ; consistent |
| asymmetry margin | ≥ 3.8·10⁻⁵, k ≤ 60 | ≥ 3.808·10⁻⁵, k ∈ {4,5} | agree |
| a₆ ≠ 0, ŵ₁ ≠ 0 | stated | \|a₆\| ≥ 0.04949, \|a₁\| ≥ 4.44·10⁻⁵ | agree |
| (3) | stated without numbers in the text | ≥ 0.021648 and ≥ 0.79875 | — |
| c₁ | 0.44252216288219… | 0.442522162882192915… | agree |

Observations; none is a disagreement with the theorem:

1. **r₁ is tight.** Of ‖w₁ − w̄₁‖_X = 1.92631·10⁻¹¹, 1.138·10⁻¹¹ is the truncation at 3000 modes (1.131·10⁻¹¹ in modes 3001–3600) and 7.88·10⁻¹² lies in the modes ≤ 3000, where coefficients of w̄₁ are off by up to 1.9·10⁻¹⁵. The radius that the paper's program proves, r₋ = 1.98405·10⁻¹¹ (`data/proof/p6a_i6.json`), is above the true distance by 3 %.
2. **The floating-point check of the points understates the distance for w₁.** `tests/test_tail.py` finds a solution with 3600 modes in double precision at 0.833 r₋ from w̄₁. The true ratio is 0.971. A Newton solve in double precision does not resolve the 7.9·10⁻¹² in the low modes. That check is not part of the proof, and the paper states the proved ratio.
3. **Junction (iv).** The paper uses r_y = r₁ = 2·10⁻¹¹ there; the present result supports that input.
4. **Method differences**, none affecting the statement: N = 1500 instead of 3000, with the extra term ρ_{N+1} in the tail bound; the Schur complement closed with ‖W₂₁‖·‖W₁₁⁻¹W₁₂‖ instead of ε·max(1,‖W₂₁W₁₁⁻¹‖); γ = 3‖g‖_Y; a second step with a refined centre and frozen derivative; a 2¹⁵ grid with a first-order Lipschitz bound for (3); Arb throughout.
