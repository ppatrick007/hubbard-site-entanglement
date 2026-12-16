module
public import Mathlib
public section

/-!
Conditional checks for Hubbard energy witnesses. The physical assumptions,
the interpretation of states, and the link between integer arithmetic and
the spectral premises must be justified separately.
-/
namespace InterfaceLaws
open Finset Matrix

/-- Factorized charge-changing correlations vanish in a sector of fixed group charge. -/
theorem charge_selection {A : Type*} [Ring A] (N X : A) (ω : A →+ ℂ)
    (h : N * X - X * N = X) (fixed : ω (N * X) = ω (X * N)) : ω X = 0 := by
  calc
    ω X = ω (N * X - X * N) := congrArg ω h.symm
    _ = 0 := by rw [map_sub, fixed, sub_self]

/-- The local opposite-spin CAR calculation. Here n is the other species' density. -/
theorem pair_car {A : Type*} [Ring A] (a b n : A)
    (diff : a * b = -(b * a)) (count : b * n - n * b = b) :
    b * (n * a) + n * a * b = b * a := by
  calc
    _ = (b * n - n * b) * a := by
      rw [sub_mul, mul_assoc n, mul_assoc n, diff, mul_neg, ← sub_eq_add_neg, mul_assoc]
    _ = _ := by rw [count]

/-- From the pairing test to a lower bound on the defect of a sparse orbital. -/
theorem depletion (u z h x : ℝ) (hu : 0 < u) (hz : 0 < z) (hh : 0 < h)
    (hx : 0 ≤ x) (contact : u / (16 * z) ≤ h * Real.sqrt x) :
    (u / (16 * z * h)) ^ 2 ≤ x := by
  have h1 : u / (16 * z * h) ≤ Real.sqrt x := by
    rw [show u / (16 * z * h) = u / (16 * z) / h by field_simp]
    exact (div_le_iff₀ hh).2 (by rwa [mul_comm (Real.sqrt x) h])
  exact le_trans (pow_le_pow_left₀ (by positivity) h1 2) (Real.sq_sqrt hx).le

/-- Scalar fourth-moment interpolation without a gap assumption. -/
theorem interpolation (x a : ℝ) (hx : 0 ≤ x) (ha : 0 ≤ a) :
    3 * a ^ 2 * x ^ 2 ≤ 2 * a ^ 3 * x + x ^ 4 := by
  have h := mul_nonneg (mul_nonneg hx (sq_nonneg (x - a))) (show 0 ≤ x + 2 * a by positivity)
  linarith only [show 0 ≤ x * (x - a) ^ 2 * (x + 2 * a) from h, show
    x * (x - a) ^ 2 * (x + 2 * a) = 2 * a ^ 3 * x + x ^ 4 - 3 * a ^ 2 * x ^ 2 by ring]

/-- Lower bound on the first moment of a finite positive spectral measure. -/
theorem spectral_moment {ι : Type*} [Fintype ι] (w x : ι → ℝ)
    (hw : ∀ i, 0 ≤ w i) (hx : ∀ i, 0 ≤ x i) (a b : ℝ) (ha : 0 < a) (hb : 0 < b)
    (h2 : a ^ 2 ≤ ∑ i, w i * x i ^ 2) (h4 : ∑ i, w i * x i ^ 4 ≤ b ^ 2) :
    a ^ 3 / b ≤ ∑ i, w i * x i := by
  have aux (i : ι) : 3 * (b / a) ^ 2 * (w i * x i ^ 2) ≤
      2 * (b / a) ^ 3 * (w i * x i) + w i * x i ^ 4 := by
    have h := mul_le_mul_of_nonneg_left (interpolation (x i) (b / a) (hx i) (by positivity)) (hw i)
    linarith only [h]
  have bound := sum_le_sum (s := univ) (fun i _ => aux i)
  rw [sum_add_distrib, ← mul_sum, ← mul_sum] at bound
  have h := (mul_le_mul_of_nonneg_left h2 (show 0 ≤ 3 * (b / a) ^ 2 by positivity)).trans
    (bound.trans (add_le_add_right h4 _))
  field_simp at h
  apply (div_le_iff₀ hb).2
  linarith only [h]

/-- Variational gain for the chosen generator scale. S counts weighted cut edges once. -/
theorem extensive_gain (z b γ η S e e0 D : ℝ)
    (hz : 0 < z) (hb : 0 < b) (hg : 0 < γ) (he : 0 < η)
    (gain : 4 * γ * η * S ≤ D)
    (trial : ∀ a : ℝ, 0 ≤ a → e0 ≤ e - 2 * D * a + 5120 * z * b ^ 3 * S * a ^ 2) :
    γ ^ 2 * η ^ 2 / (320 * z * b ^ 3) * S ≤ e - e0 := by
  let t := γ * η / (1280 * z * b ^ 3)
  have ht : 0 ≤ t := by unfold t; positivity
  have first := trial t ht
  have second := mul_le_mul_of_nonneg_right gain ht
  have eq :
      8 * γ * η * S * t - 5120 * z * b ^ 3 * S * t ^ 2 = γ ^ 2 * η ^ 2 / (320 * z * b ^ 3) * S := by
    unfold t
    field_simp
    ring
  linarith only [first,second,eq]

/-- A lower chord and an upper tangent on an interval, with curvature corrections. -/
theorem interval_margin (f g L R U s F G h x m : ℝ) (hh : 0 ≤ h)
    (hl : -h ≤ x) (hr : x ≤ h) (hF : 0 ≤ F) (hG : 0 ≤ G)
    (hchord : (h - x) * L + (h + x) * R - F * h * (h ^ 2 - x ^ 2) ≤ 2 * h * f)
    (htangent : g ≤ U + s * x + G * x ^ 2 / 2)
    (left : U - s * h + (F + G) * h ^ 2 / 2 + m ≤ L)
    (right : U + s * h + (F + G) * h ^ 2 / 2 + m ≤ R) (hpos : 0 < h) :
    m ≤ f - g := by
  have a := mul_le_mul_of_nonneg_left left (sub_nonneg.mpr hr)
  have b := mul_le_mul_of_nonneg_left right (show 0 ≤ h + x by linarith)
  have c := mul_le_mul_of_nonneg_left htangent hh
  have e := mul_nonneg (mul_nonneg hF hh) (sq_nonneg x)
  have d := mul_nonneg (mul_nonneg hG hh)
    (mul_nonneg (sub_nonneg.mpr hr) (show 0 ≤ h + x by linarith))
  apply le_of_mul_le_mul_left _ hpos
  linarith only [a,b,c,d,e,hchord]

/-- Sandwiching by a positive matrix gives a lower eigenvalue certificate
    given the trace adjoint identity and a positive ground overlap. -/
theorem matrix_floor {n : Type*} [Fintype n]
    (C X M : Matrix n n ℝ) (e l : ℝ)
    (overlap : 0 < (X * C).trace)
    (eigen_adjoint : (X * M).trace = e * (X * C).trace)
    (nonnegative : 0 ≤ (X * (M - l • C)).trace) : l ≤ e := by
  apply le_of_mul_le_mul_right _ overlap
  rw [Matrix.mul_sub, Matrix.mul_smul, Matrix.trace_sub, Matrix.trace_smul,
    smul_eq_mul, eigen_adjoint] at nonnegative
  linarith

/-- Nonnegative trace pairing on the real matrix cone, by spectral resolution. -/
theorem trace_pos_pair {n : Type*} [Fintype n] {A B : Matrix n n ℝ}
    (hA : A.PosSemidef) (hB : B.PosSemidef) : 0 ≤ (A * B).trace := by
  classical
  set U : Matrix n n ℝ := (hB.1.eigenvectorUnitary : Matrix n n ℝ)
  have hspec : B = U * diagonal (RCLike.ofReal ∘ hB.1.eigenvalues) * star U := by
    have h := hB.1.spectral_theorem
    rwa [Unitary.conjStarAlgAut_apply] at h
  have hM : (Uᴴ * A * U).PosSemidef := hA.conjTranspose_mul_mul_same U
  rw [hspec, ← Matrix.mul_assoc, ← Matrix.mul_assoc, Matrix.trace_mul_cycle,
    Matrix.star_eq_conjTranspose,
    ← Matrix.mul_assoc, Matrix.trace_mul_comm]
  simp only [Matrix.trace, Matrix.diag, Matrix.diagonal_mul, Function.comp_apply]
  exact Finset.sum_nonneg fun i _ =>
    mul_nonneg (by simpa using hB.eigenvalues_nonneg i) hM.diag_nonneg

theorem cone_certificate {n : Type*} [Fintype n]
    (C X M : Matrix n n ℝ) (e l : ℝ)
    (overlap : 0 < (X * C).trace)
    (eigen_adjoint : (X * M).trace = e * (X * C).trace)
    (ground : X.PosSemidef) (residual : (M - l • C).PosSemidef) : l ≤ e :=
  matrix_floor C X M e l overlap eigen_adjoint (trace_pos_pair ground residual)

/-- One side and one species of an interface. P,Q and D represent
    T G T*, T (1-G) T * and T G (1-G) T * respectively, after realification. -/
theorem transfer_bound {n : Type*} [Fintype n] [DecidableEq n]
    (A B P Q D : Matrix n n ℝ) (γ η S : ℝ) (hg : 0 ≤ γ)
    (left : A.PosSemidef) (right : B.PosSemidef)
    (response : (A + B - γ • (1 : Matrix n n ℝ)).PosSemidef)
    (defect : D.PosSemidef)
    (a : (P - D).PosSemidef) (b : (Q - D).PosSemidef)
    (sparse_rows : η * S ≤ D.trace) :
    γ * η * S ≤ (A * P + B * Q).trace := by
  have x := trace_pos_pair left a
  have y := trace_pos_pair right b
  have z := trace_pos_pair response defect
  rw [Matrix.mul_sub, Matrix.trace_sub] at x y
  rw [Matrix.sub_mul, Matrix.add_mul, Matrix.smul_mul, Matrix.one_mul,
    Matrix.trace_sub, Matrix.trace_add, Matrix.trace_smul, smul_eq_mul] at z
  rw [Matrix.trace_add]
  linarith only [x,y,z,mul_le_mul_of_nonneg_left sparse_rows hg]

/-- A grouping costs at least the minimum per-site cluster price times its size. -/
theorem cluster_floor {ι : Type*} [Fintype ι]
    (size cost : ι → ℝ) (l : ℝ) (per_group : ∀ i, l * size i ≤ cost i) :
    l * ∑ i, size i ≤ ∑ i, cost i := by
  rw [mul_sum]
  exact sum_le_sum (fun i _ => per_group i)

/-- The order of imposing a product constraint and taking superexchange. -/
theorem spin_mismatch {P : Type*} (hopping spin cuts : P → ℝ)
    (optElectron optSpin : P) (β : ℝ) (minimum : ∀ p, spin optSpin ≤ spin p)
    (trial : ∀ p, spin p ≤ hopping p - cuts p / 4)
    (boundary : ∀ p, β ≤ cuts p) :
    β / 4 ≤ hopping optElectron - spin optSpin := by
  linarith [minimum optElectron, trial optElectron, boundary optElectron]

/-- A spectral margin for C implies nonzero overlap with every nonzero PSD X. -/
theorem overlap_positive {n : Type*} [Fintype n] [DecidableEq n]
    (C X : Matrix n n ℝ) (m : ℝ) (hm : 0 < m)
    (hc : (C - m • (1 : Matrix n n ℝ)).PosSemidef)
    (hx : X.PosSemidef) (hn : X ≠ 0) : 0 < (X * C).trace := by
  have a := trace_pos_pair hx hc
  rw [Matrix.mul_sub, Matrix.mul_smul, Matrix.mul_one, Matrix.trace_sub, Matrix.trace_smul,
    smul_eq_mul] at a
  have hp : 0 < X.trace := lt_of_le_of_ne hx.trace_nonneg
    (Ne.symm (mt hx.trace_eq_zero_iff.mp hn))
  exact lt_of_lt_of_le (mul_pos hm hp) (sub_nonneg.mp a)

/-- Quadratic-form acceptance of the real, strictly diagonally dominant remainder.
    Bound each pair of off-diagonal terms by the corresponding two diagonal charges. -/
theorem diagonally_dominant {n : Type*} [Fintype n]
    (A : n → n → ℝ) (diag : n → ℝ) (symm : ∀ i j, A i j = A j i)
    (bound : ∀ i, (∑ j, |A i j|) ≤ diag i) (x : n → ℝ) :
    0 ≤ ∑ i, (diag i * (x i) ^ 2 + ∑ j, A i j * x i * x j) := by
  have pair (i j : n) :
      0 ≤ |A i j| * (x i) ^ 2 + |A j i| * (x j) ^ 2 + 2 * (A i j * x i * x j) := by
    rw [symm j i]
    by_cases h : 0 ≤ A i j
    · rw [abs_of_nonneg h]
      nlinarith only [mul_nonneg h (sq_nonneg (x i + x j))]
    · rw [abs_of_neg (not_le.mp h)]
      nlinarith only [mul_nonneg (neg_nonneg.mpr (le_of_not_ge h)) (sq_nonneg (x i - x j))]
  have f := sum_nonneg (s := univ) fun i _ =>
    sum_nonneg (s := univ) fun j _ => pair i j
  simp_rw [sum_add_distrib, ← mul_sum] at f
  have swap : (∑ i, ∑ j, |A j i| * (x j) ^ 2) = ∑ i, ∑ j, |A i j| * (x i) ^ 2 := sum_comm
  rw [swap] at f
  have g (i : n) : (∑ j, |A i j| * (x i) ^ 2) ≤ diag i * (x i) ^ 2 := by
    rw [← Finset.sum_mul]
    exact mul_le_mul_of_nonneg_right (bound i) (sq_nonneg _)
  rw [sum_add_distrib]
  linarith only [sum_le_sum (s := univ) fun i _ => g i,f]

/-- Secant separation implies that two competing energy curves cross only once.
    No differentiability of the lower eigenvalue is assumed. -/
theorem one_switch (f g : ℝ → ℝ) (a b : ℝ) (hab : a < b)
    (cont : ContinuousOn (fun t => f t - g t) (Set.Icc a b))
    (ha : f a < g a) (hb : g b < f b)
    (secants : ∀ x y, a ≤ x → x < y → y ≤ b →
        (g y - g x) / (y - x) < (f y - f x) / (y - x)) :
    ∃! t, t ∈ Set.Icc a b ∧ f t = g t := by
  have mono : StrictMonoOn (fun t => f t - g t) (Set.Icc a b) := by
    intro x hx y hy lt
    have v := (div_lt_div_iff_of_pos_right (sub_pos.mpr lt)).mp
      (secants x y hx.1 lt hy.2)
    dsimp
    linarith
  obtain ⟨t,ht,he⟩ := intermediate_value_Icc hab.le cont
    (show (0 : ℝ) ∈ Set.Icc (f a - g a) (f b - g b) from ⟨by linarith,by linarith⟩)
  have hz : f t = g t := sub_eq_zero.mp he
  refine ⟨t, ⟨ht,hz⟩, ?_⟩
  rintro y ⟨hy,eq⟩
  exact mono.injOn hy ht (by simp only [eq,hz,sub_self])

/-- A certified connected-cluster minimum gives a lower bound for every mixture. -/
theorem mixture {ι : Type*} [Fintype ι] (w e : ι → ℝ) (l : ℝ)
    (hw : ∀ i, 0 ≤ w i) (norm : ∑ i, w i = 1) (lower : ∀ i, l ≤ e i) :
    l ≤ ∑ i, w i * e i := by
  calc
    l = (∑ i, w i) * l := by rw [norm,one_mul]
    _ ≤ _ := by rw [sum_mul]; exact sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (lower i) (hw i)

/-- A proof that the proposed Gram factor plus the certified remainder is PSD
    in quadratic-form language. -/
theorem gram_plus_remainder {ι κ : Type*} [Fintype ι] [Fintype κ]
    (R : ι → κ → ℝ) (q : (ι → ℝ) → ℝ) (h : ∀ y, 0 ≤ q y) (x : ι → ℝ) :
    0 ≤ q x + ∑ j, (∑ i, R i j * x i) ^ 2 :=
  add_nonneg (h x) (sum_nonneg fun _ _ => sq_nonneg _)

/-- Trace adjoint identity underlying the positive matrix certificate. -/
theorem kinetic_adjoint {ι : Type*} [Fintype ι]
    (X K Y : Matrix ι ι ℝ) :
    (X * (K * Y + Y * K)).trace = ((K * X + X * K) * Y).trace := by
  simp only [Matrix.mul_add, Matrix.add_mul, Matrix.trace_add]
  rw [← Matrix.mul_assoc, ← Matrix.mul_assoc, Matrix.trace_mul_comm (X * Y) K,
    ← Matrix.mul_assoc, add_comm]

/-- The interaction sandwich in the reflected Hubbard operator is self-adjoint. -/
theorem onsite_adjoint {ι : Type*} [Fintype ι] (X D Y : Matrix ι ι ℝ) :
    (X * (D * Y * D)).trace = ((D * X * D) * Y).trace := by
  rw [← Matrix.mul_assoc, Matrix.trace_mul_comm (X * (D * Y)) D]
  simp only [Matrix.mul_assoc]

/-- The operator inequality remains valid when two covers share vertices. -/
theorem cover_floor {ι : Type*} [Fintype ι]
    (H : ℝ) (a e : ι → ℝ)
    (sum_terms : H = ∑ i, e i)
    (floors : ∀ i, a i ≤ e i) : ∑ i, a i ≤ H := by
  rw [sum_terms]
  exact sum_le_sum fun i _ => floors i

/-- Passage from a fixed partition to the graph partition profile. -/
theorem geometry {P : Type*} (energy cuts : P → ℝ) (e0 c C : ℝ)
    (hc : 0 ≤ c) (lo : ∀ p, c * cuts p ≤ energy p - e0)
    (hi : ∀ p, energy p - e0 ≤ C * cuts p) (p q : P)
    (minE : ∀ x, energy p ≤ energy x) (minC : ∀ x, cuts q ≤ cuts x) :
    c * cuts q ≤ energy p - e0 ∧ energy p - e0 ≤ C * cuts q := by
  exact ⟨(mul_le_mul_of_nonneg_left (minC p) hc).trans (lo p),
       (show energy p - e0 ≤ energy q - e0 by linarith only [minE q]).trans (hi q)⟩

/-- Entropy estimate in a sharp-number Gibbs state on a graph with expansion. -/
theorem thermal {e e0 kfloor n b t c : ℝ} (hn : 0 < n)
    (fv : e ≤ e0 + n * t) (expansion : c * b * n / 2 ≤ kfloor - e0)
    (temp : t < c * b / 2) : e < kfloor := by
  linarith only [fv,expansion,mul_lt_mul_of_pos_left temp hn]

/-- Weighted row estimate for the local commutator kernel. -/
theorem row_norm {ι : Type*} [Fintype ι] (w x : ι → ℝ) (d : ℝ) (hd : 0 < d)
    (hw : ∀ i, 0 ≤ w i) (hr : ∑ i, w i ≤ d) :
    (∑ i, w i * x i) ^ 2 ≤ d * ∑ i, w i * (x i) ^ 2 := by
  let s := ∑ i, w i * x i
  have piece (i : ι) :
      2 * d * s * (w i * x i) ≤ d ^ 2 * (w i * x i ^ 2) + s ^ 2 * w i := by
    linarith only [mul_nonneg (hw i) (sq_nonneg (d * x i - s))]
  have total := sum_le_sum (s := univ) (fun i _ => piece i)
  rw [sum_add_distrib, ← mul_sum, ← mul_sum, ← mul_sum] at total
  have v := mul_le_mul_of_nonneg_left hr (sq_nonneg s)
  apply le_of_mul_le_mul_left _ hd
  dsimp [s] at total v
  linarith only [total, v]

theorem symmetric_kernel {ι : Type*} [Fintype ι] (w : ι → ι → ℝ) (x : ι → ℝ)
    (d : ℝ) (hd : 0 < d) (hw : ∀ i j, 0 ≤ w i j)
    (sym : ∀ i j, w i j = w j i) (rows : ∀ i, ∑ j, w i j ≤ d) :
    (∑ i, (∑ j, w i j * x j) ^ 2) ≤ d ^ 2 * ∑ j, x j ^ 2 := by
  have h := sum_le_sum (s := univ) fun i _ => row_norm (w i) x d hd (hw i) (rows i)
  have col (j : ι) : (∑ i, w i j * x j ^ 2) ≤ d * x j ^ 2 := by
    rw [← sum_mul]
    apply mul_le_mul_of_nonneg_right _ (sq_nonneg _)
    simp_rw [fun i => sym i j]
    exact rows j
  rw [← mul_sum, sum_comm (f := fun i j => w i j * x j ^ 2)] at h
  apply h.trans
  rw [sq, mul_assoc]
  apply mul_le_mul_of_nonneg_left _ hd.le
  rw [mul_sum]
  exact sum_le_sum fun j _ => col j

/-- G - G^2 is positive and is bounded by both particle and vacancy matrices. -/
theorem common_defect {n : Type*} [Fintype n] [DecidableEq n]
    (G : Matrix n n ℝ) (hg : G.PosSemidef) (hv : (1 - G).PosSemidef) :
    (G - G * G).PosSemidef ∧ (G - (G - G * G)).PosSemidef ∧
        ((1 - G) - (G - G * G)).PosSemidef := by
  have a := hv.conjTranspose_mul_mul_same G
  have b := hg.conjTranspose_mul_mul_same (1 - G)
  have c := Matrix.posSemidef_conjTranspose_mul_self G
  have d := Matrix.posSemidef_conjTranspose_mul_self (1 - G)
  rw [hg.1.eq] at a c
  rw [hv.1.eq] at b d
  refine ⟨?_, ?_, ?_⟩
  · convert a.add b using 1
    noncomm_ring
  · convert c using 1
    noncomm_ring
  · convert d using 1
    noncomm_ring

/-- Sufficient finite temperature from the plaquette log partition upper bound. -/
theorem plaquette_thermal (e q θ s l g : ℝ) (ht : 0 ≤ θ) (hc : θ < 2)
    (energy : e - θ * s ≤ q) (entropy : s ≤ g + e / 2)
    (margin : q + θ * (g + l / 2) < l) : e < l := by
  by_contra! h
  have m := mul_nonneg (sub_nonneg.mpr hc.le) (sub_nonneg.mpr h)
  linarith only [energy, margin, m, mul_le_mul_of_nonneg_left entropy ht]

/-- The one-hop dressing of a singlet product beats a specific electronic floor. -/
theorem dimer_dressing :
    ((-120 : ℚ) / 149 < -78525119 / 100000000) ∧
    (24 : ℚ) ^ 2 / (24 ^ 2 + 20) = 144 / 149 ∧
    -(20 * 24 : ℚ) / (24 ^ 2 + 20) = -120 / 149 := by
  norm_num

/-- Sum the log costs of adding one vertex at a time. The degree hypothesis counts
    each undirected bond at its later endpoint only. -/
theorem star_sum {ι : Type*} [Fintype ι] (d logCost : ι → ℝ) (g slope : ℝ)
    (hs : 0 ≤ slope) (hedge : ∑ i, d i ≤ 2 * Fintype.card ι)
    (upper : ∀ i, logCost i ≤ g + slope * (d i - 2)) :
    ∑ i, logCost i ≤ Fintype.card ι * g := by
  have bound := sum_le_sum (s := univ) fun i _ => upper i
  rw [sum_add_distrib, ← mul_sum, sum_sub_distrib, sum_const, sum_const,
      card_univ, nsmul_eq_mul, nsmul_eq_mul] at bound
  linarith only [bound, mul_le_mul_of_nonneg_left hedge hs]

/-- Convert an entropy line and a variational trial into a strict energy test. -/
theorem star_thermal (e q θ s l g α : ℝ) (ht : 0 ≤ θ) (hc : θ * α < 1)
    (energy : e - θ * s ≤ q) (entropy : s ≤ g + α * e)
    (margin : q + θ * (g + α * l) < l) : e < l := by
  by_contra! h
  have m := mul_nonneg (sub_nonneg.mpr hc.le) (sub_nonneg.mpr h)
  linarith only [energy, margin, m, mul_le_mul_of_nonneg_left entropy ht]

/-- A parity flip has zero expectation in a parity-invariant component. -/
theorem parity_selection {A : Type*} [Ring A] (P X : A) (ω : A →+ ℂ)
    (odd : P * X * P = -X) (fixed : ω (P * X * P) = ω X) : ω X = 0 := by
  rw [odd, map_neg] at fixed
  have h : (2 : ℂ) * ω X = 0 := by rw [two_mul, ← neg_eq_iff_add_eq_zero, fixed]
  exact (mul_eq_zero.mp h).resolve_left (by norm_num)

/-- Centered column identity from the one-species CAR. Here d creates at i,
    a annihilates f, and r is half the conjugate coefficient at i. -/
theorem centered_column {A : Type*} [Ring A] (d a c n r : A)
    (ann : a * n = n * a + 2 * r * c) (nil : d * n = 0)
    (count : d * c = n) (scalar : d * r = r * d) :
    (d * a - r) * (2 * n - 1) = 4 * r * n - d * a - r * (2 * n - 1) := by
  have step : d * a * n = 2 * r * n := by
    rw [mul_assoc, ann, mul_add, ← mul_assoc, nil, zero_mul, zero_add]
    rw [← mul_assoc, mul_assoc (2 : A) r, ← mul_assoc d 2, mul_two, ← two_mul,
      mul_assoc (2 : A) d r, scalar, mul_assoc (2 : A) (r * d) c, mul_assoc r d c, count]
  calc
    _ = 2 * (d * a * n) - d * a - r * (2 * n - 1) := by noncomm_ring
    _ = _ := by rw [step]; noncomm_ring

/-- A minimizing Hermitian matrix is positive if taking its absolute value
    preserves feasibility and cannot increase the strictly minimized functional. -/
theorem cone_inverse {A : Type*} (score : A → ℝ) (absolute : A → A) (z : A)
    (strict : ∀ x, score x ≤ score z → x = z)
    (no_worse : ∀ x, score (absolute x) ≤ score x) : absolute z = z :=
  strict _ (no_worse z)

/-- Trace the resolvent decomposition against a positive test matrix. -/
theorem inverse_pair {n : Type*} [Fintype n] (C W P Q : Matrix n n ℝ)
    (u t : ℝ) (ht : 0 ≤ t) (split : C = t • P + u • Q)
    (test : W.PosSemidef) (preserves : P.PosSemidef) :
    u * (W * Q).trace ≤ (W * C).trace := by
  have hp := mul_nonneg ht (trace_pos_pair test preserves)
  rw [split, Matrix.mul_add, Matrix.mul_smul, Matrix.mul_smul, Matrix.trace_add,
    Matrix.trace_smul, Matrix.trace_smul, smul_eq_mul, smul_eq_mul]
  linarith

/-- The mean of two squared overlaps dominates the squared mean, for complex data. -/
theorem overlap_average (a b c d : ℝ) :
    ((a + c) / 2)^2 + ((b + d) / 2)^2 ≤ ((a^2 + b^2) + (c^2 + d^2)) / 2 := by
  linarith only [sq_nonneg (a-c), sq_nonneg (b-d)]

/-- Combine the normalized contact and the inverse error. -/
theorem resolvent_contact (z u t contact pair y : ℝ)
    (hz : 0 < z) (hu : 0 < u) (ht : 0 < t)
    (weight : 1 / (4 * z) ≤ contact) (error : contact - t * y ≤ 1 / (8 * z))
    (trace : u * y ≤ pair) : u / (8 * z * t) ≤ pair := by
  have h : 1 / (8 * z) ≤ t * y := by
    have aux : 1 / (4 * z) = 2 * (1 / (8 * z)) := by field_simp; ring
    linarith only [weight, error, aux]
  have m := mul_le_mul_of_nonneg_left h hu.le
  apply le_of_mul_le_mul_left _ ht
  rw [show t * (u / (8 * z * t)) = u * (1 / (8 * z)) by field_simp]
  linarith only [m, mul_le_mul_of_nonneg_left trace ht.le]

/-- Optimize the size-independent step for the local, number-preserving rotation. -/
theorem rotation_step (D L S e e0 : ℝ) (hD : 0 < D) (hL : 0 < L)
    (bound : ∀ a : ℝ, 0 ≤ a → e0 ≤ e - 2 * D * S * a + L * S * a^2) :
    D^2 / L * S ≤ e - e0 := by
  have h := bound (D/L) (div_pos hD hL).le
  have aux : 2 * D * S * (D/L) - L * S * (D/L)^2 = D^2 / L * S := by
    field_simp
    ring
  linarith only [h,aux]

/-- Bound each removed bond using leakage out of single occupation. -/
theorem site_leakage (u t h q value : ℝ) (hu : 0 < u) (hh : 0 ≤ h)
    (proj : u / 2 * q ≤ 2 * t) (norm : value ≤ 2 * h)
    (cross : value ≤ 4 * h * q) : value ≤ min 2 (16 * t / u) * h := by
  rcases le_total 2 (16 * t / u) with h | h
  · rw [min_eq_left h]
    exact norm
  · rw [min_eq_right h, div_mul_eq_mul_div, le_div_iff₀ hu]
    linarith only [mul_le_mul_of_nonneg_right proj hh, mul_le_mul_of_nonneg_right cross hu.le]

/-- Second-order coefficient for two opposite pi-flux faces. -/
theorem cube_loss (r : ℝ) (hr : r ^ 2 = 2) (hp : 0 < r) :
    (3 / 8 : ℝ) / 4 * (1 / (4 * r + 4) + 1 / (4 * r - 4) - 2 / (4 * r)) = 3 * r / 128 := by
  have h : 1 < r := by nlinarith
  have hm : 0 < 4 * r - 4 := by linarith
  field_simp
  ring_nf
  grind

/-- If both deviations are smaller than r and the trial has twice that
    separation, the upper confidence endpoint lies strictly below the floor. -/
theorem measurement_power (q e estimate r cutoff : ℝ) (trial : e ≤ q)
    (margin : q + 2 * r < cutoff) (tail : estimate - e ≤ r) :
    estimate + r < cutoff := by
  linarith only [trial,margin,tail]

end InterfaceLaws
