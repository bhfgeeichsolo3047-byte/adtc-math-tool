/-
  ADTC/NumberTheory.lean
  问题 1：数论算术几何与有限域轨道定理（零外部依赖，纯 Lean 4.16 标准库）
-/

namespace ADTC.NumberTheory

private theorem nat_le_mul_self (n : Nat) : n ≤ n * n := by
  cases n with
  | zero => exact Nat.zero_le 0
  | succ m =>
    have h : 1 ≤ m + 1 := Nat.succ_le_succ (Nat.zero_le m)
    simpa [Nat.mul_one] using Nat.mul_le_mul_left (m + 1) h

private theorem nat_sub_mul (a b c : Nat) : (a - b) * c = a * c - b * c := by
  rw [Nat.mul_comm (a - b) c, Nat.mul_sub_left_distrib, Nat.mul_comm c a, Nat.mul_comm c b]

/-- 抛物线族总通道数：竖直 p² + 水平(非退化 a≠0) p(p-1) + 竖直线 1 -/
theorem parabolic_channel_count (p : Nat) :
    p * p + p * (p - 1) + 1 = 2 * p * p - p + 1 := by
  have h1 : p * (p - 1) = p * p - p := by
    rw [Nat.mul_sub_left_distrib, Nat.mul_one]
  have h2 : p ≤ p * p := nat_le_mul_self p
  have h5 : 2 * (p * p) = 2 * p * p := (Nat.mul_assoc 2 p p).symm
  rw [h1]
  have h4 : p * p + (p * p - p) = 2 * (p * p) - p := by omega
  rw [h4, h5]

/-- 7 尺度素数塔 p ∈ {11, 23, 37, 53, 71, 101, 131} 的抛物线通道数精确核验 -/
theorem prime_tower_channel_counts :
    (2 * 11 * 11 - 11 + 1 = 232) ∧
    (2 * 23 * 23 - 23 + 1 = 1036) ∧
    (2 * 37 * 37 - 37 + 1 = 2702) ∧
    (2 * 53 * 53 - 53 + 1 = 5566) ∧
    (2 * 71 * 71 - 71 + 1 = 10012) ∧
    (2 * 101 * 101 - 101 + 1 = 20302) ∧
    (2 * 131 * 131 - 131 + 1 = 34192) := by
  decide

private theorem mod_add_sub_cancel (p y t : Nat) (hy : y < p) :
    ((y + (p - t % p)) % p + t) % p = y := by
  have hp : p > 0 := Nat.lt_of_le_of_lt (Nat.zero_le y) hy
  have ht : t % p < p := Nat.mod_lt t hp
  rw [Nat.add_mod, Nat.mod_mod_of_dvd _ (Nat.dvd_refl p)]
  rw [← Nat.add_mod]
  have hdiv : t = t % p + p * (t / p) := (Nat.mod_add_div t p).symm
  have hcomm : p * (t / p) = (t / p) * p := Nat.mul_comm p (t / p)
  have heq : y + (p - t % p) + t = y + p + (t / p) * p := by
    rw [hcomm] at hdiv
    omega
  rw [heq, Nat.add_mul_mod_self_right, Nat.add_mod_right, Nat.mod_eq_of_lt hy]

private theorem mod_sub_add_cancel (p c t : Nat) (hc : c < p) :
    ((c + t) % p + (p - t % p)) % p = c := by
  have hp : p > 0 := Nat.lt_of_le_of_lt (Nat.zero_le c) hc
  have ht : t % p < p := Nat.mod_lt t hp
  rw [Nat.add_mod, Nat.mod_mod_of_dvd _ (Nat.dvd_refl p)]
  rw [← Nat.add_mod]
  have hdiv : t = t % p + p * (t / p) := (Nat.mod_add_div t p).symm
  have hcomm : p * (t / p) = (t / p) * p := Nat.mul_comm p (t / p)
  have heq : c + t + (p - t % p) = c + p + (t / p) * p := by
    rw [hcomm] at hdiv
    omega
  rw [heq, Nat.add_mul_mod_self_right, Nat.add_mod_right, Nat.mod_eq_of_lt hc]

/-- 竖直抛物线族投影与重建映射 -/
def vertProj (p : Nat) (hp : p > 0) (a b : Nat) (q : Fin p × Fin p) : Fin p × Fin p :=
  let t := (a * q.1.val * q.1.val + b * q.1.val) % p
  (q.1, ⟨(q.2.val + (p - t)) % p, Nat.mod_lt _ hp⟩)

def vertRecon (p : Nat) (hp : p > 0) (a b : Nat) (q : Fin p × Fin p) : Fin p × Fin p :=
  let t := a * q.1.val * q.1.val + b * q.1.val
  (q.1, ⟨(q.2.val + t) % p, Nat.mod_lt _ hp⟩)

/-- 定理 1A（竖直抛物线精确 p-划分双射） -/
theorem vertical_parabola_partition_bijection (p : Nat) (hp : p > 0) (a b : Nat) :
    (∀ q : Fin p × Fin p, vertRecon p hp a b (vertProj p hp a b q) = q) ∧
    (∀ q : Fin p × Fin p, vertProj p hp a b (vertRecon p hp a b q) = q) := by
  constructor
  · intro ⟨x, y⟩
    simp only [vertRecon, vertProj]
    apply Prod.ext
    · rfl
    · apply Fin.ext
      exact mod_add_sub_cancel p y.val (a * x.val * x.val + b * x.val) y.isLt
  · intro ⟨x, c⟩
    simp only [vertRecon, vertProj]
    apply Prod.ext
    · rfl
    · apply Fin.ext
      exact mod_sub_add_cancel p c.val (a * x.val * x.val + b * x.val) c.isLt

/-- 水平抛物线族投影与重建映射 -/
def horizProj (p : Nat) (hp : p > 0) (a b : Nat) (q : Fin p × Fin p) : Fin p × Fin p :=
  let t := (a * q.2.val * q.2.val + b * q.2.val) % p
  (⟨(q.1.val + (p - t)) % p, Nat.mod_lt _ hp⟩, q.2)

def horizRecon (p : Nat) (hp : p > 0) (a b : Nat) (q : Fin p × Fin p) : Fin p × Fin p :=
  let t := a * q.2.val * q.2.val + b * q.2.val
  (⟨(q.1.val + t) % p, Nat.mod_lt _ hp⟩, q.2)

/-- 定理 1A（水平抛物线精确 p-划分双射） -/
theorem horizontal_parabola_partition_bijection (p : Nat) (hp : p > 0) (a b : Nat) :
    (∀ q : Fin p × Fin p, horizRecon p hp a b (horizProj p hp a b q) = q) ∧
    (∀ q : Fin p × Fin p, horizProj p hp a b (horizRecon p hp a b q) = q) := by
  constructor
  · intro ⟨x, y⟩
    simp only [horizRecon, horizProj]
    apply Prod.ext
    · apply Fin.ext
      exact mod_add_sub_cancel p x.val (a * y.val * y.val + b * y.val) x.isLt
    · rfl
  · intro ⟨c, y⟩
    simp only [horizRecon, horizProj]
    apply Prod.ext
    · apply Fin.ext
      exact mod_sub_add_cancel p c.val (a * y.val * y.val + b * y.val) c.isLt
    · rfl

/-- 定理 1A（双值碰撞排除单值函数图像，包括一切竖直抛物线） -/
theorem horizontal_parabola_not_graph_of_function {p : Nat} (a b c : Nat)
    (y₁ y₂ : Fin p) (hne : y₁ ≠ y₂)
    (hcol : (a * y₁.val * y₁.val + b * y₁.val + c) % p =
            (a * y₂.val * y₂.val + b * y₂.val + c) % p)
    (f : Nat → Fin p)
    (hsub : ∀ y : Fin p,
      y = f ((a * y.val * y.val + b * y.val + c) % p)) : False := by
  have h1 := hsub y₁
  have h2 := hsub y₂
  rw [hcol] at h1
  exact hne (h1.trans h2.symm)

private theorem pred_sq_mod (p : Nat) (hp : p ≥ 3) :
    ((p - 1) * (p - 1)) % p = 1 % p := by
  have h1 : (p - 1) * (p - 1) = p * (p - 1) - (p - 1) := by
    rw [nat_sub_mul p 1 (p - 1), Nat.one_mul]
  have h2 : p * (p - 1) = p * p - p := by
    rw [Nat.mul_sub_left_distrib, Nat.mul_one]
  have h3 : (p - 2) * p = p * p - 2 * p := by
    rw [nat_sub_mul p 2 p]
  have hle2 : 2 * p ≤ p * p := Nat.mul_le_mul_right p (by omega)
  have hle1 : p - 1 ≤ p * p - p := by
    have : p ≤ p * p := nat_le_mul_self p
    omega
  have heq : (p - 1) * (p - 1) = 1 + (p - 2) * p := by
    rw [h1, h2, h3]
    omega
  rw [heq, Nat.add_mul_mod_self_right]

/-- 辅助：p ≥ 3 且 b = 0 时，y₁ = 1, y₂ = p - 1 必发生双值碰撞 -/
theorem odd_parabola_b_zero_collision (p : Nat) (hp : p ≥ 3) (a c : Nat) :
    ∃ (y₁ y₂ : Fin p), y₁ ≠ y₂ ∧
      (a * y₁.val * y₁.val + 0 * y₁.val + c) % p =
      (a * y₂.val * y₂.val + 0 * y₂.val + c) % p := by
  let y₁ : Fin p := ⟨1, by omega⟩
  let y₂ : Fin p := ⟨p - 1, by omega⟩
  refine ⟨y₁, y₂, ?_, ?_⟩
  · intro h
    have hv : (1 : Nat) = p - 1 := congrArg Fin.val h
    omega
  · simp only [y₁, y₂, Nat.zero_mul, Nat.add_zero, Nat.mul_one]
    have hsq := pred_sq_mod p hp
    have hmul : (a * (p - 1) * (p - 1)) % p = a % p := by
      rw [Nat.mul_assoc, Nat.mul_mod, hsq, ← Nat.mul_mod, Nat.mul_one]
    rw [Nat.add_mod a c, Nat.add_mod (a * (p - 1) * (p - 1)) c, hmul]

/-- 定理 1A（一般奇数 p ≥ 3 非退化水平抛物线必存在双值碰撞，与竖直抛物线族严格不交） -/
theorem odd_prime_horizontal_parabola_has_collision (p : Nat) (hp : p ≥ 3)
    (a aInv b c : Nat) (hinv : (a * aInv) % p = 1) :
    ∃ (y₁ y₂ : Fin p), y₁ ≠ y₂ ∧
      (a * y₁.val * y₁.val + b * y₁.val + c) % p =
      (a * y₂.val * y₂.val + b * y₂.val + c) % p := by
  by_cases hb : b % p = 0
  · let y₁ : Fin p := ⟨1, by omega⟩
    let y₂ : Fin p := ⟨p - 1, by omega⟩
    refine ⟨y₁, y₂, ?_, ?_⟩
    · intro h
      have hv : (1 : Nat) = p - 1 := congrArg Fin.val h
      omega
    · simp only [y₁, y₂]
      have hby1 : (b * 1) % p = 0 := by simpa using hb
      have hby2 : (b * (p - 1)) % p = 0 := by
        rw [Nat.mul_mod, hb, Nat.zero_mul, Nat.zero_mod]
      have hsq := pred_sq_mod p hp
      have hmul : (a * (p - 1) * (p - 1)) % p = a % p := by
        rw [Nat.mul_assoc, Nat.mul_mod, hsq, ← Nat.mul_mod, Nat.mul_one]
      have hL : (a * 1 * 1 + b * 1 + c) % p = (a + c) % p := by
        rw [Nat.mul_one, Nat.mul_one, Nat.add_mod (a + b * 1), Nat.add_mod a (b * 1),
            hby1, Nat.add_zero, Nat.mod_mod_of_dvd _ (Nat.dvd_refl p), ← Nat.add_mod]
      have hR : (a * (p - 1) * (p - 1) + b * (p - 1) + c) % p = (a + c) % p := by
        rw [Nat.add_mod (a * (p - 1) * (p - 1) + b * (p - 1)),
            Nat.add_mod (a * (p - 1) * (p - 1)),
            hmul, hby2, Nat.add_zero, Nat.mod_mod_of_dvd _ (Nat.dvd_refl p), ← Nat.add_mod]
      rw [hL, hR]
  · let t := (b * aInv) % p
    have ht_lt : t < p := Nat.mod_lt _ (by omega)
    have hat : (a * t) % p = b % p := by
      calc (a * ((b * aInv) % p)) % p
          = (a * (b * aInv)) % p := by
              rw [Nat.mul_mod a ((b * aInv) % p), Nat.mod_mod_of_dvd _ (Nat.dvd_refl p), ← Nat.mul_mod]
        _ = (b * (a * aInv)) % p := by congr 1; rw [Nat.mul_left_comm]
        _ = (b * ((a * aInv) % p)) % p := by
              rw [Nat.mul_mod b ((a * aInv) % p), Nat.mod_mod_of_dvd _ (Nat.dvd_refl p), ← Nat.mul_mod]
        _ = (b * 1) % p := by rw [hinv]
        _ = b % p := by rw [Nat.mul_one]
    have ht_pos : t > 0 := by
      cases ht : t with
      | zero =>
        rw [ht, Nat.mul_zero, Nat.zero_mod] at hat
        exact False.elim (hb hat.symm)
      | succ m => exact Nat.succ_pos m
    let y₁ : Fin p := ⟨0, by omega⟩
    let y₂ : Fin p := ⟨p - t, by omega⟩
    refine ⟨y₁, y₂, ?_, ?_⟩
    · intro h
      have hv : (0 : Nat) = p - t := congrArg Fin.val h
      omega
    · simp only [y₁, y₂, Nat.mul_zero, Nat.add_zero, Nat.zero_add]
      have hlin : (a * (p - t) + b) % p = 0 := by
        have h1 : (a * (p - t) + b) % p = (a * (p - t) + a * t) % p := by
          rw [Nat.add_mod (a * (p - t)) b, Nat.add_mod (a * (p - t)) (a * t), hat]
        rw [h1, ← Nat.mul_add, Nat.sub_add_cancel (Nat.le_of_lt ht_lt), Nat.mul_mod_left]
      have hfac : a * (p - t) * (p - t) + b * (p - t) = (a * (p - t) + b) * (p - t) := by
        rw [Nat.add_mul]
      have hzero : (a * (p - t) * (p - t) + b * (p - t)) % p = 0 := by
        rw [hfac, Nat.mul_mod, hlin, Nat.zero_mul, Nat.zero_mod]
      rw [Nat.add_mod (a * (p - t) * (p - t) + b * (p - t)) c, hzero, Nat.zero_add,
          Nat.mod_mod_of_dvd _ (Nat.dvd_refl p)]

/-! ### v2 定理 1：奇数环面 D4 与镜像反射 Burnside 轨道计数与精确期望基线 -/

theorem burnside_D4_fixed_sum (p : Nat) :
    p * p + 1 + 1 + 1 + 4 * p = (p + 1) * (p + 3) := by
  have h : (p + 1) * (p + 3) = p * p + 4 * p + 3 := by
    rw [Nat.add_mul, Nat.mul_add, Nat.mul_add, Nat.one_mul]
    omega
  omega

theorem burnside_D4_orbit_divisible (k : Nat) :
    let p := 2 * k + 1
    8 ∣ (p + 1) * (p + 3) := by
  intro p
  have h1 : p + 1 = 2 * (k + 1) := by omega
  have h2 : p + 3 = 2 * (k + 2) := by omega
  rw [h1, h2]
  have hprod : 2 * (k + 1) * (2 * (k + 2)) = 4 * ((k + 1) * (k + 2)) := by
    have : 2 * (k + 1) * (2 * (k + 2)) = 2 * 2 * ((k + 1) * (k + 2)) := by
      rw [Nat.mul_assoc, Nat.mul_left_comm (k + 1) 2 (k + 2), ← Nat.mul_assoc]
    simpa using this
  rw [hprod]
  have heven : 2 ∣ (k + 1) * (k + 2) := by
    by_cases hk : k % 2 = 0
    · refine ⟨(k + 1) * (k / 2 + 1), ?_⟩
      have : k + 2 = 2 * (k / 2 + 1) := by omega
      rw [this, Nat.mul_left_comm]
    · refine ⟨(k / 2 + 1) * (k + 2), ?_⟩
      have : k + 1 = 2 * (k / 2 + 1) := by omega
      rw [this, Nat.mul_assoc]
  rcases heven with ⟨m, hm⟩
  refine ⟨m, ?_⟩
  rw [hm]
  omega

def N_D4 (p : Nat) : Nat := (p + 1) * (p + 3) / 8

/-- v2 定理 1 精确破缺基线恒等式（清除分母）：B_D4^exact(p) = (7p + 3) / (8(p + 1)) -/
theorem burnside_B_D4_exact_identity (k : Nat) (hk : k ≥ 1) :
    let p := 2 * k + 1
    8 * (p + 1) * (p * p - 1 - (N_D4 p - 1)) = (7 * p + 3) * (p * p - 1) := by
  intro p
  have hdiv : 8 ∣ (p + 1) * (p + 3) := burnside_D4_orbit_divisible k
  have hN : 8 * N_D4 p = (p + 1) * (p + 3) := Nat.mul_div_cancel' hdiv
  have hp1 : p ≥ 3 := by omega
  have hpp9 : p * p ≥ 9 := Nat.mul_le_mul hp1 hp1
  have hN_ge : N_D4 p ≥ 1 := by
    have hmul : 4 * 6 ≤ (p + 1) * (p + 3) := Nat.mul_le_mul (show 4 ≤ p + 1 by omega) (show 6 ≤ p + 3 by omega)
    have hge8 : 8 * N_D4 p ≥ 24 := by rw [hN]; exact hmul
    omega
  have h_num : p * p - 1 - (N_D4 p - 1) = p * p - N_D4 p := by omega
  rw [h_num]
  have h_sub_ge : N_D4 p ≤ p * p := by
    have h8 : 8 * N_D4 p ≤ 8 * (p * p) := by
      rw [hN]
      have hf : (p + 1) * (p + 3) = p * p + 4 * p + 3 := by
        rw [Nat.add_mul, Nat.mul_add, Nat.mul_add, Nat.one_mul, Nat.mul_one]; omega
      have h4 : 4 * p ≤ 4 * (p * p) := Nat.mul_le_mul_left 4 (nat_le_mul_self p)
      omega
    exact Nat.le_of_mul_le_mul_left h8 (by decide)
  have hInt :
      (8 : Int) * ((p : Int) + 1) * ((p : Int) * p - (N_D4 p : Int)) =
      (7 * (p : Int) + 3) * ((p : Int) * p - 1) := by
    have hNi : (8 : Int) * (N_D4 p : Int) = ((p : Int) + 1) * ((p : Int) + 3) := by
      exact_mod_cast hN
    calc (8 : Int) * ((p : Int) + 1) * ((p : Int) * p - (N_D4 p : Int))
        = ((p : Int) + 1) * (8 * ((p : Int) * p) - 8 * (N_D4 p : Int)) := by
            rw [Int.mul_assoc 8 ((p : Int) + 1), Int.mul_left_comm 8 ((p : Int) + 1), Int.mul_sub]
      _ = ((p : Int) + 1) * (8 * ((p : Int) * p) - ((p : Int) + 1) * ((p : Int) + 3)) := by
            rw [hNi]
      _ = ((p : Int) + 1) * ((7 * (p : Int) + 3) * ((p : Int) - 1)) := by
            congr 1
            have hA : ((p : Int) + 1) * ((p : Int) + 3) = (p : Int) * p + 4 * (p : Int) + 3 := by
              rw [Int.add_mul, Int.mul_add, Int.mul_add, Int.one_mul]; omega
            have hB : (7 * (p : Int) + 3) * ((p : Int) - 1) = 7 * ((p : Int) * p) - 4 * (p : Int) - 3 := by
              rw [Int.add_mul, Int.mul_sub, Int.mul_sub, Int.mul_one, Int.mul_assoc]; omega
            rw [hA, hB]; omega
      _ = (7 * (p : Int) + 3) * (((p : Int) + 1) * ((p : Int) - 1)) := by
            rw [Int.mul_left_comm]
      _ = (7 * (p : Int) + 3) * ((p : Int) * p - 1) := by
            congr 1
            rw [Int.add_mul, Int.mul_sub, Int.mul_sub, Int.one_mul, Int.mul_one]; omega
  have hcast :
      ((8 * (p + 1) * (p * p - N_D4 p) : Nat) : Int) =
      (((7 * p + 3) * (p * p - 1) : Nat) : Int) := by
    have hpp1 : 1 ≤ p * p := by omega
    simpa [Int.ofNat_sub h_sub_ge, Int.ofNat_sub hpp1] using hInt
  exact Int.ofNat.inj hcast

/-- v2 定理 1 镜像反射精确期望基线（清除分母）：B_mirror_x^exact(p) = p / (2(p + 1)) -/
theorem burnside_B_mirror_exact_identity (k : Nat) (hk : k ≥ 1) :
    let p := 2 * k + 1
    let N_mir := p * (p + 1) / 2
    2 * (p + 1) * (p * p - 1 - (N_mir - 1)) = p * (p * p - 1) := by
  intro p N_mir
  have hp1 : p ≥ 3 := by omega
  have hpp9 : p * p ≥ 9 := Nat.mul_le_mul hp1 hp1
  have hdiv : 2 ∣ p * (p + 1) := by
    refine ⟨p * (k + 1), ?_⟩
    have : p + 1 = 2 * (k + 1) := by omega
    rw [this, Nat.mul_left_comm]
  have hN : 2 * N_mir = p * (p + 1) := Nat.mul_div_cancel' hdiv
  have hN_ge : N_mir ≥ 1 := by
    have hmul : 3 * 4 ≤ p * (p + 1) := Nat.mul_le_mul hp1 (show 4 ≤ p + 1 by omega)
    have hge2 : 2 * N_mir ≥ 12 := by rw [hN]; exact hmul
    omega
  have h_num : p * p - 1 - (N_mir - 1) = p * p - N_mir := by omega
  rw [h_num]
  have h_sub_ge : N_mir ≤ p * p := by
    have h2 : 2 * N_mir ≤ 2 * (p * p) := by
      rw [hN]
      have : p * (p + 1) = p * p + p := by rw [Nat.mul_add, Nat.mul_one]
      have hp_le : p ≤ p * p := nat_le_mul_self p
      omega
    exact Nat.le_of_mul_le_mul_left h2 (by decide)
  have hInt :
      (2 : Int) * ((p : Int) + 1) * ((p : Int) * p - (N_mir : Int)) =
      (p : Int) * ((p : Int) * p - 1) := by
    have hNi : (2 : Int) * (N_mir : Int) = (p : Int) * ((p : Int) + 1) := by
      exact_mod_cast hN
    calc (2 : Int) * ((p : Int) + 1) * ((p : Int) * p - (N_mir : Int))
        = ((p : Int) + 1) * (2 * ((p : Int) * p) - 2 * (N_mir : Int)) := by
            rw [Int.mul_assoc 2 ((p : Int) + 1), Int.mul_left_comm 2 ((p : Int) + 1), Int.mul_sub]
      _ = ((p : Int) + 1) * (2 * ((p : Int) * p) - (p : Int) * ((p : Int) + 1)) := by
            rw [hNi]
      _ = ((p : Int) + 1) * ((p : Int) * ((p : Int) - 1)) := by
            congr 1
            rw [Int.mul_add, Int.mul_sub, Int.mul_one]; omega
      _ = (p : Int) * (((p : Int) + 1) * ((p : Int) - 1)) := by
            rw [Int.mul_left_comm]
      _ = (p : Int) * ((p : Int) * p - 1) := by
            congr 1
            rw [Int.add_mul, Int.mul_sub, Int.mul_sub, Int.one_mul, Int.mul_one]; omega
  have hcast :
      ((2 * (p + 1) * (p * p - N_mir) : Nat) : Int) =
      ((p * (p * p - 1) : Nat) : Int) := by
    have hpp1 : 1 ≤ p * p := by omega
    simpa [Int.ofNat_sub h_sub_ge, Int.ofNat_sub hpp1] using hInt
  exact Int.ofNat.inj hcast

/-! ### 定理 1C：有限域随机 p-划分方差比 Beta(α, β) 分布一二阶矩闭式 -/

/-- 定理 1C（Beta 一阶矩）：p = 2k+1, α = k, β = p*k ⇒ (p+1)*α = α + β -/
theorem beta_mean_identity (k : Nat) :
    let p := 2 * k + 1
    let α := k
    let β := p * k
    (p + 1) * α = α + β := by
  intro p α β
  simp only [α, β]
  rw [Nat.add_mul, Nat.one_mul, Nat.add_comm]

/-- 定理 1C（Beta 二阶矩）：(p+1)²(p²+1)(αβ) = 2p(α+β)²(α+β+1) -/
theorem beta_var_identity (k : Nat) :
    let p := 2 * k + 1
    let α := k
    let β := p * k
    (p + 1) * (p + 1) * (p * p + 1) * (α * β) =
      2 * p * ((α + β) * (α + β)) * (α + β + 1) := by
  intro p α β
  have hmean : α + β = (p + 1) * α := (beta_mean_identity k).symm
  have hsum1 : 2 * (α + β + 1) = p * p + 1 := by
    rw [hmean]
    have h2k : 2 * k = p - 1 := by omega
    calc 2 * ((p + 1) * k + 1)
        = (p + 1) * (2 * k) + 2 := by
            rw [Nat.mul_add, Nat.mul_left_comm 2 (p + 1) k]
      _ = (p + 1) * (p - 1) + 2 := by rw [h2k]
      _ = p * p + 1 := by
            have hsq : (p + 1) * (p - 1) = p * p - 1 := by
              rw [Nat.add_mul, Nat.mul_sub_left_distrib, Nat.mul_one, Nat.one_mul]
              have hp_le : p ≤ p * p := nat_le_mul_self p
              omega
            have hpp1 : 1 ≤ p * p := nat_le_mul_self p |> Nat.le_trans (by omega)
            omega
  rw [hmean]
  have hβ : β = p * α := rfl
  rw [hβ]
  have hL :
      (p + 1) * (p + 1) * (p * p + 1) * (α * (p * α)) =
      (p + 1) * (p + 1) * (p * (α * α)) * (p * p + 1) := by
    have h1 : α * (p * α) = p * (α * α) := by rw [Nat.mul_left_comm]
    rw [h1, Nat.mul_right_comm ((p + 1) * (p + 1)) (p * p + 1) (p * (α * α))]
  have hR :
      2 * p * ((p + 1) * α * ((p + 1) * α)) * ((p + 1) * α + 1) =
      (p + 1) * (p + 1) * (p * (α * α)) * (2 * ((p + 1) * α + 1)) := by
    have hsq : (p + 1) * α * ((p + 1) * α) = (p + 1) * (p + 1) * (α * α) := by
      rw [Nat.mul_assoc (p + 1) α ((p + 1) * α), Nat.mul_left_comm α (p + 1) α, ← Nat.mul_assoc]
    rw [hsq]
    have h1 : 2 * p * ((p + 1) * (p + 1) * (α * α)) =
              (p + 1) * (p + 1) * (p * (α * α)) * 2 := by
      calc 2 * p * ((p + 1) * (p + 1) * (α * α))
          = (p * 2) * ((p + 1) * (p + 1) * (α * α)) := by rw [Nat.mul_comm 2 p]
        _ = p * (((p + 1) * (p + 1) * (α * α)) * 2) := by
              rw [Nat.mul_assoc, Nat.mul_comm 2 _]
        _ = (p * ((p + 1) * (p + 1) * (α * α))) * 2 := (Nat.mul_assoc _ _ _).symm
        _ = (p + 1) * (p + 1) * (p * (α * α)) * 2 := by
              congr 1; rw [Nat.mul_left_comm]
    rw [h1, Nat.mul_assoc]
  rw [hL, hR, ← hmean, hsum1]

end ADTC.NumberTheory
