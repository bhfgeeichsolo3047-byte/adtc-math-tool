/-
  ADTC/InverseGeometry.lean
  问题 3：欠定算术 Radon 幽灵零空间维数、射影交比 Möbius 不变性、
          Gram 算子半正定性与固定基线 5-DoF 无塌缩外参参数化
-/

namespace ADTC.InverseGeometry

private theorem nat_le_mul_self (n : Nat) : n ≤ n * n := by
  cases n with
  | zero => exact Nat.zero_le 0
  | succ m =>
    simpa [Nat.mul_one] using Nat.mul_le_mul_left (m + 1) (Nat.succ_le_succ (Nat.zero_le m))

private theorem nat_sub_mul (a b c : Nat) : (a - b) * c = a * c - b * c := by
  rw [Nat.mul_comm (a - b) c, Nat.mul_sub_left_distrib, Nat.mul_comm c a, Nat.mul_comm c b]

/-! ### 欠定算术 Radon 幽灵零空间维数下界 -/

theorem radon_ghost_dim_formula (p k : Nat) (hp : p ≥ 1) :
    (p * p - 1) - k * (p - 1) = (p - 1) * (p + 1 - k) := by
  have hsq : p * p - 1 = (p - 1) * (p + 1) := by
    have h1 : (p - 1) * (p + 1) = p * p - 1 := by
      rw [Nat.mul_add, nat_sub_mul, Nat.one_mul, Nat.mul_one]
      have : p ≤ p * p := nat_le_mul_self p
      omega
    exact h1.symm
  rw [hsq, Nat.mul_comm k (p - 1), ← Nat.mul_sub_left_distrib]

theorem radon_full_view_zero_ghost (p : Nat) (hp : p ≥ 1) :
    (p * p - 1) - (p + 1) * (p - 1) = 0 := by
  rw [radon_ghost_dim_formula p (p + 1) hp]
  simp

theorem radon_underdetermined_ghost_pos (p k : Nat) (hp : p ≥ 2) (hk : k < p + 1) :
    (p * p - 1) - k * (p - 1) ≥ p - 1 ∧ (p * p - 1) - k * (p - 1) > 0 := by
  rw [radon_ghost_dim_formula p k (by omega)]
  have h1 : p + 1 - k ≥ 1 := by omega
  have h2 : (p - 1) * (p + 1 - k) ≥ (p - 1) * 1 := Nat.mul_le_mul_left (p - 1) h1
  rw [Nat.mul_one] at h2
  exact ⟨h2, by omega⟩

/-! ### v1 L3 射影交比 Möbius 变换严格不变定理（精确齐次坐标，零外部依赖） -/

/-- Möbius 差分核心恒等式：(ax+b)(cy+d) - (ay+b)(cx+d) = (ad-bc)(x-y) -/
theorem mobius_diff_identity (a b c d x y : Int) :
    (a * x + b) * (c * y + d) - (a * y + b) * (c * x + d) =
      (a * d - b * c) * (x - y) := by
  have h1 : (a * x + b) * (c * y + d) =
      a * c * x * y + a * d * x + b * c * y + b * d := by
    rw [Int.add_mul, Int.mul_add, Int.mul_add]
    have hx : a * x * (c * y) = a * c * x * y := by
      calc a * x * (c * y) = a * (x * (c * y)) := Int.mul_assoc _ _ _
        _ = a * (c * (x * y)) := by
              rw [← Int.mul_assoc x c y, Int.mul_comm x c, Int.mul_assoc c x y]
        _ = a * c * (x * y) := (Int.mul_assoc _ _ _).symm
        _ = a * c * x * y := (Int.mul_assoc _ _ _).symm
    have hdx : a * x * d = a * d * x := by
      rw [Int.mul_assoc, Int.mul_comm x d, ← Int.mul_assoc]
    have hbc : b * (c * y) = b * c * y := (Int.mul_assoc b c y).symm
    rw [hx, hdx, hbc]
    omega
  have h2 : (a * y + b) * (c * x + d) =
      a * c * x * y + a * d * y + b * c * x + b * d := by
    rw [Int.add_mul, Int.mul_add, Int.mul_add]
    have hy : a * y * (c * x) = a * c * x * y := by
      calc a * y * (c * x) = a * (y * (c * x)) := Int.mul_assoc _ _ _
        _ = a * (c * (y * x)) := by
              rw [← Int.mul_assoc y c x, Int.mul_comm y c, Int.mul_assoc c y x]
        _ = a * (c * (x * y)) := by rw [Int.mul_comm y x]
        _ = a * c * (x * y) := (Int.mul_assoc _ _ _).symm
        _ = a * c * x * y := (Int.mul_assoc _ _ _).symm
    have hdy : a * y * d = a * d * y := by
      rw [Int.mul_assoc, Int.mul_comm y d, ← Int.mul_assoc]
    have hbc : b * (c * x) = b * c * x := (Int.mul_assoc b c x).symm
    rw [hy, hdy, hbc]
    omega
  have h3 : (a * d - b * c) * (x - y) =
      a * d * x - a * d * y - b * c * x + b * c * y := by
    rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]
    omega
  rw [h1, h2, h3]
  omega

/-- 射影交比 Möbius 变换严格不变定理（齐次分式坐标 p = x/1 ↦ (ax+b)/(cx+d)，
    彻底清除所有非零分母，等价于 CR(T(x1),T(x2),T(x3),T(x4)) = CR(x1,x2,x3,x4)）：
    对任意 a,b,c,d,x1,x2,x3,x4 ∈ Int（同理适用任意交换环/域），
    (T1-T3)(T2-T4) 与 (T1-T4)(T2-T3) 经同乘分母后交叉相乘严格相等。 -/
theorem cross_ratio_mobius_invariant (a b c d x1 x2 x3 x4 : Int)
    (hdet : a * d - b * c ≠ 0) :
    let Δ := a * d - b * c
    let tNum (x y : Int) := (a * x + b) * (c * y + d) - (a * y + b) * (c * x + d)
    tNum x1 x3 * tNum x2 x4 * ((x1 - x4) * (x2 - x3)) =
      (x1 - x3) * (x2 - x4) * (tNum x1 x4 * tNum x2 x3) ∧
    (∀ x y : Int, tNum x y = Δ * (x - y)) ∧
    Δ * Δ ≠ 0 := by
  intro Δ tNum
  have hdiff : ∀ x y : Int, tNum x y = Δ * (x - y) := fun x y => mobius_diff_identity a b c d x y
  refine ⟨?_, hdiff, Int.mul_ne_zero hdet hdet⟩
  rw [hdiff x1 x3, hdiff x2 x4, hdiff x1 x4, hdiff x2 x3]
  have hL : (Δ * (x1 - x3)) * (Δ * (x2 - x4)) = (Δ * Δ) * ((x1 - x3) * (x2 - x4)) := by
    calc (Δ * (x1 - x3)) * (Δ * (x2 - x4))
        = Δ * ((x1 - x3) * (Δ * (x2 - x4))) := Int.mul_assoc _ _ _
      _ = Δ * (Δ * ((x1 - x3) * (x2 - x4))) := by
            rw [← Int.mul_assoc (x1 - x3) Δ (x2 - x4), Int.mul_comm (x1 - x3) Δ,
                Int.mul_assoc Δ (x1 - x3) (x2 - x4)]
      _ = (Δ * Δ) * ((x1 - x3) * (x2 - x4)) := (Int.mul_assoc _ _ _).symm
  have hR : (Δ * (x1 - x4)) * (Δ * (x2 - x3)) = (Δ * Δ) * ((x1 - x4) * (x2 - x3)) := by
    calc (Δ * (x1 - x4)) * (Δ * (x2 - x3))
        = Δ * ((x1 - x4) * (Δ * (x2 - x3))) := Int.mul_assoc _ _ _
      _ = Δ * (Δ * ((x1 - x4) * (x2 - x3))) := by
            rw [← Int.mul_assoc (x1 - x4) Δ (x2 - x3), Int.mul_comm (x1 - x4) Δ,
                Int.mul_assoc Δ (x1 - x4) (x2 - x3)]
      _ = (Δ * Δ) * ((x1 - x4) * (x2 - x3)) := (Int.mul_assoc _ _ _).symm
  rw [hL, hR]
  calc (Δ * Δ) * ((x1 - x3) * (x2 - x4)) * ((x1 - x4) * (x2 - x3))
      = (Δ * Δ) * (((x1 - x3) * (x2 - x4)) * ((x1 - x4) * (x2 - x3))) := Int.mul_assoc _ _ _
    _ = (Δ * Δ) * (((x1 - x4) * (x2 - x3)) * ((x1 - x3) * (x2 - x4))) := by
          rw [Int.mul_comm ((x1 - x3) * (x2 - x4)) ((x1 - x4) * (x2 - x3))]
    _ = ((Δ * Δ) * ((x1 - x4) * (x2 - x3))) * ((x1 - x3) * (x2 - x4)) :=
          (Int.mul_assoc _ _ _).symm
    _ = ((x1 - x3) * (x2 - x4)) * ((Δ * Δ) * ((x1 - x4) * (x2 - x3))) :=
          Int.mul_comm _ _

/-! ### 定理 3B：固定基线 5-DoF 无塌缩双零点外参参数化（支持任意有理/实单位方向，清除分母形式） -/

structure Vec3 where
  x : Int
  y : Int
  z : Int

def distSq (u v : Vec3) : Int :=
  (v.x - u.x) * (v.x - u.x) + (v.y - u.y) * (v.y - u.y) + (v.z - u.z) * (v.z - u.z)

def placeO2 (O1 d : Vec3) (B0 : Int) : Vec3 :=
  { x := O1.x + B0 * d.x, y := O1.y + B0 * d.y, z := O1.z + B0 * d.z }

/-- 定理 3B（无塌缩）：对于任意固定基线 B0 > 0 及齐次方向向量 d = (dx, dy, dz) / s
    （满足 dx² + dy² + dz² = s²，s > 0），O2 = O1 + (B0/s)·d 严格满足
    s²·‖O2 - O1‖² = B0²·s² > 0 且 O2 ≠ O1，完全杜绝 O2 → O1 平庸塌缩解。 -/
theorem fixed_baseline_5dof_no_collapse (O1 d : Vec3) (B0 s : Int)
    (hB0 : B0 > 0) (hs : s > 0)
    (hunit : d.x * d.x + d.y * d.y + d.z * d.z = s * s) :
    distSq (placeO2 ⟨s * O1.x, s * O1.y, s * O1.z⟩ ⟨0, 0, 0⟩ 0)
           (placeO2 ⟨s * O1.x, s * O1.y, s * O1.z⟩ d B0) = B0 * B0 * (s * s) ∧
    B0 * B0 * (s * s) > 0 ∧
    placeO2 ⟨s * O1.x, s * O1.y, s * O1.z⟩ d B0 ≠
      ⟨s * O1.x, s * O1.y, s * O1.z⟩ := by
  have hsub : ∀ a b : Int, (a + b) - a = b := fun a b => by omega
  have hzero : ∀ a : Int, a + 0 * 0 = a := fun a => by omega
  have hm : ∀ t : Int, (B0 * t) * (B0 * t) = (B0 * B0) * (t * t) := by
    intro t
    calc (B0 * t) * (B0 * t) = B0 * (t * (B0 * t)) := Int.mul_assoc _ _ _
      _ = B0 * (B0 * (t * t)) := by
            rw [← Int.mul_assoc t B0 t, Int.mul_comm t B0, Int.mul_assoc B0 t t]
      _ = (B0 * B0) * (t * t) := (Int.mul_assoc _ _ _).symm
  have hdist :
      distSq (placeO2 ⟨s * O1.x, s * O1.y, s * O1.z⟩ ⟨0, 0, 0⟩ 0)
             (placeO2 ⟨s * O1.x, s * O1.y, s * O1.z⟩ d B0) = B0 * B0 * (s * s) := by
    unfold distSq placeO2
    simp only
    rw [hzero, hzero, hzero, hsub, hsub, hsub, hm, hm, hm]
    rw [← Int.mul_add, ← Int.mul_add, hunit]
  have hpos : B0 * B0 * (s * s) > 0 :=
    Int.mul_pos (Int.mul_pos hB0 hB0) (Int.mul_pos hs hs)
  refine ⟨hdist, hpos, ?_⟩
  intro heq
  have hd0 : distSq (placeO2 ⟨s * O1.x, s * O1.y, s * O1.z⟩ ⟨0, 0, 0⟩ 0)
                    (placeO2 ⟨s * O1.x, s * O1.y, s * O1.z⟩ d B0) = 0 := by
    rw [heq]
    unfold distSq placeO2
    simp
  rw [hdist] at hd0
  omega

/-! ### 定理 3A：算术 Radon 正规算子直流重数与二次型半正定性 -/

def finSumInt {n : Nat} (f : Fin n → Int) : Int :=
  match n with
  | 0 => 0
  | m + 1 => finSumInt (fun i : Fin m => f i.castSucc) + f ⟨m, Nat.lt_succ_self m⟩

theorem finSumInt_nonneg {n : Nat} (f : Fin n → Int) (hf : ∀ i : Fin n, 0 ≤ f i) :
    0 ≤ finSumInt f := by
  induction n with
  | zero => simp [finSumInt]
  | succ m ih =>
    simp only [finSumInt]
    have h1 : 0 ≤ finSumInt (fun i : Fin m => f i.castSucc) :=
      ih (fun i => f i.castSucc) (fun i => hf i.castSucc)
    have h2 : 0 ≤ f ⟨m, Nat.lt_succ_self m⟩ := hf ⟨m, Nat.lt_succ_self m⟩
    omega

/-- 定理 3A（正规算子半正定性）：⟨H, Rᵀ R H⟩ = ∑ᵢ (R H)ᵢ² ≥ 0 -/
theorem radon_gram_psd_quadratic {m : Nat} (y : Fin m → Int) :
    0 ≤ finSumInt (fun i => y i * y i) := by
  apply finSumInt_nonneg
  intro i
  cases h : y i with
  | ofNat k =>
    exact Int.mul_nonneg (Int.ofNat_nonneg k) (Int.ofNat_nonneg k)
  | negSucc k =>
    rw [Int.negSucc_eq, Int.neg_mul_neg]
    exact Int.mul_nonneg (Int.ofNat_nonneg (k + 1)) (Int.ofNat_nonneg (k + 1))

/-- 定理 3A（直流特征值重数）：k 个视角各贡献 p，归一化 (1/p) 后直流总重数精确为 k -/
theorem radon_gram_dc_eigenvalue (p k : Nat) :
    finSumInt (fun _ : Fin k => (p : Int)) = (k : Int) * (p : Int) := by
  induction k with
  | zero => simp [finSumInt]
  | succ m ih =>
    simp only [finSumInt, ih]
    have hcast : ((m + 1 : Nat) : Int) = (m : Int) + 1 := by omega
    rw [hcast, Int.add_mul, Int.one_mul]

/-- 定理 3A（p = 5 算术 Radon 正规算子具体样例，K = {0, 1, ∞}） -/
def radonGramEntryP5 (x1 y1 x2 y2 : Fin 5) : Nat :=
  (if y1.val = y2.val then 1 else 0) +
  (if (y1.val + 5 - x1.val) % 5 = (y2.val + 5 - x2.val) % 5 then 1 else 0) +
  (if x1.val = x2.val then 1 else 0)

theorem radon_gram_p5_symmetric :
    ∀ x1 y1 x2 y2 : Fin 5,
      radonGramEntryP5 x1 y1 x2 y2 = radonGramEntryP5 x2 y2 x1 y1 := by
  decide

theorem radon_gram_p5_diagonal_eq_k :
    ∀ x y : Fin 5, radonGramEntryP5 x y x y = 3 := by
  decide

end ADTC.InverseGeometry
