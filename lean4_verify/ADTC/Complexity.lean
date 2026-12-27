/-
  ADTC/Complexity.lean
  问题 2：相位随机化共轭配对、二维平稳高斯梯度四阶矩比值恒等式与 ADPC-v3 公理化性质
-/

namespace ADTC.Complexity

/-- 奇素数环面二维频率共轭反射：(u, v) ↦ ((-u) mod p, (-v) mod p) -/
def conjFreq (p : Nat) (hp : p > 0) (q : Fin p × Fin p) : Fin p × Fin p :=
  (⟨(p - q.1.val) % p, Nat.mod_lt _ hp⟩, ⟨(p - q.2.val) % p, Nat.mod_lt _ hp⟩)

private theorem neg_neg_mod (p u : Nat) (hu : u < p) :
    (p - (p - u) % p) % p = u := by
  by_cases h0 : u = 0
  · subst h0
    simp [Nat.mod_self]
  · have hlt : p - u < p := by omega
    rw [Nat.mod_eq_of_lt hlt]
    have hsub : p - (p - u) = u := by omega
    rw [hsub, Nat.mod_eq_of_lt hu]

/-- 命题 2A（对合性）：conjFreq ∘ conjFreq = id -/
theorem torus_conj_involutive (p : Nat) (hp : p > 0) (q : Fin p × Fin p) :
    conjFreq p hp (conjFreq p hp q) = q := by
  rcases q with ⟨u, v⟩
  simp only [conjFreq]
  apply Prod.ext
  · apply Fin.ext; exact neg_neg_mod p u.val u.isLt
  · apply Fin.ext; exact neg_neg_mod p v.val v.isLt

private theorem odd_neg_fixed_zero (k u : Nat) (hu : u < 2 * k + 1) :
    (2 * k + 1 - u) % (2 * k + 1) = u ↔ u = 0 := by
  constructor
  · intro h
    by_cases h0 : u = 0
    · exact h0
    · have hlt : 2 * k + 1 - u < 2 * k + 1 := by omega
      rw [Nat.mod_eq_of_lt hlt] at h
      omega
  · intro h0
    subst h0
    simp [Nat.mod_self]

/-- 命题 2A（唯一不动点）：奇数环面 p = 2k+1 上 conjFreq q = q 当且仅当 q = (0, 0) -/
theorem torus_conj_fixed_iff_zero (k : Nat) (q : Fin (2 * k + 1) × Fin (2 * k + 1)) :
    conjFreq (2 * k + 1) (by omega) q = q ↔
      q = (⟨0, by omega⟩, ⟨0, by omega⟩) := by
  rcases q with ⟨u, v⟩
  constructor
  · intro h
    have h1 : (2 * k + 1 - u.val) % (2 * k + 1) = u.val :=
      congrArg (fun x => x.1.val) h
    have h2 : (2 * k + 1 - v.val) % (2 * k + 1) = v.val :=
      congrArg (fun x => x.2.val) h
    have hu0 : u.val = 0 := (odd_neg_fixed_zero k u.val u.isLt).mp h1
    have hv0 : v.val = 0 := (odd_neg_fixed_zero k v.val v.isLt).mp h2
    apply Prod.ext <;> apply Fin.ext <;> assumption
  · intro h
    rw [h]
    simp [conjFreq, Nat.mod_self]

/-- 命题 2A（共轭配对计数）：奇数环面非零频率点恰分为 2k²+2k 个互斥共轭对 -/
theorem odd_torus_nonzero_even (k : Nat) :
    (2 * k + 1) * (2 * k + 1) - 1 = 2 * (2 * k * k + 2 * k) := by
  have h : (2 * k + 1) * (2 * k + 1) = 4 * k * k + 4 * k + 1 := by
    rw [Nat.add_mul, Nat.mul_add, Nat.mul_add, Nat.one_mul, Nat.mul_one]
    have h4 : (2 * k) * (2 * k) = 4 * k * k := by
      calc (2 * k) * (2 * k) = 2 * (k * (2 * k)) := Nat.mul_assoc _ _ _
        _ = 2 * (2 * (k * k)) := by rw [Nat.mul_left_comm k 2 k]
        _ = 4 * (k * k) := by rw [← Nat.mul_assoc]
        _ = 4 * k * k := (Nat.mul_assoc 4 k k).symm
    rw [h4]
    omega
  rw [h, Nat.add_sub_cancel]
  have h2 : 2 * (2 * k * k + 2 * k) = 4 * k * k + 4 * k := by
    rw [Nat.mul_add, ← Nat.mul_assoc 2 (2 * k) k, ← Nat.mul_assoc 2 2 k]
  rw [h2]

/-- 命题 2A 推论：任何仅依赖 2D 功率谱 P 的泛函在保功率谱相位随机化代理下必然失明 -/
theorem pure_spectrum_functional_phase_blind {α β γ : Type}
    (spec : α → β) (F : β → γ) (H H_surr : α)
    (h_eq_spec : spec H_surr = spec H) :
    F (spec H_surr) = F (spec H) := by
  rw [h_eq_spec]

/-- 命题 2B：二维各向同性平稳高斯随机场梯度四阶矩比值恒等式
    若 E[Hx²] = E[Hy²] = s，E[Hx⁴] = E[Hy⁴] = 3s²，E[Hx²Hy²] = s²，
    则 G = |∇H|² = Hx² + Hy² 满足 E[G²] = 2·(E[G])²。 -/
theorem gaussian_grad_fourth_moment_ratio (s E_Hx2 E_Hy2 E_Hx4 E_Hy4 E_Hx2Hy2 : Int)
    (h1 : E_Hx2 = s) (h2 : E_Hy2 = s)
    (h3 : E_Hx4 = 3 * s * s) (h4 : E_Hy4 = 3 * s * s)
    (h5 : E_Hx2Hy2 = s * s) :
    E_Hx4 + 2 * E_Hx2Hy2 + E_Hy4 = 2 * ((E_Hx2 + E_Hy2) * (E_Hx2 + E_Hy2)) := by
  rw [h1, h2, h3, h4, h5]
  have hL : 3 * s * s + 2 * (s * s) + 3 * s * s = 8 * (s * s) := by
    have ha : 3 * s * s = 3 * (s * s) := Int.mul_assoc 3 s s
    rw [ha]
    omega
  have hR : 2 * ((s + s) * (s + s)) = 8 * (s * s) := by
    have hss : (s + s) * (s + s) = 4 * (s * s) := by
      rw [Int.add_mul, Int.mul_add]
      omega
    rw [hss]
    omega
  rw [hL, hR]

/-- 定义 2C：ADPC-v3 乘积型复杂度泛函（整型或有理数分子形式 C = c2 * phi * theta） -/
def adpcV3 (c2 phi theta : Int) : Int := c2 * phi * theta

/-- 定义 2C（非负性公理）：三因子均非负时，C_AD^(3) ≥ 0 -/
theorem adpc_v3_nonneg (c2 phi theta : Int)
    (h1 : 0 ≤ c2) (h2 : 0 ≤ phi) (h3 : 0 ≤ theta) :
    0 ≤ adpcV3 c2 phi theta := by
  unfold adpcV3
  exact Int.mul_nonneg (Int.mul_nonneg h1 h2) h3

/-- 定义 2C（常数场归零）：当骨架 C_AD^(2) = 0 时，C_AD^(3) = 0 -/
theorem adpc_v3_zero_of_constant (phi theta : Int) :
    adpcV3 0 phi theta = 0 := by
  simp [adpcV3]

/-- 定义 2C（纯单/双频正弦场归零）：跨频带相位相干 Φ_phase = 0 时，C_AD^(3) = 0 -/
theorem adpc_v3_zero_of_zero_phase (c2 theta : Int) :
    adpcV3 c2 0 theta = 0 := by
  simp [adpcV3]

/-- 定义 2C（瞬态湮灭归零）：扩散持久寿命 Θ_topo = 0 时，C_AD^(3) = 0 -/
theorem adpc_v3_zero_of_zero_topo (c2 phi : Int) :
    adpcV3 c2 phi 0 = 0 := by
  simp [adpcV3]

end ADTC.Complexity
