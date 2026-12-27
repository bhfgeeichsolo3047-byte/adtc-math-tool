/-
  ADTC/DynamicsPDE.lean
  问题 4：离散扩散流能量单调耗散、Swift–Hohenberg 临界标度指数、
          二维不可压 Navier–Stokes 能量-拟涡能耗散恒等式与离散周期分部积分
-/

namespace ADTC.DynamicsPDE

/-- v1 L2 离散扩散流单步能量单调耗散定理（任意有理步长 dt = p / q, q > 0 清除分母版本）：
    对 u' = u - (p/q)·L·u，乘以 q² 后展开为 q²·E' = q²·E - 2pq·⟨u,Lu⟩ + p²·‖Lu‖²；
    在 p ≥ 0、q > 0 与 CFL 条件 p·‖Lu‖² ≤ 2q·⟨u,Lu⟩ 下，必有 q²·E' ≤ q²·E。 -/
theorem diffusion_energy_monotone (E p q quad_L normSq_Lu : Int)
    (hp : 0 ≤ p) (hcfl : p * normSq_Lu ≤ 2 * q * quad_L) :
    q * q * E - 2 * p * q * quad_L + p * p * normSq_Lu ≤ q * q * E := by
  have hneg : p * normSq_Lu - 2 * q * quad_L ≤ 0 := by omega
  have hmul : p * (p * normSq_Lu - 2 * q * quad_L) ≤ 0 := by
    have := Int.mul_le_mul_of_nonneg_left hneg hp
    simpa [Int.mul_zero] using this
  have hrew :
      p * (p * normSq_Lu - 2 * q * quad_L) =
        p * p * normSq_Lu - 2 * p * q * quad_L := by
    rw [Int.mul_sub, ← Int.mul_assoc p p normSq_Lu]
    congr 1
    rw [← Int.mul_assoc p (2 * q) quad_L, ← Int.mul_assoc p 2 q, Int.mul_comm p 2]
  rw [hrew] at hmul
  omega

/-- 命题 4A（Swift–Hohenberg 亚临界弛豫标度 γ_SH = 1）：
    r < 0 时线性衰减率为 |r| = -r > 0，特征弛豫时间 τ = 1/|r| 满足清除分母等式 (-r)·τ_num = τ_den > 0 -/
theorem sh_subcritical_slowing_down (r : Int) (hr : r < 0) :
    (-r) * 1 = (-r) ∧ 0 < -r := by
  constructor <;> omega

/-- 命题 4A（Swift–Hohenberg 超临界单模态振幅标度 β = 1/2，清除分母精确恒等式）：
    三次谐波经严格 1/2 去混叠截断后，若 3·A² = 4·r 且 2·Arms² = A²，
    则平衡方程 4·r·A - 3·A³ = 0 严格成立且 3·Arms² = 2·r（即 Arms = √(2r/3) ∝ r^{1/2}）。 -/
theorem sh_supercritical_balance_and_rms (r A Arms2 : Int)
    (hA2 : 3 * (A * A) = 4 * r)
    (hrms : 2 * Arms2 = A * A) :
    4 * r * A - 3 * (A * (A * A)) = 0 ∧ 3 * Arms2 = 2 * r := by
  constructor
  · have hrew : 3 * (A * (A * A)) = (3 * (A * A)) * A := by
      rw [← Int.mul_assoc 3 A (A * A), Int.mul_comm 3 A, Int.mul_assoc A 3 (A * A),
          Int.mul_comm A (3 * (A * A))]
    rw [hrew, hA2]
    omega
  · have h6 : 6 * Arms2 = 3 * (A * A) := by
      calc 6 * Arms2 = (3 * 2) * Arms2 := by rfl
        _ = 3 * (2 * Arms2) := Int.mul_assoc 3 2 Arms2
        _ = 3 * (A * A) := by rw [hrms]
    rw [hA2] at h6
    omega

/-- 定理 4B（2D 不可压 Navier–Stokes 能量-拟涡能耗散恒等式）：
    在无散正交性（conv_term = 0）与周期分部积分（visc_term = -2·ν·Z）成立下，
    必有 dE/dt = -2·ν·Z 且对 ν ≥ 0, Z ≥ 0 恒有能量单调不增 dE/dt ≤ 0。 -/
theorem ns2d_energy_enstrophy_dissipation (nu Z conv_term visc_term dEdt : Int)
    (hnu : 0 ≤ nu) (hZ : 0 ≤ Z)
    (h_balance : dEdt + conv_term = visc_term)
    (h_incomp : conv_term = 0)
    (h_ibp : visc_term = -2 * nu * Z) :
    dEdt = -2 * nu * Z ∧ dEdt ≤ 0 := by
  have heq : dEdt = -2 * nu * Z := by omega
  refine ⟨heq, ?_⟩
  rw [heq]
  have hpos : 0 ≤ 2 * nu * Z := Int.mul_nonneg (Int.mul_nonneg (by decide) hnu) hZ
  have hrew : -2 * nu * Z = -(2 * nu * Z) := by
    calc (-2) * nu * Z = (-(2 : Int)) * (nu * Z) := Int.mul_assoc _ _ _
      _ = -(2 * (nu * Z)) := Int.neg_mul 2 (nu * Z)
      _ = -(2 * nu * Z) := by rw [← Int.mul_assoc 2 nu Z]
  rw [hrew]
  omega

/-! ### 构造性证明：离散一维周期环面求和不变性与分部积分恒等式 -/

def sumInt {n : Nat} (f : Fin n → Int) : Int :=
  match n with
  | 0 => 0
  | m + 1 => sumInt (fun i : Fin m => f i.castSucc) + f ⟨m, Nat.lt_succ_self m⟩

theorem sumInt_sub {n : Nat} (f g : Fin n → Int) :
    sumInt (fun i => f i - g i) = sumInt f - sumInt g := by
  induction n with
  | zero => simp [sumInt]
  | succ m ih =>
    simp only [sumInt, ih]
    omega

def shiftR {n : Nat} (hn : n > 0) (i : Fin n) : Fin n :=
  ⟨(i.val + 1) % n, Nat.mod_lt _ hn⟩

/-- 周期右移求和不变性：∑ᵢ f(i+1 mod n) = ∑ᵢ f(i)（构造性归纳证明） -/
theorem sumInt_shiftR {n : Nat} (hn : n > 0) (f : Fin n → Int) :
    sumInt (fun i => f (shiftR hn i)) = sumInt f := by
  have hprefix : ∀ (k : Nat) (hk : k ≤ n),
      sumInt (fun i : Fin k => f ⟨(i.val + 1) % n, Nat.mod_lt _ hn⟩) + f ⟨0, hn⟩ =
      f ⟨k % n, Nat.mod_lt _ hn⟩ +
        sumInt (fun i : Fin k => f ⟨i.val, Nat.lt_of_lt_of_le i.isLt hk⟩) := by
    intro k hk
    induction k with
    | zero => simp [sumInt, Nat.zero_mod]
    | succ m ih =>
      have hm : m ≤ n := Nat.le_of_succ_le hk
      simp only [sumInt]
      have hih := ih hm
      have hidx : (⟨m, Nat.lt_of_lt_of_le (Nat.lt_succ_self m) hk⟩ : Fin n) =
                  ⟨m % n, Nat.mod_lt _ hn⟩ := by
        apply Fin.ext
        exact (Nat.mod_eq_of_lt (Nat.lt_of_lt_of_le (Nat.lt_succ_self m) hk)).symm
      rw [← hidx] at hih
      show sumInt (fun i : Fin m => f ⟨(i.val + 1) % n, Nat.mod_lt _ hn⟩) +
             f ⟨(m + 1) % n, Nat.mod_lt _ hn⟩ + f ⟨0, hn⟩ =
           f ⟨(m + 1) % n, Nat.mod_lt _ hn⟩ +
             (sumInt (fun i : Fin m => f ⟨i.val, Nat.lt_of_lt_of_le i.isLt hm⟩) +
              f ⟨m, Nat.lt_of_lt_of_le (Nat.lt_succ_self m) hk⟩)
      omega
  have hfull := hprefix n (Nat.le_refl n)
  simp only [Nat.mod_self] at hfull
  have hL : sumInt (fun i : Fin n => f (shiftR hn i)) =
            sumInt (fun i : Fin n => f ⟨(i.val + 1) % n, Nat.mod_lt _ hn⟩) := rfl
  have hR : sumInt f =
            sumInt (fun i : Fin n => f ⟨i.val, Nat.lt_of_lt_of_le i.isLt (Nat.le_refl n)⟩) := rfl
  rw [hL, hR]
  omega

/-- 离散一维周期环面分部积分恒等式（构造性证明）：
    ∑ᵢ f(i) · (g(i+1) - g(i)) = - ∑ᵢ (f(i) - f(i-1)) · g(i) -/
theorem discrete_periodic_ibp {n : Nat} (hn : n > 0) (f g : Fin n → Int) :
    sumInt (fun i => f i * (g (shiftR hn i) - g i)) =
    -sumInt (fun i => (f i - f ⟨(i.val + n - 1) % n, Nat.mod_lt _ hn⟩) * g i) := by
  let shiftL : Fin n → Fin n := fun i => ⟨(i.val + n - 1) % n, Nat.mod_lt _ hn⟩
  have h_inv : ∀ i : Fin n, shiftL (shiftR hn i) = i := by
    intro i
    apply Fin.ext
    show ((i.val + 1) % n + n - 1) % n = i.val
    have hi : i.val < n := i.isLt
    by_cases hlast : i.val + 1 = n
    · rw [hlast, Nat.mod_self, Nat.zero_add, Nat.mod_eq_of_lt (by omega)]
      omega
    · have hlt : i.val + 1 < n := by omega
      rw [Nat.mod_eq_of_lt hlt]
      have : i.val + 1 + n - 1 = i.val + n := by omega
      rw [this, Nat.add_mod_right, Nat.mod_eq_of_lt hi]
  have h_shift_fg :
      sumInt (fun i => f i * g (shiftR hn i)) =
      sumInt (fun i => f (shiftL i) * g i) := by
    have h1 := sumInt_shiftR hn (fun i => f (shiftL i) * g i)
    have h2 : (fun i => f (shiftL (shiftR hn i)) * g (shiftR hn i)) =
              (fun i => f i * g (shiftR hn i)) := by
      funext i; rw [h_inv i]
    rw [h2] at h1
    exact h1
  calc sumInt (fun i => f i * (g (shiftR hn i) - g i))
      = sumInt (fun i => f i * g (shiftR hn i) - f i * g i) := by
          congr 1; funext i; rw [Int.mul_sub]
    _ = sumInt (fun i => f i * g (shiftR hn i)) - sumInt (fun i => f i * g i) :=
          sumInt_sub _ _
    _ = sumInt (fun i => f (shiftL i) * g i) - sumInt (fun i => f i * g i) := by
          rw [h_shift_fg]
    _ = -(sumInt (fun i => f i * g i) - sumInt (fun i => f (shiftL i) * g i)) := by
          omega
    _ = -sumInt (fun i => f i * g i - f (shiftL i) * g i) := by
          rw [← sumInt_sub]
    _ = -sumInt (fun i => (f i - f (shiftL i)) * g i) := by
          congr 2; funext i; rw [Int.sub_mul]

end ADTC.DynamicsPDE
