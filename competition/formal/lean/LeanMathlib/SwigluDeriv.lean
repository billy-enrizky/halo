/-
Formal proof of the two partial-derivative identities used by the Inkling-2-Mini
softcapped SwiGLU Triton backward (ghost Axon benchmark entry).

Eager reference forward, over Real:
  out(g,u) = (tanh(g/4) * 4) * sigmoid(g) * (tanh(u/25) * 25)
with sigmoid(x) = (1 + exp(-x))^{-1}.

Kernel backward (with upstream gradient dout):
  dgate = dout * b * ((1 - t_g^2) * s + a * s * (1 - s)),  a = 4 tanh(g/4)
  dup   = dout * a * s * (1 - t_u^2),                       b = 25 tanh(u/25)

We prove, as `deriv` equalities over Real:
  d/dg out = dgate with dout = 1
  d/du out = dup   with dout = 1
and the upstream-gradient versions d/dg (dout * out) = dout * dgate, etc.
-/
import Mathlib

noncomputable section

namespace HaloFormal

/-- Sigmoid used by the gate: `s(x) = (1 + exp(-x))^{-1}`. -/
def sigmoid (x : ℝ) : ℝ := (1 + Real.exp (-x))⁻¹

/-- Eager reference forward of the softcapped SwiGLU. -/
def swigluOut (g u : ℝ) : ℝ :=
  (Real.tanh (g / 4) * 4) * sigmoid g * (Real.tanh (u / 25) * 25)

/-- The kernel's `dgate` formula, including the upstream gradient `dout`. -/
def dgateKernel (dout g u : ℝ) : ℝ :=
  dout * (Real.tanh (u / 25) * 25) *
    ((1 - Real.tanh (g / 4) ^ 2) * sigmoid g +
      (Real.tanh (g / 4) * 4) * sigmoid g * (1 - sigmoid g))

/-- The kernel's `dup` formula, including the upstream gradient `dout`. -/
def dupKernel (dout g u : ℝ) : ℝ :=
  dout * (Real.tanh (g / 4) * 4) * sigmoid g * (1 - Real.tanh (u / 25) ^ 2)

/-- `d/dx tanh x = 1 - tanh x ^ 2`. -/
theorem hasDerivAt_tanh (x : ℝ) : HasDerivAt Real.tanh (1 - Real.tanh x ^ 2) x := by
  have h := (Real.hasDerivAt_sinh x).div (Real.hasDerivAt_cosh x) (Real.cosh_pos x).ne'
  have hval : (Real.cosh x * Real.cosh x - Real.sinh x * Real.sinh x) / Real.cosh x ^ 2
      = 1 - Real.tanh x ^ 2 := by
    have hc : Real.cosh x ≠ 0 := (Real.cosh_pos x).ne'
    rw [Real.tanh_eq_sinh_div_cosh x]
    field_simp
  have h' : HasDerivAt (Real.sinh / Real.cosh) (1 - Real.tanh x ^ 2) x :=
    h.congr_deriv hval
  have heq : Real.sinh / Real.cosh = Real.tanh := by
    funext y
    exact (Real.tanh_eq_sinh_div_cosh y).symm
  rwa [heq] at h'

/-- `d/dx sigmoid x = sigmoid x * (1 - sigmoid x)`. -/
theorem hasDerivAt_sigmoid (x : ℝ) :
    HasDerivAt sigmoid (sigmoid x * (1 - sigmoid x)) x := by
  have hneg : HasDerivAt (fun y : ℝ => -y) (-1) x := (hasDerivAt_id x).neg
  have hexp : HasDerivAt (fun y : ℝ => Real.exp (-y)) (Real.exp (-x) * (-1)) x :=
    (Real.hasDerivAt_exp (-x)).comp x hneg
  have hexp' : HasDerivAt (fun y : ℝ => Real.exp (-y)) (-Real.exp (-x)) x := by
    refine hexp.congr_deriv ?_
    ring
  have hden : HasDerivAt (fun y : ℝ => 1 + Real.exp (-y)) (-Real.exp (-x)) x :=
    hexp'.const_add 1
  have hne : (1 + Real.exp (-x)) ≠ 0 := by positivity
  have hinv := hden.inv hne
  have hval : -(-Real.exp (-x)) / (1 + Real.exp (-x)) ^ 2 =
      sigmoid x * (1 - sigmoid x) := by
    unfold sigmoid
    have h1 : (1 + Real.exp (-x)) ≠ 0 := by positivity
    field_simp
    ring
  show HasDerivAt sigmoid _ x
  exact hinv.congr_deriv hval

/-- `d/dg tanh(g/4) = (1 - tanh(g/4)^2) / 4`. -/
theorem hasDerivAt_tanh_div4 (g : ℝ) :
    HasDerivAt (fun x => Real.tanh (x / 4)) ((1 - Real.tanh (g / 4) ^ 2) / 4) g := by
  have h := (hasDerivAt_tanh (g / 4)).comp g ((hasDerivAt_id g).div_const 4)
  refine h.congr_deriv ?_
  ring

/-- `d/du tanh(u/25) = (1 - tanh(u/25)^2) / 25`. -/
theorem hasDerivAt_tanh_div25 (u : ℝ) :
    HasDerivAt (fun y => Real.tanh (y / 25)) ((1 - Real.tanh (u / 25) ^ 2) / 25) u := by
  have h := (hasDerivAt_tanh (u / 25)).comp u ((hasDerivAt_id u).div_const 25)
  refine h.congr_deriv ?_
  ring

/-- Kernel `dgate` is the partial derivative of the eager forward in `g`. -/
theorem hasDerivAt_swiglu_g (g u : ℝ) :
    HasDerivAt (fun x => swigluOut x u) (dgateKernel 1 g u) g := by
  have hA : HasDerivAt (fun x => Real.tanh (x / 4) * 4)
      (((1 - Real.tanh (g / 4) ^ 2) / 4) * 4) g :=
    (hasDerivAt_tanh_div4 g).mul_const 4
  have hS : HasDerivAt sigmoid (sigmoid g * (1 - sigmoid g)) g := hasDerivAt_sigmoid g
  have hB : HasDerivAt (fun _ : ℝ => Real.tanh (u / 25) * 25) 0 g := hasDerivAt_const g _
  have h1 : HasDerivAt (fun x => (Real.tanh (x / 4) * 4) * sigmoid x)
      ((((1 - Real.tanh (g / 4) ^ 2) / 4) * 4) * sigmoid g +
        (Real.tanh (g / 4) * 4) * (sigmoid g * (1 - sigmoid g))) g :=
    hA.mul hS
  have h2 : HasDerivAt
      (fun x => ((Real.tanh (x / 4) * 4) * sigmoid x) * (Real.tanh (u / 25) * 25))
      (((((1 - Real.tanh (g / 4) ^ 2) / 4) * 4) * sigmoid g +
        (Real.tanh (g / 4) * 4) * (sigmoid g * (1 - sigmoid g))) *
          (Real.tanh (u / 25) * 25) +
        ((Real.tanh (g / 4) * 4) * sigmoid g) * 0) g :=
    h1.mul hB
  show HasDerivAt (fun x => swigluOut x u) _ g
  refine h2.congr_deriv ?_
  unfold dgateKernel
  ring

/-- Kernel `dup` is the partial derivative of the eager forward in `u`. -/
theorem hasDerivAt_swiglu_u (g u : ℝ) :
    HasDerivAt (fun y => swigluOut g y) (dupKernel 1 g u) u := by
  have hB : HasDerivAt (fun y => Real.tanh (y / 25) * 25)
      (((1 - Real.tanh (u / 25) ^ 2) / 25) * 25) u :=
    (hasDerivAt_tanh_div25 u).mul_const 25
  have h := HasDerivAt.const_mul ((Real.tanh (g / 4) * 4) * sigmoid g) hB
  show HasDerivAt (fun y => swigluOut g y) _ u
  refine h.congr_deriv ?_
  unfold dupKernel
  ring

/-- `deriv` form: `d/dg out(g,u) = dgate` at unit upstream gradient. -/
theorem deriv_swiglu_g (g u : ℝ) :
    deriv (fun x => swigluOut x u) g = dgateKernel 1 g u :=
  (hasDerivAt_swiglu_g g u).deriv

/-- `deriv` form: `d/du out(g,u) = dup` at unit upstream gradient. -/
theorem deriv_swiglu_u (g u : ℝ) :
    deriv (fun y => swigluOut g y) u = dupKernel 1 g u :=
  (hasDerivAt_swiglu_u g u).deriv

/-- With an upstream gradient `dout`: `d/dg (dout * out) = dout * dgate`. -/
theorem deriv_swiglu_g_upstream (dout g u : ℝ) :
    deriv (fun x => dout * swigluOut x u) g = dgateKernel dout g u := by
  have h := (hasDerivAt_swiglu_g g u).const_mul dout
  rw [h.deriv]
  unfold dgateKernel
  ring

/-- With an upstream gradient `dout`: `d/du (dout * out) = dout * dup`. -/
theorem deriv_swiglu_u_upstream (dout g u : ℝ) :
    deriv (fun y => dout * swigluOut g y) u = dupKernel dout g u := by
  have h := (hasDerivAt_swiglu_u g u).const_mul dout
  rw [h.deriv]
  unfold dupKernel
  ring

end HaloFormal
