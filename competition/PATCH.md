# The Halo-side change, as a patch

The `opt-meta` entry is a benchmark of one behaviour difference: the fused softcapped loss instead of the
stock head. Reaching it needs 68 lines in Halo, because the fused forward reads a property that raises on a
text-only batch. This page is the change a maintainer would review, kept separate from the benchmark so the
patch can be judged on its own.

## What breaks without it

Transformers 5.24.1 implements `image_hidden_states` on Muse Glimmer's output classes as
`self.image_outputs.pooler_output`. Liger's Muse Glimmer `lce_forward` reads it unconditionally. A text-only
batch has `image_outputs=None`, so the first fused forward raises before the loss is computed. Every
text-only Muse Glimmer run with `fused_linear_cross_entropy` on fails, which is why Halo had no working Muse
path rather than a slow one.

## The change

Three files, additive only.

- `halo/models/families/muse_glimmer.py` (new, 29 lines): makes the deprecated accessor return `None` when
  there are no image outputs, and keeps the pooled features when there are. Idempotent, marked, and applied
  to both output classes.
- `halo/model_loading/model_preparation.py` (+4): calls it for `model_type == "muse_glimmer"`, next to the
  Zaya, Inkling, Nemotron and other family patches.
- `tests/cpu/models/test_muse_glimmer_support.py` (new, 35 lines): covers the text-only case, the image case,
  and that Halo's Liger dispatch still resolves an applier that accepts `fused_linear_cross_entropy`.

## Why it is safe

- It changes an output property, not a forward pass. The value it returns for an image batch is the value the
  property returned before, and the value it returns for a text batch is what the property meant to return.
- It is keyed by `model_type`, so no other family reaches it.
- The dispatch test fails if a future change stops resolving the Muse applier, which is the failure that would
  silently train an unpatched model.
- The benchmark's parity check is independent evidence: native and fused losses differ by 0.00065 and LoRA
  gradients agree at cosine 0.999869 on the same batch.

## Verify

```bash
python -m pytest -q tests/cpu/models/test_muse_glimmer_support.py
python competition/bench/compare_muse.py --base e4048dd7cbbfbc71dacf58281fa0f9063675af9f --seq 8192 --repeats 3
python competition/bench/check_submission.py work
```

## The patch

```diff
diff --git a/halo/model_loading/model_preparation.py b/halo/model_loading/model_preparation.py
index b3da8dda..27518686 100755
--- a/halo/model_loading/model_preparation.py
+++ b/halo/model_loading/model_preparation.py
@@ -41,6 +41,7 @@ from halo.models.attention.selection import (
     verify_live_sinks_carried,
 )
 from halo.models.families.inkling2 import apply_inkling2_patches
+from halo.models.families.muse_glimmer import apply_muse_glimmer_patches
 from halo.models.families.nemotron_h import apply_nemotron_h_patches
 from halo.models.families.qwen4_exp.forwards import apply_qwen4_exp_patches, verify_qwen4_exp_patched
 from halo.models.families.zaya import apply_zaya_patches
@@ -193,6 +194,9 @@ def apply_family_patches(model_config, attn_implementation: str | None) -> str |
     # Else its router matmuls fp32 hidden states against the weight the run dtype cast to bf16.
     if model_type_matches(model_config, "inkling2"):
         apply_inkling2_patches()
+    # Liger's Muse Glimmer fused forward reads the deprecated image accessor, which raises on a text-only batch.
+    if model_type_matches(model_config, "muse_glimmer"):
+        apply_muse_glimmer_patches()
     # Else packed documents cross the Mamba scan, autocast runs its fp32 body in bf16, the trainer clamps a time step
     # no engine clamps, and Radio's layer scale trains a value no engine reads.
     if model_type_matches(model_config, "nemotron_h"):
diff --git a/halo/models/families/muse_glimmer.py b/halo/models/families/muse_glimmer.py
new file mode 100644
index 00000000..26ff5a60
--- /dev/null
+++ b/halo/models/families/muse_glimmer.py
@@ -0,0 +1,29 @@
+"""Muse Glimmer compatibility patches for text-only training.
+
+The released output classes expose ``image_hidden_states`` as a deprecated property that reads
+``image_outputs.pooler_output``. A text-only batch has no image outputs, so the property raises.
+Liger's Muse Glimmer fused forward reads that property, which makes text-only SFT fail after the
+model has loaded.
+"""
+
+from __future__ import annotations
+
+from transformers.models.muse_glimmer.modeling_muse_glimmer import (
+    MuseGlimmerCausalLMOutputWithPast,
+    MuseGlimmerModelOutputWithPast,
+)
+
+_PATCHED_ATTR = "_halo_text_only_image_hidden_states"
+
+
+def _image_hidden_states(self):
+    return None if self.image_outputs is None else self.image_outputs.pooler_output
+
+
+def apply_muse_glimmer_patches() -> None:
+    """Make the deprecated image accessor safe for a text-only batch. Idempotent."""
+    for output_class in (MuseGlimmerModelOutputWithPast, MuseGlimmerCausalLMOutputWithPast):
+        if getattr(output_class, _PATCHED_ATTR, False):
+            continue
+        output_class.image_hidden_states = property(_image_hidden_states)
+        setattr(output_class, _PATCHED_ATTR, True)
diff --git a/tests/cpu/models/test_muse_glimmer_support.py b/tests/cpu/models/test_muse_glimmer_support.py
new file mode 100644
index 00000000..f4a742d5
--- /dev/null
+++ b/tests/cpu/models/test_muse_glimmer_support.py
@@ -0,0 +1,35 @@
+"""Muse Glimmer text-only output compatibility and Liger applier resolution."""
+
+import inspect
+
+import torch
+from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerModelOutputWithPast
+
+from halo.models.families.muse_glimmer import apply_muse_glimmer_patches
+from tests.common.liger_appliers import liger_applier
+
+
+def test_text_only_output_reports_no_image_hidden_states():
+    apply_muse_glimmer_patches()
+    output = MuseGlimmerModelOutputWithPast(
+        last_hidden_state=torch.zeros(1, 2, 4),
+        image_outputs=None,
+    )
+    assert output.image_hidden_states is None
+
+
+def test_image_output_keeps_its_pooler_features():
+    apply_muse_glimmer_patches()
+    pooled = torch.ones(1, 3, 4)
+    output = MuseGlimmerModelOutputWithPast(
+        last_hidden_state=torch.zeros(1, 2, 4),
+        image_outputs=type("ImageOutput", (), {"pooler_output": pooled})(),
+    )
+    assert output.image_hidden_states is pooled
+
+
+def test_muse_glimmer_resolves_a_fused_loss_applier():
+    """A run asking for the fused loss must reach an applier that takes the flag, or it trains unpatched."""
+    applier = liger_applier("muse_glimmer")
+    assert applier is not None
+    assert "fused_linear_cross_entropy" in inspect.signature(applier).parameters
```
