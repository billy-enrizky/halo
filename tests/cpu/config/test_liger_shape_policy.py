"""The batch-1 Liger fallback is shape-aware and backend-aware."""

from halo.entrypoints.model_setup import liger_off_for_shape


def test_1k_batch_1_is_off_under_any_backend():
    assert liger_off_for_shape(max_length=1024, per_device_train_batch_size=1, attn_implementation="sdpa")
    assert liger_off_for_shape(max_length=1024, per_device_train_batch_size=1, attn_implementation="flash_attention_3")


def test_2k_batch_1_is_off_only_under_fa3():
    assert liger_off_for_shape(max_length=2048, per_device_train_batch_size=1, attn_implementation="flash_attention_3")
    assert not liger_off_for_shape(max_length=2048, per_device_train_batch_size=1, attn_implementation="sdpa")


def test_long_and_large_shapes_keep_liger():
    assert not liger_off_for_shape(max_length=4096, per_device_train_batch_size=1, attn_implementation="flash_attention_3")
    assert not liger_off_for_shape(max_length=2048, per_device_train_batch_size=8, attn_implementation="flash_attention_3")
    assert not liger_off_for_shape(max_length=None, per_device_train_batch_size=1, attn_implementation="flash_attention_3")
