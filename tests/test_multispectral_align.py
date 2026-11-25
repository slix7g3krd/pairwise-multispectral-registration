import pytest
import imaging.multispectral_align as mod

CASES = [
    ("distortion_aware_register", (1,)),
    ("band_joint_gain", (1,)),
    ("metadata_band_map", (1,)),
    ("strip_joint_balance", (1,)),
    ("global_statistics", (1,)),
    ("cache_key_band_combo", (1,)),
    ("load_multispectral", (1,)),
    ("register_bands", (1,)),
    ("compose_false_color", (1,)),
    ("present_ms", (1,)),
    ("validate_ms", (1,)),
    ("metrics_ms", (1,)),
    ("audit_ms", (1,)),
    ("fallback_ms", (1,)),
    ("determinism_ms", (1,)),
]

@pytest.mark.parametrize("fn_name,args", CASES)
def test_contract(fn_name, args):
    fn = getattr(mod, fn_name)
    assert fn(*args) is not None
