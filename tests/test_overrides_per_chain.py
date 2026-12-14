"""Per-chain allowlist for ``movieroll_overrides`` (#9).

A key that belongs to the other chain used to pass the allowlist, get stored, and be ignored by the pipeline
while the startup log printed it as applied. These tests pin the per-chain sets in both adapters, the error
that names the chain and the keys it reads, and the assembly path that raised ``KeyError`` instead.

Pure Python, no GPU, no checkpoints, no sglang / vllm installed.
"""

import json

import pytest

from sglang_movieroll.rolling import profiles as sglang_profiles
from vllm_omni_movieroll import profiles as vllm_profiles


# ----------------------------------------------------------------------------------------------
# the sets themselves
# ----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("module", [sglang_profiles, vllm_profiles])
def test_chain_sets_are_disjoint_and_cover_the_union(module):
    base = module.overridable_for("base")
    distilled = module.overridable_for("distilled")
    assert not (base & distilled) or (base & distilled) <= module._COMMON_OVERRIDABLE
    assert module.OVERRIDABLE == base | distilled


@pytest.mark.parametrize("module", [sglang_profiles, vllm_profiles])
def test_shared_keys_are_available_to_both_chains(module):
    for mode in ("base", "distilled"):
        assert "kv_recompute_threshold" in module.overridable_for(mode)


# ----------------------------------------------------------------------------------------------
# sglang: check_overrides / Chain.of
# ----------------------------------------------------------------------------------------------

def test_sglang_rejects_a_base_key_on_the_distilled_chain():
    with pytest.raises(ValueError) as excinfo:
        sglang_profiles.Chain.of("distilled", {"cfg_min": 2.0})
    message = str(excinfo.value)
    assert "cfg_min" in message
    assert "distilled" in message
    assert "other chain" in message


def test_sglang_rejects_a_distilled_key_on_the_base_chain():
    with pytest.raises(ValueError) as excinfo:
        sglang_profiles.Chain.of("base", {"context_noise": 0.3})
    message = str(excinfo.value)
    assert "context_noise" in message and "base" in message


def test_sglang_rejects_use_cfg_on_distilled():
    with pytest.raises(ValueError) as excinfo:
        sglang_profiles.Chain.of("distilled", {"use_cfg": False})
    assert "use_cfg" in str(excinfo.value)


def test_sglang_assembly_path_raises_value_error_not_key_error():
    """`Chain.overrides()` indexed the released profile and turned a cross-chain key into a bare KeyError."""
    with pytest.raises(ValueError) as excinfo:
        sglang_profiles.Chain.of("distilled", {"cfg_min": 2.0}).overrides()
    assert "cfg_min" in str(excinfo.value)


def test_sglang_chain_overrides_is_total():
    """Even a directly-built chain must not raise KeyError from `overrides()`."""
    profile = sglang_profiles.get_profile("distilled")
    profile["cfg_min"] = 2.0
    chain = sglang_profiles.Chain("distilled", profile)
    assert chain.overrides() == {"cfg_min": 2.0}


def test_sglang_accepts_keys_each_chain_reads():
    assert sglang_profiles.Chain.of("distilled", {"context_noise": 0.0}).overrides() == {"context_noise": 0.0}
    assert sglang_profiles.Chain.of("base", {"use_cfg": False}).overrides() == {"use_cfg": False}
    assert sglang_profiles.Chain.of("distilled", {"kv_recompute_threshold": 12}).overrides() == {
        "kv_recompute_threshold": 12
    }


def test_sglang_unknown_key_still_refused():
    with pytest.raises(ValueError) as excinfo:
        sglang_profiles.Chain.of("base", {"not_a_key": 1})
    assert "not_a_key" in str(excinfo.value)


def test_sglang_read_model_folder_still_reads_a_valid_folder(tmp_path):
    folder = tmp_path / "ckpt"
    folder.mkdir()
    (folder / "model.safetensors").write_bytes(b"")
    (folder / "config.json").write_text(
        json.dumps({"sampling_mode": "distilled", "context_noise": 0.0}), encoding="utf-8"
    )
    mode, overrides = sglang_profiles.read_model_folder(str(folder))
    assert mode == "distilled"
    assert overrides == {"context_noise": 0.0}


# ----------------------------------------------------------------------------------------------
# vllm-omni: load_settings / _apply_overrides
# ----------------------------------------------------------------------------------------------

def test_vllm_rejects_a_base_key_on_the_distilled_chain():
    with pytest.raises(ValueError) as excinfo:
        vllm_profiles.load_settings(
            {"sampling_mode": "distilled", "movieroll_overrides": {"cfg_min": 2.0}}
        )
    message = str(excinfo.value)
    assert "cfg_min" in message and "distilled" in message and "other chain" in message


def test_vllm_rejects_a_distilled_key_on_the_base_chain():
    with pytest.raises(ValueError) as excinfo:
        vllm_profiles.load_settings(
            {"sampling_mode": "base", "movieroll_overrides": {"context_noise": 0.1}}
        )
    message = str(excinfo.value)
    assert "context_noise" in message and "base" in message


def test_vllm_deploy_yaml_overrides_are_checked_per_chain():
    """The second un-revalidated path: the deploy YAML's ``model_config.movieroll_overrides``."""
    with pytest.raises(ValueError) as excinfo:
        vllm_profiles.load_settings(
            {"sampling_mode": "distilled"},
            {"movieroll_overrides": {"cfg_min": 2.0}},
        )
    assert "cfg_min" in str(excinfo.value)


def test_vllm_rejects_use_cfg_on_distilled():
    with pytest.raises(ValueError) as excinfo:
        vllm_profiles.load_settings(
            {"sampling_mode": "distilled", "movieroll_overrides": {"use_cfg": False}}
        )
    assert "use_cfg" in str(excinfo.value)


def test_vllm_accepts_keys_each_chain_reads():
    distilled = vllm_profiles.load_settings(
        {"sampling_mode": "distilled", "movieroll_overrides": {"context_noise": 0.0, "timestep_shift": 3.0}}
    )
    assert distilled.profile["context_noise"] == 0.0
    assert distilled.profile["timestep_shift"] == 3.0

    base = vllm_profiles.load_settings(
        {"sampling_mode": "base", "movieroll_overrides": {"flow_shift": 3.0, "use_cfg": False}}
    )
    assert base.profile["flow_shift"] == 3.0
    assert base.use_cfg is False


def test_vllm_read_model_folder_still_reads_a_valid_folder(tmp_path):
    folder = tmp_path / "ckpt"
    folder.mkdir()
    (folder / "model.safetensors").write_bytes(b"")
    folder.mkdir(exist_ok=True)
    (folder / "config.json").write_text(
        json.dumps({"sampling_mode": "distilled", "context_noise": 0.0}), encoding="utf-8"
    )
    mode, overrides = vllm_profiles.read_model_folder(str(folder))
    assert mode == "distilled"
    assert overrides == {"context_noise": 0.0}
