import copy

import pytest

import config as cf
from config_check import validate_stage_contracts, validate_trigger_config
from stage_manager import StageManager
from stages import TriggerEfficiency


class FakeConfig:
    def __init__(self, data):
        self.data = data

    def get(self, *keys, default=None):
        value = self.data
        for key in keys:
            if key not in value:
                return default
            value = value[key]
        return value

    def resolve_path(self, path):
        return None if path in (None, "None") else path

    def resolve_path_value(self, value):
        if isinstance(value, dict):
            return {key: self.resolve_path(path) for key, path in value.items()}
        return self.resolve_path(value)


def trigger_config(histogram_variable="bdt_output", use_classifier=True, sn_channels=None, spectrum=None):
    if sn_channels is None:
        sn_channels = ["cc"]
    if spectrum is None:
        spectrum = {
            "spec_type": "pinching",
            "pinching_parameters": {"average_energy": 11.12, "alpha": 2.22},
            "interaction_number_10kpc": {"cc": 3000},
        }

    return FakeConfig(
        {
            "Stages": ["load_events", "clustering", "cluster_feature_extraction", "trigger_efficiency"],
            "Input": {"input_data_file": None},
            "Output": {
                "stages_with_saved_output_data": None,
                "output_data_file": None,
                "error_behavior": "kill",
            },
            "Simulation": {
                "load_events": {"sn_channels": sn_channels},
                "trigger_efficiency": {
                    "use_classifier": use_classifier,
                    "distance_to_evaluate": None,
                    "number_of_interactions_to_evaluate": [120],
                    "physics": {"supernova_spectra": spectrum},
                    "statistical_info": {"histogram_variable": histogram_variable},
                },
            },
        }
    )


def test_config_paths_and_optional_defaults():
    config = cf.Configurator.from_file("configs/default_config_vd.yaml")

    assert config.config_path.endswith("configs/default_config_vd.yaml")
    assert config.resolve_path("None") is None
    assert config.get("missing", "value", default="fallback") == "fallback"
    assert config.get("Output", "write_diagnostic_plots") is False


def test_trigger_efficiency_dynamic_required_inputs():
    no_bdt_config = trigger_config(histogram_variable="hit_multiplicity", use_classifier=False)
    with_bdt_config = trigger_config(histogram_variable="bdt_output", use_classifier=True)

    assert "hist_boosted_tree" not in TriggerEfficiency.required_inputs(no_bdt_config)
    assert "hist_boosted_tree" in TriggerEfficiency.required_inputs(with_bdt_config)


def test_stage_contracts_allow_no_bdt_hit_multiplicity_mode():
    config = trigger_config(histogram_variable="hit_multiplicity", use_classifier=False)
    stage_manager = StageManager(config, config.get("Stages"))

    result = validate_stage_contracts(config, stage_manager)

    assert result.errors == []


def test_stage_contracts_reject_bdt_output_without_bdt_stage():
    config = trigger_config(histogram_variable="bdt_output", use_classifier=True)
    stage_manager = StageManager(config, config.get("Stages"))

    result = validate_stage_contracts(config, stage_manager)

    assert any("hist_boosted_tree" in error for error in result.errors)


def test_trigger_config_rejects_invalid_no_classifier_bdt_output():
    config = trigger_config(histogram_variable="bdt_output", use_classifier=False)

    result = validate_trigger_config(config)

    assert any("bdt_output" in error for error in result.errors)


def test_model_name_spectra_are_single_channel_only():
    spectrum = {"spec_type": "model_name", "model_name": "GKVM"}
    multi_channel_config = trigger_config(sn_channels=["cc", "es"], spectrum=copy.deepcopy(spectrum))
    single_channel_config = trigger_config(sn_channels=["cc"], spectrum=copy.deepcopy(spectrum))

    assert validate_trigger_config(multi_channel_config).errors
    assert validate_trigger_config(single_channel_config).errors == []


def test_stage_manager_rejects_dead_placeholder_stage():
    config = trigger_config()

    with pytest.raises(ValueError, match="wtf"):
        StageManager(config, ["load_events", "wtf"])
