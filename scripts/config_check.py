import os

from gui import console


def _as_list(value):
    if isinstance(value, list):
        return value
    return [value]


def _path_exists(config, path):
    resolved = config.resolve_path(path)
    return resolved, resolved is not None and os.path.exists(resolved)


class ConfigCheckResult:
    def __init__(self):
        self.errors = []
        self.warnings = []

    @property
    def ok(self):
        return not self.errors

    def add_error(self, message):
        self.errors.append(message)

    def add_warning(self, message):
        self.warnings.append(message)


def validate_stage_contracts(config, stage_manager):
    """Validate that configured stages can receive outputs from earlier stages."""
    result = ConfigCheckResult()
    produced = set()

    for index, stage_name in enumerate(stage_manager.stage_name_list):
        stage_class = stage_manager.available_stages[stage_name]
        required_inputs = stage_class.required_inputs(config)

        if index == 0:
            if stage_name != "load_events":
                input_data_file = config.get("Input", "input_data_file")
                if input_data_file in (None, "None"):
                    result.add_error(
                        f"Stage '{stage_name}' starts from saved data, but Input.input_data_file is not set."
                    )
            produced.update(getattr(stage_class, "OUTPUTS", []))
            continue

        missing = [key for key in required_inputs if key not in produced]
        if missing:
            result.add_error(
                f"Stage '{stage_name}' requires missing upstream keys: {missing}."
            )
        produced.update(getattr(stage_class, "OUTPUTS", []))

    return result


def validate_trigger_config(config):
    result = ConfigCheckResult()
    trigger_config = config.get("Simulation", "trigger_efficiency")
    statistical_info = trigger_config["statistical_info"]
    histogram_variable = statistical_info["histogram_variable"]
    use_classifier = trigger_config["use_classifier"]

    if histogram_variable == "bdt_output" and not use_classifier:
        result.add_error(
            "histogram_variable 'bdt_output' requires Simulation.trigger_efficiency.use_classifier: true."
        )
    if histogram_variable not in ("bdt_output", "hit_multiplicity"):
        result.add_error(
            f"Unsupported histogram_variable '{histogram_variable}'. Expected 'bdt_output' or 'hit_multiplicity'."
        )

    distance_to_evaluate = trigger_config["distance_to_evaluate"]
    number_of_interactions_to_evaluate = trigger_config["number_of_interactions_to_evaluate"]
    if distance_to_evaluate is not None and number_of_interactions_to_evaluate is not None:
        result.add_error(
            "Set only one of distance_to_evaluate or number_of_interactions_to_evaluate."
        )
    if distance_to_evaluate is None and number_of_interactions_to_evaluate is None:
        result.add_error(
            "Set either distance_to_evaluate or number_of_interactions_to_evaluate."
        )

    sn_channels = config.get("Simulation", "load_events", "sn_channels")
    spectra = config.get("Simulation", "trigger_efficiency", "physics", "supernova_spectra")
    for spectrum in _as_list(spectra):
        spec_type = spectrum.get("spec_type")
        if spec_type == "model_name":
            if len(sn_channels) != 1:
                result.add_error(
                    "spec_type 'model_name' is only supported for a single SN channel until channel-specific interaction numbers are defined."
                )
        elif spec_type == "pinching":
            interaction_numbers = spectrum.get("interaction_number_10kpc")
            if isinstance(interaction_numbers, dict):
                missing_channels = [channel for channel in sn_channels if channel not in interaction_numbers]
                if missing_channels:
                    result.add_error(
                        f"Pinching spectrum is missing interaction_number_10kpc entries for channels: {missing_channels}."
                    )
        else:
            result.add_error(f"Unsupported supernova spectrum type: {spec_type}.")

    return result


def validate_local_paths(config):
    result = ConfigCheckResult()

    detector = config.get("Detector", "type")
    aux_coordinate_dir = config.get("DataFormat", "aux_coordinate_dir")
    aux_data_dir = config.get("DataFormat", "aux_data_dir")
    geometry_version = config.get("Detector", "geometry_version")

    coordinate_file = "pdpos_vd1x8x14v5.dat" if detector == "VD" else "pdpos_hd1x2x6.dat"
    for label, path in {
        "coordinate file": os.path.join(aux_coordinate_dir, coordinate_file),
        "time profile": os.path.join(aux_data_dir, "TimeProfile.root"),
        "op distance array": os.path.join(aux_data_dir, f"op_distance_array_{detector}_{geometry_version}"),
        "op x distance array": os.path.join(aux_data_dir, f"op_x_distance_array_{detector}_{geometry_version}"),
        "op y distance array": os.path.join(aux_data_dir, f"op_y_distance_array_{detector}_{geometry_version}"),
        "op z distance array": os.path.join(aux_data_dir, f"op_z_distance_array_{detector}_{geometry_version}"),
    }.items():
        resolved, exists = _path_exists(config, path)
        if not exists:
            result.add_error(f"Missing local {label}: {resolved}")

    cross_section_cc = config.get("Simulation", "trigger_efficiency", "physics", "cross_section_cc_file")
    for label, path in {
        "CC cross-section file": cross_section_cc,
        "ES cross-section file": "../cross-sections/xsec_sg_es_total.txt",
    }.items():
        resolved, exists = _path_exists(config, path)
        if not exists:
            result.add_error(f"Missing local {label}: {resolved}")

    load_events = config.get("Simulation", "load_events")
    for label, paths in {
        "SN data directory": load_events["sn_data_dir"],
        "BG data directory": load_events["bg_data_dir"],
    }.items():
        for path in _as_list(paths):
            if path is None:
                continue
            if str(path).startswith("/eos/"):
                result.add_warning(f"{label} is on EOS and was not locally verified: {path}")
                continue
            resolved = config.resolve_path(path)
            if not os.path.isdir(resolved):
                result.add_warning(f"{label} does not exist locally: {resolved}")

    return result


def run_config_checks(config, stage_manager):
    checks = [
        ("stage contracts", validate_stage_contracts(config, stage_manager)),
        ("trigger settings", validate_trigger_config(config)),
        ("local paths", validate_local_paths(config)),
    ]

    errors = []
    warnings = []
    for _, result in checks:
        errors.extend(result.errors)
        warnings.extend(result.warnings)

    for warning in warnings:
        console.log(f"[yellow]Config warning:[/yellow] {warning}")
    for error in errors:
        console.log(f"[red]Config error:[/red] {error}")

    if errors:
        raise ValueError(f"Config check failed with {len(errors)} error(s).")

    console.log("[bold green]Config check passed.[/bold green]")
    return {"warnings": warnings, "errors": errors}
