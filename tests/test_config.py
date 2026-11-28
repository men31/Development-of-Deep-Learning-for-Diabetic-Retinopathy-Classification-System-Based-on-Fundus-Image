import pytest

from dr_grading.config import TrainConfig, load_config


def test_config_rejects_invalid_models_and_dimensions():
    with pytest.raises(ValueError):
        TrainConfig(model="missing")
    with pytest.raises(ValueError):
        TrainConfig(batch_size=1)
    with pytest.raises(ValueError):
        TrainConfig(num_workers=-1)


def test_yaml_unknown_fields_fail(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("typo_in_option: 4\n")
    with pytest.raises(TypeError):
        load_config(path)
