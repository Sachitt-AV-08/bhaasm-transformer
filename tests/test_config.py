from bhaasm.model.config import get_model_config


def test_tiny_config_is_small_and_valid():
    config = get_model_config("tiny_test")
    assert config.n_layer == 2
    assert config.n_embd % config.n_head == 0
    assert config.block_size <= 128


def test_mid_configs_exist_and_are_named_correctly():
    assert get_model_config("mid_33m").name == "mid_33m"
    assert get_model_config("mid_55m").name == "mid_55m"
