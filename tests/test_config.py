from bhaasm.model.config import get_model_config


def test_tiny_config_is_small_and_valid():
    config = get_model_config("tiny_test")
    assert config.n_layer == 2
    assert config.n_embd % config.n_head == 0
    assert config.block_size <= 128


def test_mid_configs_exist_and_are_named_correctly():
    assert get_model_config("mid_33m").name == "mid_33m"
    assert get_model_config("mid_55m").name == "mid_55m"


def test_production_configs_2_2b_and_500m():
    cfg_500 = get_model_config("mid_500m")
    assert cfg_500.n_layer == 32 and cfg_500.n_embd == 1024

    cfg_2b = get_model_config("bhaasm_2_2b")
    assert cfg_2b.n_layer == 44
    assert cfg_2b.n_embd == 2048
    assert cfg_2b.n_head == 32
    assert cfg_2b.n_kv_head == 4
    assert cfg_2b.block_size == 8192
