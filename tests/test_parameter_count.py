from bhaasm.model.parameter_count import estimate_parameters


def test_tiny_parameter_count_is_runnable_size():
    assert estimate_parameters("tiny_test") < 1_000_000


def test_mid_parameter_counts_are_larger_than_tiny():
    assert estimate_parameters("mid_33m") > estimate_parameters("tiny_test")
    assert estimate_parameters("mid_55m") > estimate_parameters("mid_33m")
