import torch

from bhaasm.model.transformer import build_model


def test_forward_pass_shape():
    model = build_model("tiny_test", vocab_size=64)
    input_ids = torch.randint(0, 64, (2, 16))
    logits = model(input_ids)
    assert logits.shape == (2, 16, 64)
