import torch

from hyvideo.modules.attenion import get_cu_seqlens


def test_cu_seqlens_uses_text_mask_device():
    mask = torch.tensor([[1, 1, 0], [1, 0, 0]], dtype=torch.bool, device="cpu")
    lengths = get_cu_seqlens(mask, img_len=4)
    expected = torch.tensor([0, 6, 7, 12, 14], dtype=torch.int32, device=mask.device)
    torch.testing.assert_close(lengths, expected)
