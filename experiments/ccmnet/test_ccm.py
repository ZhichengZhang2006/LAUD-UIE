import unittest

import torch
from model import CCMNet, ColorCompensation, GLCA, Basic
from loss import gray_ssim


class Checks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(2)

    def test_compensation(self):
        cc = ColorCompensation()
        with torch.no_grad():
            cc.rb.weight.zero_()
            cc.rb.weight[:, :, 1, 1] = 1
            cc.rb.bias.zero_()
        x = torch.rand(2, 3, 13, 19)
        g = x[:, 1:2]
        expected = x + (g.mean((2, 3), True) - x.mean((2, 3), True)) * (1-x) * g
        torch.testing.assert_close(cc(x), expected)

    def test_attention(self):
        block = GLCA(48)
        for p in block.parameters():
            p.data.zero_()
        x = torch.rand(2, 48, 17, 31)
        torch.testing.assert_close(block(x), x*.25)

    def test_structure_and_gradients(self):
        net = CCMNet()
        self.assertEqual(sum(p.numel() for p in net.parameters()), 364914)
        for cls, n in ((ColorCompensation, 4), (Basic, 16), (GLCA, 10)):
            self.assertEqual(sum(isinstance(m, cls) for m in net.modules()), n)
        x = torch.rand(2, 3, 31, 45)
        y = net(x)
        self.assertEqual(x.shape, y.shape)
        y.square().mean().backward()
        for k, p in net.named_parameters():
            self.assertIsNotNone(p.grad, k)
            self.assertTrue(torch.isfinite(p.grad).all(), k)

    def test_ssim(self):
        x = torch.rand(2, 3, 32, 33)
        torch.testing.assert_close(gray_ssim(x, x), torch.ones(2))
        self.assertTrue((gray_ssim(x, 1-x) < 1).all())


if __name__ == "__main__":
    unittest.main()
