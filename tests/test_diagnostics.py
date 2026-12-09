import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
try:
    import torch
except ImportError:
    torch = None
try:
    import numpy as np
except ImportError:
    np = None


class DiagnosticTests(unittest.TestCase):
    @unittest.skipUnless(torch is not None, "optional: torch")
    def test_replacement_keeps_sh_gradient_only_for_active_selected_triangle(self):
        from utils.appearance_composition import selected_affine_base
        colors = torch.eye(3, requires_grad=True)
        tri = torch.tensor([[0, 1, 2]])
        w = torch.tensor([.5, .1, 1.], requires_grad=True)
        bary = torch.tensor([[.25, .5]]*3, requires_grad=True)
        rgb = selected_affine_base(tri, colors, torch.tensor([0, 0, -1]), w, bary, 1, 3)
        torch.testing.assert_close(rgb[:,0,0], torch.tensor([.125,.25,.125]))
        self.assertEqual(rgb[:,:,1:].count_nonzero().item(), 0)
        rgb.sum().backward()
        self.assertIsNone(w.grad)
        self.assertIsNone(bary.grad)
        torch.testing.assert_close(colors.grad[:,0], torch.tensor([.125,.25,.125]))

    @unittest.skipUnless(np is not None, "optional: numpy")
    def test_radial_spectrum_detects_frequency_and_ignores_sign(self):
        from crop_spectrum import radial_power
        x = np.cos(2*np.pi*np.arange(64)*8/64)
        a = np.broadcast_to(x, (3,64,64))
        power = radial_power(a,0,0,64)
        self.assertAlmostEqual(power.sum(),1.)
        self.assertEqual(power.argmax(),8)
        np.testing.assert_allclose(power,radial_power(-a,0,0,64))
        with self.assertRaises(ValueError):
            radial_power(a,2,0,64)
