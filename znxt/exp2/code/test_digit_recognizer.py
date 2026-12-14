import unittest

import digit_recognizer as recognizer
import torch


class ConvolutionBackwardTest(unittest.TestCase):
    def test_cpu_backpropagates_through_both_models(self):
        torch.set_num_threads(4)
        torch.manual_seed(42)
        for spectral in (False, True):
            with self.subTest(spectral=spectral):
                model = recognizer.DigitNet(spectral)
                features = torch.randn(128, recognizer.BANDS, recognizer.FRAMES)
                model(features).sum().backward()
                for parameter in model.parameters():
                    self.assertIsNotNone(parameter.grad)
                    self.assertTrue(recognizer.np.isfinite(parameter.grad.numpy()).all())


if __name__ == '__main__':
    unittest.main()
