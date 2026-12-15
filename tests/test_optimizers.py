import unittest

import numpy as np

from neural_network import SGD, Adam, RMSProp
from neural_network.optimizers import make_optimizer


class OptimizerTests(unittest.TestCase):
    def minimize(self, optimizer, steps=2_000):
        # f(p) = ||p - target||^2 has gradient 2 * (p - target).
        target = np.array([3.0, -2.0, 0.5])
        parameter = np.zeros(3)
        for _ in range(steps):
            optimizer.step([parameter], [2.0 * (parameter - target)])
        return parameter, target

    def test_optimizers_minimize_a_quadratic(self):
        optimizers = [
            SGD(learning_rate=0.1),
            SGD(learning_rate=0.05, momentum=0.9),
            SGD(learning_rate=0.05, momentum=0.9, nesterov=True),
            RMSProp(learning_rate=0.01),
            Adam(learning_rate=0.05),
        ]
        for optimizer in optimizers:
            with self.subTest(optimizer=repr(optimizer)):
                parameter, target = self.minimize(optimizer)
                np.testing.assert_allclose(parameter, target, atol=1e-2)

    def test_plain_sgd_step(self):
        parameter = np.array([1.0, 2.0])
        SGD(learning_rate=0.5).step([parameter], [np.array([1.0, -2.0])])

        np.testing.assert_allclose(parameter, [0.5, 3.0])

    def test_first_adam_step_has_learning_rate_magnitude(self):
        parameter = np.zeros(2)
        Adam(learning_rate=0.1).step([parameter], [np.array([5.0, -0.01])])

        np.testing.assert_allclose(parameter, [-0.1, 0.1], rtol=1e-5)

    def test_reset_clears_state(self):
        optimizer = Adam()
        optimizer.step([np.zeros(1)], [np.ones(1)])
        optimizer.reset()

        self.assertEqual(optimizer.iterations, 0)
        optimizer.step([np.zeros(3)], [np.ones(3)])

    def test_make_optimizer(self):
        self.assertIsInstance(make_optimizer("SGD"), SGD)
        self.assertEqual(make_optimizer("sgd", 0.2, 0.5).momentum, 0.5)
        self.assertIsInstance(make_optimizer("rmsprop"), RMSProp)
        existing = Adam()
        self.assertIs(make_optimizer(existing), existing)

    def test_rejects_invalid_settings(self):
        invalid = [
            lambda: SGD(learning_rate=0),
            lambda: SGD(momentum=-0.1),
            lambda: SGD(nesterov=True),
            lambda: Adam(beta1=1.0),
            lambda: RMSProp(rho=0.0),
            lambda: Adam(epsilon=float("nan")),
            lambda: SGD().step([np.zeros(1)], []),
        ]
        for index, case in enumerate(invalid):
            with self.subTest(case=index):
                with self.assertRaises(ValueError):
                    case()


if __name__ == "__main__":
    unittest.main()
