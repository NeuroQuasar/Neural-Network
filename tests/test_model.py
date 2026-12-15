import unittest

import numpy as np

from neural_network import MLP


class MLPTests(unittest.TestCase):
    def test_learns_xor_with_tanh_hidden_layer(self):
        features = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
        targets = np.array([0, 1, 1, 0])
        model = MLP([2, 8, 1], hidden_activation="tanh", seed=7)

        history = model.fit(
            features, targets, epochs=2_000, learning_rate=0.1, batch_size=4
        )

        np.testing.assert_array_equal(model.predict(features), targets)
        self.assertLess(history["loss"][-1], 0.1)
        self.assertEqual(model.predict_proba(features).shape, (4, 1))
        self.assertEqual(model.evaluate(features, targets)["accuracy"], 1.0)

    def test_multiclass_accepts_class_indices_and_one_hot_targets(self):
        features = np.array([[1, 0], [0, 1], [-1, 0], [0, -1]], dtype=float)
        targets = np.array([0, 1, 2, 2])
        one_hot_targets = np.eye(3)[targets]
        model = MLP([2, 5, 3], seed=2)

        model.fit(features, targets, epochs=5, batch_size=4)
        metrics = model.evaluate(features, one_hot_targets)

        self.assertEqual(model.predict_proba(features).shape, (4, 3))
        self.assertGreaterEqual(metrics["accuracy"], 0.0)
        self.assertLessEqual(metrics["accuracy"], 1.0)

    def test_rejects_mismatched_features_and_targets(self):
        model = MLP([2, 1])

        with self.assertRaises(ValueError):
            model.predict(np.ones((3, 4)))
        with self.assertRaises(ValueError):
            model.fit(np.ones((3, 2)), np.array([0, 1]))
        with self.assertRaises(ValueError):
            MLP([2, 0, 1])


if __name__ == "__main__":
    unittest.main()
