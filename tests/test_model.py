import io
import os
import tempfile
import unittest
from contextlib import redirect_stdout

import numpy as np

from neural_network import MLP, Adam


class MLPTrainingTests(unittest.TestCase):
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

    def test_every_optimizer_learns_xor(self):
        features = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
        targets = np.array([0, 1, 1, 0])
        settings = {
            "sgd": {"learning_rate": 0.1, "momentum": 0.9},
            "rmsprop": {"learning_rate": 0.01},
            "adam": {"learning_rate": 0.01},
        }
        for name, kwargs in settings.items():
            with self.subTest(optimizer=name):
                model = MLP([2, 8, 1], hidden_activation="tanh", seed=3)
                model.fit(features, targets, epochs=500, optimizer=name, **kwargs)
                self.assertEqual(model.score(features, targets), 1.0)

    def test_multiclass_accepts_class_indices_and_one_hot_targets(self):
        features = np.array([[1, 0], [0, 1], [-1, 0], [0, -1]], dtype=float)
        targets = np.array([0, 1, 2, 2])
        one_hot_targets = np.eye(3)[targets]
        model = MLP([2, 5, 3], seed=2)

        model.fit(features, targets, epochs=300, learning_rate=0.1)

        self.assertEqual(model.predict_proba(features).shape, (4, 3))
        np.testing.assert_allclose(model.predict_proba(features).sum(axis=1), 1.0)
        self.assertEqual(
            model.evaluate(features, one_hot_targets),
            model.evaluate(features, targets),
        )
        self.assertEqual(model.score(features, targets), 1.0)

    def test_accepts_whole_number_float_and_column_class_labels(self):
        features = np.array([[1, 0], [0, 1], [-1, 0]], dtype=float)
        model = MLP([2, 3], seed=0)
        expected = model.evaluate(features, np.array([0, 1, 2]))

        self.assertEqual(model.evaluate(features, np.array([0.0, 1.0, 2.0])), expected)
        self.assertEqual(model.evaluate(features, np.array([[0], [1], [2]])), expected)

    def test_history_values_are_python_floats(self):
        model = MLP([2, 1], seed=0)
        history = model.fit(np.ones((4, 2)), np.array([0, 1, 0, 1]), epochs=2)

        for values in history.values():
            self.assertTrue(all(type(value) is float for value in values))

    def test_same_seed_gives_identical_training(self):
        features = np.random.default_rng(0).normal(size=(20, 3))
        targets = (features[:, 0] > 0).astype(int)

        first = MLP([3, 4, 1], seed=11).fit(features, targets, epochs=5, batch_size=4)
        second = MLP([3, 4, 1], seed=11).fit(features, targets, epochs=5, batch_size=4)

        self.assertEqual(first, second)

    def test_validation_history_and_early_stopping_restore_best_weights(self):
        rng = np.random.default_rng(0)
        features = rng.normal(size=(40, 2))
        targets = (features.sum(axis=1) > 0).astype(int)
        # Random validation labels: the validation loss soon stops improving.
        val_features = rng.normal(size=(20, 2))
        val_targets = rng.integers(0, 2, size=20)
        model = MLP([2, 16, 1], seed=0)

        history = model.fit(
            features,
            targets,
            epochs=500,
            learning_rate=0.1,
            optimizer="adam",
            validation_data=(val_features, val_targets),
            patience=5,
        )

        self.assertLess(len(history["loss"]), 500)
        self.assertEqual(
            set(history), {"loss", "accuracy", "val_loss", "val_accuracy"}
        )
        self.assertAlmostEqual(
            model.evaluate(val_features, val_targets)["loss"],
            min(history["val_loss"]),
        )

    def test_l2_shrinks_weights(self):
        rng = np.random.default_rng(1)
        features = rng.normal(size=(50, 4))
        targets = (features[:, 0] > 0).astype(int)

        plain = MLP([4, 8, 1], seed=5)
        plain.fit(features, targets, epochs=200, learning_rate=0.1)
        decayed = MLP([4, 8, 1], seed=5)
        decayed.fit(features, targets, epochs=200, learning_rate=0.1, l2=0.1)

        def norm(model):
            return sum(np.sum(w**2) for w in model.weights)

        self.assertLess(norm(decayed), norm(plain))

    def test_accepts_optimizer_instance(self):
        optimizer = Adam(learning_rate=0.05)
        model = MLP([2, 1], seed=0)

        model.fit(np.eye(2), np.array([0, 1]), epochs=3, optimizer=optimizer)

        self.assertEqual(optimizer.iterations, 3)

    def test_verbose_prints_progress(self):
        model = MLP([2, 1], seed=0)
        output = io.StringIO()
        with redirect_stdout(output):
            model.fit(np.eye(2), np.array([0, 1]), epochs=4, verbose=2)

        lines = output.getvalue().splitlines()
        self.assertEqual(len(lines), 2)
        self.assertTrue(lines[0].startswith("Epoch 2/4"))


class MLPGradientTests(unittest.TestCase):
    """Compare backpropagation with central finite differences."""

    def check_gradients(self, model, features, targets, l2=0.0):
        _, weight_grads, bias_grads = model.loss_and_gradients(features, targets, l2)
        epsilon = 1e-6
        groups = [(model._weights, weight_grads), (model._biases, bias_grads)]
        for parameters, gradients in groups:
            for parameter, gradient in zip(parameters, gradients):
                numeric = np.zeros_like(parameter)
                for index in np.ndindex(parameter.shape):
                    original = parameter[index]
                    parameter[index] = original + epsilon
                    plus = model.loss_and_gradients(features, targets, l2)[0]
                    parameter[index] = original - epsilon
                    minus = model.loss_and_gradients(features, targets, l2)[0]
                    parameter[index] = original
                    numeric[index] = (plus - minus) / (2 * epsilon)
                np.testing.assert_allclose(gradient, numeric, rtol=1e-5, atol=1e-7)

    def test_backpropagation_matches_finite_differences(self):
        rng = np.random.default_rng(0)
        features = rng.normal(size=(6, 3))
        binary_targets = rng.integers(0, 2, size=6)
        multiclass_targets = rng.integers(0, 4, size=6)

        for activation in ("relu", "leaky_relu", "tanh", "sigmoid"):
            for outputs, targets in ((1, binary_targets), (4, multiclass_targets)):
                for l2 in (0.0, 0.3):
                    with self.subTest(activation=activation, outputs=outputs, l2=l2):
                        model = MLP([3, 5, 4, outputs], activation, seed=1)
                        self.check_gradients(model, features, targets, l2)


class MLPInterfaceTests(unittest.TestCase):
    def test_properties_and_repr(self):
        model = MLP([3, 4, 2], hidden_activation="tanh")

        self.assertEqual(model.n_features, 3)
        self.assertEqual(model.n_classes, 2)
        self.assertEqual(MLP([3, 1]).n_classes, 2)
        self.assertEqual(model.n_parameters, 3 * 4 + 4 + 4 * 2 + 2)
        self.assertEqual(repr(model), "MLP(layer_sizes=[3, 4, 2], hidden_activation='tanh')")

    def test_weights_property_returns_copies(self):
        model = MLP([2, 1], seed=0)
        model.weights[0][...] = 99.0

        self.assertFalse(np.any(model.weights[0] == 99.0))

    def test_save_and_load_round_trip(self):
        model = MLP([3, 6, 4], hidden_activation="leaky_relu", seed=4)
        features = np.random.default_rng(2).normal(size=(5, 3))

        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "model.npz")
            model.save(path)
            restored = MLP.load(path)

        self.assertEqual(restored.layer_sizes, model.layer_sizes)
        self.assertEqual(restored.hidden_activation, "leaky_relu")
        np.testing.assert_array_equal(
            restored.predict_proba(features), model.predict_proba(features)
        )

    def test_rejects_invalid_arguments(self):
        model = MLP([2, 1])
        features = np.ones((2, 2))
        targets = np.array([0, 1])
        invalid_fits = [
            {"epochs": 0},
            {"epochs": 1.5},
            {"batch_size": True},
            {"learning_rate": "fast"},
            {"learning_rate": None},
            {"learning_rate": -1},
            {"optimizer": "lbfgs"},
            {"optimizer": "adam", "momentum": 0.9},
            {"momentum": 1.0},
            {"l2": -0.1},
            {"patience": 0},
            {"verbose": -1},
            {"validation_data": features},
        ]
        for kwargs in invalid_fits:
            with self.subTest(**{key: repr(value) for key, value in kwargs.items()}):
                with self.assertRaises(ValueError):
                    model.fit(features, targets, **kwargs)

        for layer_sizes in ([2], [2, 0, 1], [2, 1.5], [True, 1]):
            with self.assertRaises(ValueError):
                MLP(layer_sizes)
        for activation in ("softmax", ["relu"], None):
            with self.assertRaises(ValueError):
                MLP([2, 1], hidden_activation=activation)

    def test_rejects_invalid_features_and_targets(self):
        binary = MLP([2, 1])
        multiclass = MLP([2, 3])
        features = np.ones((3, 2))
        cases = [
            lambda: binary.predict(np.ones((3, 4))),
            lambda: binary.predict(np.ones(2)),
            lambda: binary.predict(np.empty((0, 2))),
            lambda: binary.predict([[1.0, np.nan]]),
            lambda: binary.predict([["a", "b"]]),
            lambda: binary.fit(features, np.array([0, 1])),
            lambda: binary.fit(features, np.array([0, 1, 2])),
            lambda: binary.fit(features, np.array(["a", "b", "c"])),
            lambda: multiclass.fit(features, np.array([0, 1, 3])),
            lambda: multiclass.fit(features, np.array([0.0, 1.5, 2.0])),
            lambda: multiclass.fit(features, [0, None, 1]),
            lambda: multiclass.fit(features, np.ones((3, 3))),
        ]
        for index, case in enumerate(cases):
            with self.subTest(case=index):
                with self.assertRaises(ValueError):
                    case()


if __name__ == "__main__":
    unittest.main()
