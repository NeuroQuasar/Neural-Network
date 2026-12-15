import unittest

import numpy as np

from neural_network import (
    StandardScaler,
    make_spirals,
    make_xor,
    one_hot,
    train_test_split,
)


class TrainTestSplitTests(unittest.TestCase):
    def test_split_sizes_and_alignment(self):
        X = np.arange(20).reshape(10, 2)
        y = np.arange(10)

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, seed=0)

        self.assertEqual((len(X_train), len(X_test)), (7, 3))
        np.testing.assert_array_equal(X_train[:, 0] // 2, y_train)
        np.testing.assert_array_equal(X_test[:, 0] // 2, y_test)
        self.assertEqual(sorted(np.concatenate([y_train, y_test])), list(range(10)))

    def test_integer_test_size_and_no_shuffle(self):
        X = np.arange(10).reshape(5, 2)
        y = np.arange(5)

        _, X_test, _, y_test = train_test_split(X, y, test_size=2, shuffle=False)

        np.testing.assert_array_equal(y_test, [0, 1])

    def test_stratified_split_preserves_class_proportions(self):
        y = np.array([0] * 80 + [1] * 20)
        X = np.arange(100).reshape(100, 1)

        _, _, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=True, seed=3)

        self.assertEqual(len(y_test), 25)
        self.assertEqual(int(np.sum(y_test == 1)), 5)
        self.assertEqual(int(np.sum(y_train == 1)), 15)

    def test_rejects_invalid_arguments(self):
        X = np.ones((4, 2))
        y = np.zeros(4)
        for kwargs in ({"test_size": 0.0}, {"test_size": 4}, {"test_size": "half"}):
            with self.assertRaises(ValueError):
                train_test_split(X, y, **kwargs)
        with self.assertRaises(ValueError):
            train_test_split(X, np.zeros(3))


class StandardScalerTests(unittest.TestCase):
    def test_scales_to_zero_mean_unit_variance(self):
        X = np.array([[1.0, 10.0, 5.0], [3.0, 30.0, 5.0], [5.0, 50.0, 5.0]])
        scaler = StandardScaler()

        scaled = scaler.fit_transform(X)

        np.testing.assert_allclose(scaled.mean(axis=0), 0.0, atol=1e-12)
        np.testing.assert_allclose(scaled.std(axis=0), [1.0, 1.0, 0.0])
        np.testing.assert_allclose(scaler.inverse_transform(scaled), X)

    def test_requires_fit_and_matching_width(self):
        with self.assertRaises(ValueError):
            StandardScaler().transform(np.ones((2, 2)))
        scaler = StandardScaler().fit(np.ones((2, 2)))
        with self.assertRaises(ValueError):
            scaler.transform(np.ones((2, 3)))


class EncodingAndDatasetTests(unittest.TestCase):
    def test_one_hot(self):
        np.testing.assert_array_equal(
            one_hot(np.array([2, 0])), [[0, 0, 1], [1, 0, 0]]
        )
        self.assertEqual(one_hot(np.array([0]), n_classes=4).shape, (1, 4))
        with self.assertRaises(ValueError):
            one_hot(np.array([0, 3]), n_classes=3)
        with self.assertRaises(ValueError):
            one_hot(np.array([0.5]))

    def test_make_spirals(self):
        X, y = make_spirals(n_per_class=10, n_classes=4, seed=0)

        self.assertEqual(X.shape, (40, 2))
        np.testing.assert_array_equal(np.bincount(y), [10, 10, 10, 10])
        X_again, _ = make_spirals(n_per_class=10, n_classes=4, seed=0)
        np.testing.assert_array_equal(X, X_again)

    def test_make_xor(self):
        X, y = make_xor(n_samples=100, noise=0.0, seed=0)

        expected = np.logical_xor(X[:, 0] > 0.5, X[:, 1] > 0.5).astype(int)
        np.testing.assert_array_equal(y, expected)


if __name__ == "__main__":
    unittest.main()
