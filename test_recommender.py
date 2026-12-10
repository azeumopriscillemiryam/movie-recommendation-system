
import unittest
import numpy as np

from recommender import MovieRecommender


class TestRecommender(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.rec = MovieRecommender()

    def test_model_loaded(self):
        self.assertGreater(
            len(self.rec.user_index), 0
        )

    def test_recommendation_count(self):
        result = self.rec.recommend(1, top_n=10)

        self.assertEqual(len(result), 10)

    def test_rating_range(self):
        for method in [
            "popularity",
            "user_based",
            "item_based",
            "svd"
        ]:
            predictions = self.rec.predict_all(1, method)

            self.assertTrue(
                np.all(predictions >= 0.5)
            )

            self.assertTrue(
                np.all(predictions <= 5)
            )

    def test_no_duplicate_movies(self):
        result = self.rec.recommend(1)

        self.assertFalse(
            result["movieId"].duplicated().any()
        )

    def test_unknown_user(self):
        result = self.rec.recommend(99999)

        self.assertEqual(len(result), 10)

    def test_ranking(self):
        result = self.rec.recommend(1)

        self.assertTrue(
            result["predicted_rating"]
            .is_monotonic_decreasing
        )

    def test_exclude_rated_movies(self):
        result = self.rec.recommend(1)

        user_index = self.rec.user_index[1]

        rated = self.rec.model["movie_ids"][
            self.rec.model["observed"][user_index]
        ]

        self.assertFalse(
            set(result["movieId"]) & set(rated)
        )

    def test_all_algorithms(self):
        for method in [
            "popularity",
            "user_based",
            "item_based",
            "svd"
        ]:
            result = self.rec.recommend(
                25,
                method=method
            )

            self.assertEqual(len(result), 10)


if __name__ == "__main__":
    unittest.main()
