"""Automated regression tests for internship Tasks 2–4."""

import unittest

from task2_sentiment_classifier.sentiment_classifier import SentimentClassifier, demo_dataset, train_and_evaluate
from task3_pathfinding_agent.pathfinding import GridWorld, a_star, dijkstra, q_learning
from task4_object_detector.object_detector import ShapeObjectDetector, summarize_metrics, synthetic_frames


class SentimentClassifierTests(unittest.TestCase):
    def test_demo_trains_and_returns_three_class_metrics(self):
        model, result = train_and_evaluate(demo_dataset(), test_size=0.25)
        self.assertEqual(result.labels, ["negative", "neutral", "positive"])
        self.assertEqual(result.confusion.shape, (3, 3))
        self.assertGreaterEqual(result.macro_f1, 0.20)
        self.assertEqual(len(model.predict(["The experience was excellent"])), 1)

    def test_classifier_rejects_mismatched_data(self):
        with self.assertRaises(ValueError):
            SentimentClassifier().fit(["one"], ["positive", "negative"])


class PathfindingTests(unittest.TestCase):
    def setUp(self):
        self.grid, self.start, self.goal = GridWorld.from_ascii(
            """
            S....
            .###.
            ....G
            """
        )

    def test_a_star_and_dijkstra_find_equal_cost_paths(self):
        informed = a_star(self.grid, self.start, self.goal)
        uniform = dijkstra(self.grid, self.start, self.goal)
        self.assertTrue(informed.success)
        self.assertTrue(uniform.success)
        self.assertEqual(informed.steps, uniform.steps)
        self.assertLessEqual(informed.expanded_nodes, uniform.expanded_nodes)

    def test_q_learning_finds_a_path_on_small_grid(self):
        result = q_learning(self.grid, self.start, self.goal, episodes=1000, seed=7)
        self.assertTrue(result.success)
        self.assertEqual(result.path[0], self.start)
        self.assertEqual(result.path[-1], self.goal)

    def test_unreachable_goal_is_reported(self):
        grid = GridWorld(3, 3, {(0, 1), (1, 0), (1, 1), (1, 2), (2, 1)})
        result = a_star(grid, (0, 0), (2, 2))
        self.assertFalse(result.success)
        self.assertEqual(result.path, [])


class ObjectDetectorTests(unittest.TestCase):
    def test_synthetic_stream_produces_detections_and_tracks(self):
        detector = ShapeObjectDetector(min_area=400)
        metrics, _ = detector.process_frames(synthetic_frames(frame_count=4))
        self.assertEqual(len(metrics), 4)
        self.assertTrue(all(item.detection_count >= 2 for item in metrics))
        self.assertTrue(all(track_id > 0 for item in metrics for track_id in item.tracked_ids))
        summary = summarize_metrics(metrics)
        self.assertEqual(summary["frames"], 4)
        self.assertGreater(summary["unique_track_ids"], 0)

    def test_empty_frame_is_rejected(self):
        detector = ShapeObjectDetector()
        with self.assertRaises(ValueError):
            detector.preprocess(None)


if __name__ == "__main__":
    unittest.main()
