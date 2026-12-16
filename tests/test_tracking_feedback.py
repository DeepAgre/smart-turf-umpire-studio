import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from backend.server import TrackingFeedbackRequest, get_tracking_feedback, save_tracking_feedback


class TrackingFeedbackTests(unittest.TestCase):
    def test_review_persists_exact_source_model_and_trace_without_training(self):
        identifier = "a" * 32
        job = {"id": identifier, "video_id": "upload:clip.mp4", "model": "y26",
               "status": "finished", "checkpoint_sha256": "checkpoint-digest",
               "start_s": 1.0, "end_s": 6.0}
        original = Path.cwd()
        with TemporaryDirectory() as folder:
            os.chdir(folder)
            try:
                source = Path("clip.mp4")
                source.write_bytes(b"source clip")
                trace = Path("sessions/tracking_runs") / f"ball_track_{identifier}.tracks.jsonl"
                trace.parent.mkdir(parents=True)
                trace.write_text('{"frame": 1}\n', encoding="utf-8")
                with patch("backend.server.ball_tracking_status", return_value=job), \
                     patch("backend.server.view", return_value=SimpleNamespace(video_path=source)):
                    self.assertIsNone(get_tracking_feedback(identifier)["rating"])
                    record = save_tracking_feedback(identifier, TrackingFeedbackRequest(rating="good"))
                    self.assertEqual(record["rating"], "good")
                    self.assertEqual(record["model"], "y26")
                    self.assertEqual(record["checkpoint_sha256"], "checkpoint-digest")
                    self.assertEqual(len(record["trace_sha256"]), 64)
                    self.assertEqual(get_tracking_feedback(identifier)["rating"], "good")
                    updated = save_tracking_feedback(identifier, TrackingFeedbackRequest(
                        rating="needs_correction", note="Followed a reflection"))
                    self.assertEqual(updated["created_at"], record["created_at"])
                    self.assertEqual(updated["note"], "Followed a reflection")
                    self.assertEqual(json.loads(Path("sessions/tracking_feedback", f"{identifier}.json")
                                                .read_text())["rating"], "needs_correction")
            finally:
                os.chdir(original)


if __name__ == "__main__":
    unittest.main()
