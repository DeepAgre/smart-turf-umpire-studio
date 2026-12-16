from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
import json
import unittest
from unittest.mock import patch

from backend.server import BallTrackingRequest,TRACKING_MODELS,_run_ball_tracking


class KaggleCandidateTests(unittest.TestCase):
    def test_candidate_is_explicit_and_existing_default_is_preserved(self):
        payload={'video_id':'upload:flight.mp4','start_s':0,'end_s':1}
        self.assertEqual(BallTrackingRequest(**payload).model,'y26')
        self.assertEqual(BallTrackingRequest(**payload).color_mode,'any')
        self.assertEqual(BallTrackingRequest(**payload,color_mode='lime').color_mode,'lime')
        self.assertEqual(set(TRACKING_MODELS),{'y26','round8-best'})
        round8=BallTrackingRequest(**payload,model='round8-best')
        self.assertEqual(TRACKING_MODELS[round8.model],Path('results/ball_training/round8_20261215/weights/best.pt'))
        self.assertTrue(TRACKING_MODELS[round8.model].is_file())

    def test_worker_uses_matched_candidate_settings_and_persists_result(self):
        with TemporaryDirectory() as folder:
            output=Path(folder)/'candidate.mp4'
            settings=SimpleNamespace(ball_imgsz=1280,ball_conf=.15,device='cpu')
            for model in ('y26','round8-best'):
                with self.subTest(model=model):
                    job={'id':'candidate-test','model':model,'start_frame':10,'end_frame':40,
                         'color_mode':'any','small_ball_search':True,'trajectory_mode':'smooth'}
                    with patch('backend.server.track_clip',return_value={'tracked_frames':12}) as track, \
                         patch('backend.server.browser_video',return_value=output):
                        _run_ball_tracking(job,Event(),Path('flight.mp4'),Path('candidate.pt'),output,{'fps':30},settings)
                    self.assertEqual(track.call_args.args[6:9],(960,.10,'cpu'))
                    self.assertEqual(track.call_args.kwargs['color_mode'],'any')
                    self.assertEqual(job['status'],'finished')
                    persisted=json.loads((Path(folder)/'candidate-test.json').read_text())
                    self.assertEqual(persisted['model'],model)
                    self.assertEqual(persisted['tracked_frames'],12)
                    self.assertEqual(persisted['image_size'],960)
                    self.assertEqual(persisted['confidence'],.10)


if __name__=='__main__': unittest.main()
