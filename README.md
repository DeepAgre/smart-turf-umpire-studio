# Smart Turf Umpire Studio

A local web app for reviewing cricket deliveries from recorded turf video. Select a clip, calibrate the pitch, track the ball, inspect bounce candidates on exact source frames, and review the resulting no-ball decision. It also includes a frame annotation studio and scripts for preparing and evaluating new detector candidates.

This repository is a clean publication snapshot. It contains the current application code and **exactly two detector checkpoints**: the COCO sports-ball base and the Round 8 ball fine-tune. Recordings, annotations, saved calibrations, generated clips, and other experimental weights are excluded.

## Run locally

Requirements: Python 3.10 or later, Windows PowerShell, and enough disk space for the dependencies. The supplied model files are regular Git files; Git LFS is not required.

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\start_server.ps1
```

Open <http://127.0.0.1:8000/app/>. To change the port, run `.\start_server.ps1 -Port 8001`. Upload a recording in the app or place a supported video in `sessions/videos/`. The app creates local data directories as needed.

## Analyze a clip

1. Choose or upload a recording and select a short time range.
2. Capture a clear frame and calibrate the painted middle line, bowler side, release point, batsman point, and four pitch corners. Save the calibration.
3. Open **Tracking model and ball colour**. Choose **COCO sports-ball base** or **Round 8 colours**. The COCO base is the initial default; Round 8 is a candidate for comparison.
4. Click **Analyze selected clip**. The app saves the source-frame detections and a playable tracking overlay.
5. In **Bounce review**, inspect adjacent frames. Reject a false bounce or mark the correct frame and ground contact point. Select **Bowler delivery** only for the actual delivery; exclude fielding throws.

The bounce marker is inferred from a measured downward-to-upward turn in the ball track. It is not a separate learned bounce detector. A missed ball, bat deflection, reflection, full toss, or camera perspective can produce a wrong candidate. No-ball decisions use the saved pitch geometry and remain subject to source-frame review.

## Included checkpoints

| Selector | File | SHA-256 |
| --- | --- | --- |
| COCO sports-ball base | `models/yolo26s.pt` | `646f8bc3fe0a656803d95c294f7852321748cb29d13466a1af8862e2db384a1b` |
| Round 8 colours | `results/ball_training/round8_20261215/weights/best.pt` | `8dfc94b81ed115f6f6ebf674b7e5602fb85d1c95e23da8d180ec13b76923ab14` |

Round 8 was trained from the COCO checkpoint through a public-data stage and a turf-data stage. Its training lineage is in `results/ball_training/round8_20261215/weights/best.training.json`. On the reused Phoenix validation frames, the saved tracker comparison recorded correct ball observations in 67/79 frames for Round 8 and 41/79 for COCO, while Round 8 had false tracks in 2/17 ball-absent frames and COCO had 0/17. This reused set does not establish performance on new grounds or bounce accuracy. See [Round 8 evaluation](docs/round8_evaluation.md) and the included `comparison.json`.

The public training source was [NEW BALL TRACKING v1 on Roboflow Universe](https://universe.roboflow.com/cricket-ball-tracking-dataset/new-ball-tracking/dataset/1), listed as CC BY 4.0 by its publisher. This repository contains trained weights and the audit summary, not the public images or private turf footage.

This publication is released under the [GNU Affero General Public License v3.0](LICENSE). The YOLO26 checkpoints and the Ultralytics framework are subject to [Ultralytics' AGPL-3.0 or Enterprise license terms](https://docs.ultralytics.com/models/yolo26/). Review those terms before commercial deployment.

## Project layout

| Path | Purpose |
| --- | --- |
| `backend/` | FastAPI routes and annotation endpoints |
| `umpire/` | Detection, tracking, bounce estimation, calibration, decisions |
| `frontend/` | Studio and annotation pages |
| `data_prep/` | Training notebooks, dataset preparation, evaluation scripts |
| `tests/` | Unit and regression checks |
| `docs/` | Experiments and evaluation notes |
| `legacy_scripts/` | Earlier standalone experiments |
| `third_party/tracknet_v3/` | Pinned model definition and its original license |
| `models/` and `results/ball_training/round8_20261215/weights/` | The two included weight files |

Run the focused candidate checks with:

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_kaggle_candidate -v
```

This project is a prototype for human-reviewed analysis, not an official umpiring system. It has not been validated to make autonomous decisions across venues and camera views.
