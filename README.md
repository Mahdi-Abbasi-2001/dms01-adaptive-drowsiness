# DMS-01: adaptive, self-calibrating drowsiness detection from eye aspect ratio

Kerman Motor AI challenge, DMS-01 · Team Momentum (Mahdi Abbasi, Kimiya Yousefi). A label-free, safety-guarded self-calibrating drowsiness monitor
that runs on a CPU, using only the eye aspect ratio (EAR) stream.

## Requirements
Python 3.10+ (developed on 3.14). Runtime: `pip install -r requirements.txt`. Training, evaluation, demo build and report:
`pip install -r requirements-dev.txt`. No GPU is needed. The data file is expected at `data/dms01/eye_features.csv`.

## Run
```bash
python3 selftest.py                    # causality, never-suppress, bounds, forbidden inputs, timing (~2 min)
python3 run_eval.py --k 3 --pair-k 3   # full evaluation, D01-D12 + driver pairs -> results/full (~20 min on 8 cores)
python3 run_eval.py --quick            # fast check with k=1, no pair scenarios (~5 min)
python3 train.py --k 3                 # deployable model trained on all drivers -> models/
python3 make_demo.py --results results/full --step 5          # web app pages -> demo/index.html, demo/replay.html
python3 report/figures.py results/full && python3 report/build_report.py results/full   # report figures + Word/PDF (English + Persian)
python3 docs/build_docs.py             # technical documentation, paper, business plan (English + Persian, Word + PDF)
python3 eval_webcam.py data/webcam/*.csv   # real-world benchmark on recorded webcam sessions
python3 app_server.py                  # web app -> http://localhost:8800/
```

## Web app
Three pages share one design (light and dark):
- **Overview** (`/`): abstract, key results from the evaluation tables, architecture, limitations.
- **Dataset replay** (`/replay.html`): held-out drivers replayed frame by frame, with eyes drawn from the EAR, the two warning
  levels, the learned baseline and the adaptation events. Also opens directly from disk (no server needed).
- **Live test** (`/live.html`): your webcam. Face landmarks run in the browser with MediaPipe (same eye points and formula as
  the dataset); only EAR numbers reach the server, never video. The server runs the trained system incrementally (about
  0.13 s of CPU per 0.5 s update, results identical to the offline pipeline) and shows what it learned about your eyes, with
  and without adaptation. The browser also sends the head pitch: looking down (phone, dashboard) is treated as "eyes not
  measurable" and shown as a separate LOOKING DOWN warning instead of drowsiness (`dms01/headpose.py`; a live-only quality
  gate, not part of the benchmarked model). A recorder saves sessions as CSV (numbers only) for `eval_webcam.py`.

All pages are bilingual (Persian default, English) and work on phones. Public deployment: https://drowsiness.mahdidev.ir

All libraries and the face model are bundled in `demo/assets/`, so the app works without internet.

## Deployment
```bash
docker build -t dms01 .
docker run -p 8800:8800 dms01          # then http://localhost:8800/
```
- **Resources:** about 0.13 s of CPU per live user per 0.5 s, so 1 vCPU serves about 3–4 simultaneous live users; about 400 MB
  of memory plus about 50 MB per live session. No GPU. The overview and replay pages are static.
- **HTTPS:** browsers allow camera access only on `localhost` or HTTPS. For a public address, run the container behind an HTTPS
  reverse proxy, for example Caddy: `your.domain { reverse_proxy localhost:8800 }`.
- **Sessions:** each visitor gets an in-memory session (`--max-sessions`, default 8; idle sessions are dropped after `--idle`
  seconds, default 300). EAR values are never written to disk. `GET /api/health` reports status for monitoring.
- **Scaling:** sessions are independent, so several containers behind a load balancer with sticky sessions scale linearly.

## Layout
| Path | Content |
|---|---|
| `dms01/data.py` | Loading, stream and session construction (gaps re-inserted as missing frames) |
| `dms01/quality.py` | Validity mask, hold-last cleaning, quality score |
| `dms01/features.py` | Causal multi-scale EAR, blink and closure features; self-calibrated features; tail versions for live use |
| `dms01/calibrator.py` | Session self-calibration (open level from an EAR histogram, closed level from blink bottoms, population prior), rollback, driver-switch soft reset, returning-driver profile bank |
| `dms01/models.py` | LightGBM ensembles (bootstrap over streams) |
| `dms01/pipeline.py` | `DMSSystem`: static anchor + adaptive model, out-of-fold training, Platt calibration |
| `dms01/decision.py` | Uncertainty, Mondrian conformal sets, two-level warning state machine, eye-evidence rules |
| `dms01/live.py` | Incremental live inference for one webcam session |
| `dms01/headpose.py` | Head-pose quality gate for the live test (looking down = not measurable) |
| `eval_webcam.py` | Real-world benchmark on recorded webcam sessions |
| `report/`, `docs/` | Generators and outputs: technical report, technical documentation, paper, business plan (en / fa) |
| `dms01/scenarios.py`, `dms01/augment.py` | Test scenarios D01-D12 and training augmentation |
| `dms01/evaluate.py` | LODO and leave-two-drivers-out evaluation, metrics |
| `dms01/web/` | Page templates for the overview and the replay |
| `demo/` | Built web app (pages and bundled assets) |
| `app_server.py` | Multi-user web app server |
| `research_notes/`, `reports/` | Dataset audit, literature review and probe experiments |

## Rules compliance
- Labels, driver ID, scenario name, file name and absolute frame position are never model inputs (checked in `selftest.py`).
- All features are causal. Normalisation uses training drivers or the current driver's past frames only.
- No manual calibration, and no assumption that the driver starts alert.
- Every reported number comes from held-out drivers (leave-one-driver-out).
