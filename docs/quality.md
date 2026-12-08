# Quality curation

The calibrated evaluator supports dual Piper. Curate writes `unsupported_robot` for other embodiments, which remain available for synthesis.

## Setup and usage

In the EgoWhale environment, install the replay dependencies and make the reference implementation available on the Python path. The paper protocol was validated with MuJoCo 3.13.0.

```bash
python -m pip install -e '.[piper-qc]'
git clone https://github.com/www-Ye/ego2robot_blog.git thirdparty/ego2robot_blog
git -C thirdparty/ego2robot_blog checkout 244a4ee02f02b2e93e94a81f27963597e0815ce6
export PYTHONPATH="$PWD/thirdparty/ego2robot_blog${PYTHONPATH:+:$PYTHONPATH}"
MUJOCO_GL=egl bash scripts/curate.sh path/to/episode.hdf5 outputs/demo
```

Use the source HDF5 and same-stem MP4 from the synthesis run, with their original frame count and FPS. The output directory must contain `action/ik.npz`, `action/base.json`, and `visual/composite.mp4`; include `action/prefix.npz` when synthesis added approach frames. This setup also applies to full single-episode runs and Ray batches configured with `robot: piper`.

L1 replays the saved motion and checks tracking, cross-arm contacts, and robot-mask coverage. L2 checks consecutive L1-valid frames against the packaged thresholds calibrated on 400 EgoDex trajectories at 18 fps. A clip fails the cumulative L1+L2 check at 60% invalid frames or more.

`action/quality.json` records `l1_pass` and the cumulative `l1_l2_pass`. The `keep` field mirrors the cumulative verdict. Unsupported robots and episodes without usable hand references have a `null` verdict and a descriptive `status`. Curate recomputes reports from earlier protocols or when its inputs change.
