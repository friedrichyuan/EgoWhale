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

## Optional L3 audit

Set `EGOWHALE_VLM_BASE_URL` to a video-capable OpenAI-compatible endpoint such as `http://127.0.0.1:8046/v1`. Set `EGOWHALE_VLM_API_KEY` if the endpoint requires authentication. The client uses `ffmpeg` to sample the composite at 4 fps and sends it together with the source task instruction. The endpoint must accept `video_url` data URLs, serve `Qwen/Qwen3.5-4B`, and preserve the supplied sampling. With the URL set, both single and batch runs request L3.

`action/quality.json` records `l1_pass`, cumulative `l1_l2_pass`, standalone `l3_pass`, and cumulative `l1_l2_l3_pass`. A `null` verdict means the check could not produce a verdict. Read `status` and `vlm.status` to distinguish unsupported or unscorable inputs, skipped L3, and endpoint errors. `keep` uses the L1+L2 decision when L3 is disabled and requires an L3 pass when L3 is enabled. Old reports, changed inputs, changed L3 enablement, and failed L3 requests are reevaluated on resume.
