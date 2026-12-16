<div align="center">

# <img alt="EgoWhale" src="assets/logo.jpg" height="44" align="top" /> EgoWhale

### EgoWhale: High-Throughput Ego2Robot Data Synthesis

Qijun He, Binghua Ren, Youcheng Fang, Mingqi Yuan

<p align="center">
  <a href=""><img src="https://img.shields.io/badge/arXiv-2612.xxxxx-b31b1b.svg" alt="arXiv"></a>&nbsp;
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License"></a>&nbsp;
</p>

<p align="center">
  <img alt="EgoWhale inputs and outputs, parallel synthesis stages, and comparison with Ego2Robot" src="docs/overview.png" width="100%" />
</p>

</div>

## Overview

Egocentric human-manipulation data has been widely used for robot task training. However, the graphical gap between human arms and robots has led to worse training performance. Ego2Robot has proposed a synthesis pipeline to convert human demonstrations into robot demonstrations, but its serial execution is incompatible with large-scale data synthesis.

This work presents **EgoWhale**, a high-throughput synthesis pipeline that activates all stages in parallel and processes data conversion concurrently (as shown in Figure(b) above).


## Quick Start

### Install EgoWhale

Use Ubuntu or Debian on x86-64 with Git, Conda, and an NVIDIA driver supporting CUDA 12.8 and EGL. The first two examples use one GPU. The batch example uses four.

```bash
git clone https://github.com/Agentic-Intelligence-Lab/EgoWhale.git
cd EgoWhale
conda env create -f environment.yml
conda activate egowhale
```

<details>
<summary><strong>Set up the vision models and ARX ACone meshes</strong> (A robot example)</summary>

Download SAM 3 and Cutie (repositories and weights).

```bash
mkdir -p thirdparty
git clone https://github.com/facebookresearch/sam3.git thirdparty/sam3
hf download facebook/sam3 sam3.pt --local-dir thirdparty/sam3/weights/sam3

git clone https://github.com/hkchengrex/Cutie.git thirdparty/cutie
curl -fL --create-dirs -o thirdparty/cutie/weights/cutie-base-mega.pth \
  https://github.com/hkchengrex/Cutie/releases/download/v1.0/cutie-base-mega.pth
```

Download STTN and Depth Anything 3 (repositories and weights). You also need to download the [STTN YouTube-VOS checkpoint](https://github.com/researchmm/STTN#completing-videos-using-pretrained-model) and save it as `thirdparty/sttn/checkpoints/sttn.pth`. 

```bash
git clone https://github.com/researchmm/STTN.git thirdparty/sttn

git clone https://github.com/ByteDance-Seed/Depth-Anything-3.git thirdparty/da3
hf download depth-anything/DA3-GIANT model.safetensors config.json --local-dir thirdparty/da3/weights/DA3-GIANT
```

Then install the robot meshes and check headless rendering. We provide an example for robot assets of ARX ACone (refer to `assets/robots/arx/`), and then run:

```bash
bash scripts/check_egl.sh
```

</details>

### Data preparation

Our pipeline uses egocentric human videos with hand annotations. An expected format of the dataset is to place the `MP4` video and `HDF5` annotation in the same directory, and use `episodes.txt` to list the absolute paths of all `HDF5` files, as shown below:

<details>
<summary>Click to expand</summary>

```text
datasets
├── pick-place
│   ├── 0.mp4
│   └── 0.hdf5
├── other-tasks
└── episodes.txt
----- inside episodes.txt -----
/absolute/path/to/datasets/pick-place/0.hdf5
/absolute/path/to/datasets/pick-place/1.hdf5
```
</details>

### Run the pipeline

We make default that running on a one-node benchmark uses `CUDA_VISIBLE_DEVICES=0` and running on the system pipeline uses `CUDA_VISIBLE_DEVICES=0-7`. We use the path example above to demonstrate the usage of EgoWhale.

Run 1 node with 1 episode:

```bash
bash scripts/node_bench.sh segment \
  --episodes "datasets/pick-place/0.hdf5" --out outputs/demo_segment
```

Synthesize one episode (run full pipeline):

```bash
python -m egowhale "datasets/pick-place/0.hdf5" outputs/demo_single --robot arx --inpaint-model sttn --no-approach
```

Synthesize multiple episodes:

```bash
bash scripts/batch.sh cfgs/8gpu_balanced.yaml --robot arx --episodes "datasets/episodes.txt" --out outputs
```


## Repository Structure

```text
EgoWhale/
├── egowhale/
│   ├── hand_reconstruction/   # Estimate hand poses from raw video
│   ├── action/                # Retarget hands, place robot bases, and solve IK
│   ├── visual/                # Remove humans, estimate depth, render, and composite
│   └── robots/                # Define robot geometry and kinematics
├── batch/                     # Schedule episodes across Ray workers
├── quality/                   # Check synthesized demonstrations
├── cfgs/                      # Multi-GPU presets
├── scripts/                   # Stage and benchmark entry points
├── tools/                     # Dataset preparation and performance analysis
├── tests/                     # Automated tests
└── docs/                      # Setup, workflows, and evaluation
```

We also provide the documents as follows to help you use EgoWhale:
- **Setup** &mdash; [Model weights and robot assets](docs/installation.md#step-3-clone-vision-models-and-download-weights) &middot; [Third-party projects](docs/third_party.md)
- **Synthesis** &mdash; [Raw video to hand poses](docs/hand_reconstruction.md) &middot; [Single episode and stages](docs/stages.md) &middot; [Multi-GPU batches](docs/batch.md)
- **Evaluation** &mdash; [Benchmark results](docs/evaluation.md) &middot; [Stage benchmarks](docs/node_bench.md) &middot; [System metrics](docs/system_metrics.md) &middot; [Quality checks](docs/quality.md)

## Cite Us

```bibtex
@misc{egowhale2026he,
  title        = {EgoWhale: High-Throughput Ego2Robot Data Synthesis},
  author       = {Qijun He and Youcheng Fang and Binghua Ren and Mingqi Yuan},
  year         = {2026},
  howpublished = {\url{https://github.com/Agentic-Intelligence-Lab/EgoWhale}},
}
```

## License

EgoWhale is released under the [MIT License](LICENSE).

## Acknowledgments

We thank the authors of [Ego2Robot](https://github.com/www-Ye/ego2robot_blog) for open-sourcing their synthesis pipeline and the dual-Piper evaluation protocol used in our comparison. We also thank all the third-party repos and assets listed in [third party list](docs/third_party.md) for enabling our high-throughput synthesis pipeline.
