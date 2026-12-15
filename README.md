# <img alt="EgoWhale" src="assets/logo.jpg" height="44" align="top" /> EgoWhale

<p align="center">
  <img alt="EgoWhale inputs and outputs, parallel synthesis stages, and comparison with Ego2Robot" src="docs/overview.png" width="100%" />
</p>

**(a)** EgoWhale turns first-person videos and 3D hand poses into dual-arm robot demonstrations with synchronized video and joint actions. **(b)** It runs depth estimation, human removal, and robot motion synthesis in parallel while CPUs read and write data. **(c)** Across EgoDex, TACO, and ViTRA on eight RTX 4090 GPUs, EgoWhale processed **125–127 frames/s** compared with **11–16 frames/s** for serial Ego2Robot. The overall L3 semantic alignment pass rate was **88.0%** for EgoWhale and **86.5%** for Ego2Robot.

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

### Run the pipeline

Use an annotated EgoDex task directory containing matching HDF5 and MP4 pairs with identical frame counts, such as `0.hdf5` and `0.mp4`. Set these paths in the same shell. Each example reads the original inputs independently.

```bash
TASK=/absolute/path/to/egodex/test/use_rubiks_cube
EPISODE="$TASK/0.hdf5"
```

We set default that running on one node benchmark uses `CUDA_VISIBLE_DEVICES=0` and running on the system pipeline uses `CUDA_VISIBLE_DEVICES=0-7`.

Run 1 node with 1 episode:

```bash
bash scripts/node_bench.sh segment \
  --episodes "$EPISODE" --out outputs/demo_segment
```

Synthesize one episode (run full pipeline):

```bash
python -m egowhale "$EPISODE" outputs/demo_single --robot arx --inpaint-model sttn --no-approach
```

Synthesize multiple episodes:

```bash
bash scripts/batch.sh cfgs/8gpu_balanced.yaml --robot arx --episodes "$TASK" --out outputs
```

> [!NOTE]
> If you run multiple episodes for synthesis, you can prepare a text file for the `--episodes` argument, where each line contains the absolute path to an episode HDF5 file. 
> And make sure that each HDF5 file is accompanied by a corresponding MP4 file in the same directory and with the same base name.

## Repository Layout

```text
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

We thank the Ego2Robot authors for open-sourcing their synthesis pipeline and the dual-Piper evaluation protocol used in our comparison.
