# <img alt="EgoWhale" src="assets/logo.jpg" height="44" align="top" /> EgoWhale

[Installation](docs/installation.md) | [Quick Start](#quick-start) | [Evaluation](docs/evaluation.md) | [Paper](https://arxiv.org/) | [License](LICENSE) <!-- TODO: link the EgoWhale paper once it has an arXiv ID. -->

**EgoWhale** is a modular, multi-embodiment synthesis pipeline that transforms egocentric human manipulation videos into physically consistent dual-arm robot demonstrations—from a single local clip to large-scale video corpora across multi-GPU clusters.

<p align="center">
  <img alt="EgoWhale multi-embodiment synthesis across Dual-Piper, ARX ACone, Dual-Franka, and Dual-UR5e" src="docs/preview.png" width="100%" />
</p>



The figure below illustrates EgoWhale's usage, parallel GPU/CPU architecture, and throughput/quality performance:

<p align="center">
  <img alt="EgoWhale usage, parallel GPU/CPU architecture, and end-to-end throughput" src="docs/overview.png" width="100%" />
</p>

## Quick Start

> [!NOTE]
> It takes two steps to run EgoWhale:
>
> 1. **Install EgoWhale and Setup Environment.** Clone the repository, create the Conda environment, and follow the [Installation Guide](docs/installation.md) to download vision weights and robot assets:
>    ```bash
>    git clone https://github.com/Agentic-Intelligence-Lab/EgoWhale.git
>    cd EgoWhale
>    conda env create -f environment.yml
>    conda activate egowhale
>    ```
>
> 2. **Run EgoWhale.** Choose between two workflows depending on whether your egocentric videos already come with 3D hand-pose annotations:
>
>    - **With hand annotations:** If your dataset provides paired hand-pose labels and videos, you can start synthesis directly. Choose **Single Episode & Stages** when testing on a single video or debugging individual pipeline steps, or **Run a Corpus** when processing large datasets across multiple GPUs.
>
>      | Mode | Description | Documentation |
>      | --- | --- | --- |
>      | **Single Episode & Stages** | Run one episode end-to-end or resume individual stages | [Single Stage Guide](docs/stages.md) |
>      | **Run a Corpus** | Dataset-scale synthesis across multi-GPU Ray pools, presets, and live telemetry | [Corpus Guide](docs/batch.md) |
>
>    - **Without hand annotations:** If you only have raw MP4 videos without hand labels, run the optional [Hand Reconstruction Guide](docs/hand_reconstruction.md) first to estimate camera parameters and 3D hand poses, then feed the generated annotation files into either annotated workflow above.

## Evaluation

Evaluated on **500** 48-frame (`30 FPS`) episodes per dataset across **EgoDex**, **TACO**, and **ViTRA**, EgoWhale achieves **>6×** to **~15×** higher end-to-end throughput than serial **Ego2Robot** under matched GPU budgets while preserving `L1`–`L3` demonstration quality (see [Evaluation & Benchmarks](docs/evaluation.md) for quality curation rates, node-level ablations, and hardware configs):

| Hardware Setup | Ego2Robot (Baseline) | EgoWhale | Speedup |
|---|---|---|---|
| **4× NVIDIA L20** | ~2–3 FPS | **~42–45 FPS** | **~15×** |
| **4× NVIDIA RTX 4090** | ~7–10 FPS | **~57–61 FPS** | **>6×** |
| **8× NVIDIA RTX 4090** | ~11–16 FPS | **~125–127 FPS**  | **>6×**  |

## Cite us

```bibtex
@misc{egowhale2026he,
  title        = {EgoWhale: High-Throughput Ego2Robot Data Synthesis},
  author       = {Qijun He and Youcheng Fang and Binghua Ren and Mingqi Yuan},
  year         = {2026},
  howpublished = {\url{https://github.com/Agentic-Intelligence-Lab/EgoWhale}},
}
```

## Acknowledgments

EgoWhale builds on many open-source projects, listed in [ACKNOWLEDGEMENTS.md](ACKNOWLEDGEMENTS.md). We thank their authors.

## License

EgoWhale is released under the [MIT License](LICENSE). 