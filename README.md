<div align="center">

<img alt="EgoWhale" src="assets/logo.jpg" width="140" />

# EgoWhale

[Installation](docs/installation.md) | [Quick Start](#quick-start) | [Single Stages](docs/stages.md) | [Corpus Batch](docs/batch.md) | [Hand Reconstruction](docs/hand_reconstruction.md) | [License](LICENSE)

</div>

**EgoWhale** is a modular, multi-embodiment synthesis pipeline that transforms egocentric human manipulation videos into physically consistent dual-arm robot demonstrations—from a single local clip to large-scale video corpora across multi-GPU clusters.

<p align="center">
  <img alt="EgoWhale multi-embodiment synthesis across Dual-Piper, ARX ACone, Dual-Franka, and Dual-UR5e" src="docs/preview.png" width="100%" />
</p>



## How EgoWhale Works

<p align="center">
  <img alt="EgoWhale usage, parallel GPU/CPU architecture, and end-to-end throughput" src="docs/overview.png" width="100%" />
</p>

## Quick Start

> [!NOTE]
> It takes two steps to run EgoWhale:
>
> 1. **Install EgoWhale and Setup Environment.** Clone the repository, create the Conda environment, and follow the [Installation Guide](docs/installation.md) to download vision weights and robot assets:
>    ```bash
>    git clone https://github.com/friedrichyuan/EgoWhale.git
>    cd EgoWhale
>    conda env create -f environment.yml
>    conda activate egowhale
>    ```
>
> 2. **Run EgoWhale.** Choose the path that matches your input data:
>
>    - **With hand annotations** :
>
>      | Mode | Description | Documentation |
>      | --- | --- | --- |
>      | **Single Episode & Stages** | Run one episode end-to-end or resume individual stages | [Single Stage Guide](docs/stages.md) |
>      | **Run a Corpus** | Dataset-scale synthesis across multi-GPU Ray pools, presets, and live telemetry | [Corpus Guide](docs/batch.md) |
>
>    - **Without hand annotations** : run the optional [Hand Reconstruction Guide](docs/hand_reconstruction.md) first to generate `hands_wilor.hdf5` annotations, then follow the annotated workflow above.

## Cite us

```bibtex
@misc{egowhale2026he,
  title        = {EgoWhale: High-Throughput Ego2Robot Data Synthesis},
  author       = {Qijun He and Youcheng Fang and Binghua Ren and Mingqi Yuan},
  year         = {2026},
  howpublished = {\url{https://github.com/friedrichyuan/EgoWhale}},
}
```

## Acknowledgments

EgoWhale builds on many open-source projects, listed in [ACKNOWLEDGEMENTS.md](ACKNOWLEDGEMENTS.md). We thank their authors.

## License

EgoWhale is released under the [MIT License](LICENSE). 