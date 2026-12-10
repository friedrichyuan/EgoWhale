# Installation

After cloning this repository, you can follow this guide to set up the environment, prepare thirdparty models, and run the default **ARX ACone + STTN** pipeline on Linux with an annotated HDF5/MP4 pair.

If you already have an annotated pair, skip Step 5. That step prepares WiLoR for hand reconstruction from MP4 files without hand annotations.

## Step 1. Install EgoWhale

You need Conda, Git, and an NVIDIA driver that supports CUDA 12.8 and provides EGL for headless MuJoCo rendering. If `conda` is missing, install [Miniforge](https://github.com/conda-forge/miniforge#install) and open a new shell.

```bash
git clone https://github.com/friedrichyuan/EgoWhale.git
cd EgoWhale
```

On Ubuntu or Debian, if the system GL loader is missing, run `sudo apt-get install libegl1 libgl1 libglvnd0`.

> [!NOTE]
> **Run Steps 2–6 from the `EgoWhale/` directory, where `environment.yml` is located.** All relative paths below are relative to that directory.

## Step 2. Environment Setup

```bash
conda env create -f environment.yml
conda activate egowhale
```

[`environment.yml`](../environment.yml) installs Python 3.12, CUDA 12.8, PyTorch, MuJoCo, Ray, the pinned cuRobo revision, and EgoWhale itself. In each new shell, run `conda activate egowhale`. cuRobo searches the active Conda environment and installed NVIDIA packages for CUDA.

## Step 3. Install model code and download weights

**Clone the model code under `thirdparty/`.**

```bash
mkdir -p thirdparty
git clone https://github.com/facebookresearch/sam3.git thirdparty/sam3
git clone https://github.com/researchmm/STTN.git thirdparty/sttn
git clone https://github.com/ByteDance-Seed/Depth-Anything-3.git thirdparty/da3
git clone https://github.com/hkchengrex/Cutie.git thirdparty/cutie

```

**Download the checkpoints to these paths.**

| Model | Download from | Required path |
| --- | --- | --- |
| SAM 3 | [Hugging Face](https://huggingface.co/facebook/sam3) or [ModelScope](https://modelscope.cn/models/facebook/sam3) | `thirdparty/sam3/weights/sam3/sam3.pt` |
| Cutie | [Cutie Base Mega](https://github.com/hkchengrex/Cutie/releases/tag/v1.0) | `thirdparty/cutie/weights/cutie-base-mega.pth` |
| STTN | [STTN YouTube-VOS checkpoint](https://github.com/researchmm/STTN#completing-videos-using-pretrained-model) | `thirdparty/sttn/checkpoints/sttn.pth` |
| DA3-GIANT | [Depth Anything 3](https://huggingface.co/depth-anything/DA3-GIANT) | `thirdparty/da3/weights/DA3-GIANT/` with `model.safetensors` and `config.json` |

Request access before downloading sam3.pt from Hugging Face. You can also download it from ModelScope. Download sttn.pth from the STTN project page. Save both files at the paths listed above.



## Step 4. Install the ARX ACone assets
Download the matching meshes from the vendor's handle-free ACone archive. [ARX vendor models](https://github.com/ARXroboticsX/ARX_Model)


> [!NOTE]
> Run the following commands from the EgoWhale root. They require the `7z` command, available on Ubuntu or Debian via `sudo apt-get install p7zip-full`.



```bash
(
  set -e
  arx_download=$(mktemp -d)
  trap 'rm -rf -- "$arx_download"' EXIT
  curl -fL 'https://raw.githubusercontent.com/ARXroboticsX/ARX_Model/a45e8dbb4b1844ae7aef62d16182e5f1724da6d3/AC%20one/URDF/%E6%97%A0%E6%89%8B%E6%9F%84AC%20one.7z' \
    -o "$arx_download/acone.7z"
  7z x "$arx_download/acone.7z" "-o$arx_download"
  mkdir -p assets/robots/arx/mjcf/meshes
  cp "$arx_download/ACone/meshes/"*.STL assets/robots/arx/mjcf/meshes/
)
```

The completed layout is:

```text
assets/robots/arx/
├── mjcf/
│   ├── scene.xml
│   └── meshes/*.STL
└── curobo/
    ├── arx_acone_kin.urdf
    └── arx_acone.yml
```





## Step 5(Optional). Download WiLoR models for hand reconstructions

Use this step for raw MP4s without hand annotations. WiLoR reuses the DA3-GIANT files from Step 3.

### 1. Clone AnyHand and download the weights

```bash
git clone --recurse-submodules https://github.com/chen-si-cs/AnyHand.git thirdparty/AnyHand
hf download chen-si-02/AnyHand-Models anyhand_wilor.ckpt model_config_wilor.yaml \
  --local-dir thirdparty/AnyHand/pretrained_models
hf download rolpotamias/WiLoR pretrained_models/detector.pt --repo-type space \
  --local-dir thirdparty/AnyHand
```

### 2. Prepare the MANO files

Create `thirdparty/AnyHand/mano_data/` if it does not already exist. Download `MANO_RIGHT.pkl` from the [MANO website](https://mano.is.tue.mpg.de/) and place it in that directory. Copy `mano_mean_params.npz` from `thirdparty/AnyHand/scripts/mano_assets/` into the same directory. This file is included in the AnyHand checkout.

The completed layout should match the tree below.

```text
thirdparty/AnyHand/
├── pretrained_models/
│   ├── anyhand_wilor.ckpt
│   ├── model_config_wilor.yaml
│   └── detector.pt
└── mano_data/
    ├── MANO_RIGHT.pkl
    └── mano_mean_params.npz
```

## Step 6. Run one annotated episode

Keep the annotated `episode.hdf5` and `episode.mp4` together. They must have the same filename stem and frame count. Replace `path/to/episode.hdf5` with your input path and use a fresh output directory.

```bash
python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
MUJOCO_GL=egl python -m egowhale path/to/episode.hdf5 outputs/arx_sttn_demo \
  --robot arx --inpaint-model sttn
```

Check the output video at `outputs/arx_sttn_demo/visual/composite.mp4` and the quality report at `outputs/arx_sttn_demo/action/quality.json`.
