# Installation

This guide sets up the Conda environment, third-party vision models, and robot assets for the default **ARX ACone + STTN** pipeline on Linux.

If your dataset already includes 3D hand annotations (`<episode>.hdf5` paired with `<episode>.mp4`), you can skip **Step 5** (optional 3D hand reconstruction for unlabeled MP4 videos).

## System Requirements

| Requirement | Minimum / Tested | Notes |
| --- | --- | --- |
| OS | Linux x86-64 | Ubuntu / Debian recommended (`libegl1 libgl1 libglvnd0` required for headless EGL) |
| Python | 3.12 | Installed automatically by `environment.yml` |
| GPU & Driver | NVIDIA GPU (CUDA 12.8 + EGL) | Single GPU runs serially; Ray batch mode uses multi-GPU pools (4-GPU and 8-GPU presets) |

---

## Step 1. Setup EgoWhale

Ensure `conda`, `git`, and NVIDIA drivers with EGL support are installed (if `conda` is missing, install [Miniforge](https://github.com/conda-forge/miniforge#install)).

```bash
git clone https://github.com/Agentic-Intelligence-Lab/EgoWhale.git
cd EgoWhale
```

On Ubuntu or Debian, install system OpenGL/EGL loaders and `7z` (for extracting robot meshes):

```bash
sudo apt-get update && sudo apt-get install -y libegl1 libgl1 libglvnd0 p7zip-full
```

> [!NOTE]
> Run **Steps 2–6** from the `EgoWhale/` repository root, where [`environment.yml`](../environment.yml) is located.

---

## Step 2. Create the Conda Environment

```bash
conda env create -f environment.yml
conda activate egowhale
```

[`environment.yml`](../environment.yml) installs Python 3.12, CUDA 12.8, PyTorch 2.11 (`cu128`), MuJoCo 3.13, Ray 2.58, the pinned cuRobo revision, `egowhale` in editable mode, and host/GPU monitoring packages (`psutil`, `nvidia-ml-py`). Activate `egowhale` in each new shell session.

---

## Step 3. Clone Vision Models and Download Weights

Clone the required third-party repositories under `thirdparty/`:

```bash
mkdir -p thirdparty
git clone https://github.com/facebookresearch/sam3.git thirdparty/sam3
git clone https://github.com/hkchengrex/Cutie.git thirdparty/cutie
git clone https://github.com/researchmm/STTN.git thirdparty/sttn
git clone https://github.com/ByteDance-Seed/Depth-Anything-3.git thirdparty/da3
```

Download the pretrained checkpoints to the exact paths expected by `egowhale`:

| Model | Checkpoint Source | Required Local Path |
| --- | --- | --- |
| **SAM 3** | [Hugging Face](https://huggingface.co/facebook/sam3) *(request access)* or [ModelScope](https://modelscope.cn/models/facebook/sam3) | `thirdparty/sam3/weights/sam3/sam3.pt` |
| **Cutie** | [Cutie Base Mega v1.0](https://github.com/hkchengrex/Cutie/releases/tag/v1.0) | `thirdparty/cutie/weights/cutie-base-mega.pth` |
| **STTN** | [STTN YouTube-VOS checkpoint](https://github.com/researchmm/STTN#completing-videos-using-pretrained-model) | `thirdparty/sttn/checkpoints/sttn.pth` |
| **DA3-GIANT** | [Depth Anything 3](https://huggingface.co/depth-anything/DA3-GIANT) | `thirdparty/da3/weights/DA3-GIANT/` (`model.safetensors` & `config.json`) |

*(Optional — ProPainter inpainter)* To use `--inpaint-model propainter`, also clone [ProPainter](https://github.com/sczhou/ProPainter) into `thirdparty/propainter`:

```bash
git clone https://github.com/sczhou/ProPainter.git thirdparty/propainter
```

ProPainter downloads `raft-things.pth`, `recurrent_flow_completion.pth`, and `ProPainter.pth` into `thirdparty/propainter/weights/` automatically on first run.

---

## Step 4. Install Robot Assets

### Default Embodiment: ARX ACone (`--robot arx`)

Download the handle-free ACone STL meshes from [ARX_Model](https://github.com/ARXroboticsX/ARX_Model) into `assets/robots/arx/mjcf/meshes/`:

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

Verify headless MuJoCo EGL rendering across your visible GPUs:

```bash
bash scripts/check_egl.sh
```

### Additional Embodiments (`--robot piper | franka | ur5e`)

Only `arx` ships static cuRobo URDF/YAML files; `piper`, `franka`, and `ur5e` assemble their dual-arm MuJoCo scenes and cuRobo kinematics directly from single-arm MJCF assets placed under `assets/robots/`:

```text
assets/robots/
├── arx/
│   ├── mjcf/{scene.xml, meshes/*.STL}
│   └── curobo/{arx_acone_kin.urdf, arx_acone.yml}
├── piper/
│   └── mjcf/{piper.xml, assets/...}
├── franka/
│   └── mjcf/{panda.xml, assets/...}
└── ur5e/
    ├── mjcf/{ur5e.xml, assets/...}
    └── robotiq_2f85_calibration.json
```

---

## Step 5 (Optional). Set Up Hand Reconstruction for Unlabeled MP4 Videos

Only needed when reconstructing 3D hand trajectories from raw `.mp4` videos without hand annotations (`scripts/hand_reconstruction.sh`). This stage reuses `DA3-GIANT` from Step 3.

### 1. Clone AnyHand and Download Pretrained Weights

```bash
git clone --recurse-submodules https://github.com/chen-si-cs/AnyHand.git thirdparty/AnyHand
hf download chen-si-02/AnyHand-Models anyhand_wilor.ckpt model_config_wilor.yaml \
  --local-dir thirdparty/AnyHand/pretrained_models
hf download rolpotamias/WiLoR pretrained_models/detector.pt --repo-type space \
  --local-dir thirdparty/AnyHand
```

### 2. Prepare MANO Assets

Create `thirdparty/AnyHand/mano_data/`, download `MANO_RIGHT.pkl` from the [MANO website](https://mano.is.tue.mpg.de/) into that directory, and copy `mano_mean_params.npz` from `thirdparty/AnyHand/scripts/mano_assets/`:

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

> [!NOTE]
> If you enable temporal refinement (`dynhamr_enabled: true`) in [`hand_reconstruction.yaml`](../egowhale/hand_reconstruction/cfgs/hand_reconstruction.yaml), also clone Dyn-HaMR to `thirdparty/Dyn-HaMR` (or update `dynhamr_root`) and set `sam3_checkpoint: thirdparty/sam3/weights/sam3/sam3.pt` to reuse the SAM 3 checkpoint from Step 3.

---

## Step 6. Verify with One Episode

Keep `episode.hdf5` and `episode.mp4` in the same folder with matching filename stems and frame counts:

```bash
python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
MUJOCO_GL=egl python -m egowhale path/to/episode.hdf5 outputs/arx_sttn_demo \
  --robot arx --inpaint-model sttn
```

Inspect the synthesized demonstration at `outputs/arx_sttn_demo/visual/composite.mp4`.
