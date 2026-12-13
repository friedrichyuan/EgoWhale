"""Validate predictions saved by the retired standalone WiLoR pipeline."""
from __future__ import annotations

import hashlib
from copy import deepcopy
from functools import lru_cache
from pathlib import Path

import yaml

from egowhale.media import video_path
from egowhale.paths import HANDS_WILOR, ROOT
from egowhale.hand_reconstruction.step import file_identity

from .contracts import read_artifact

BASE = ROOT / 'thirdparty'
DEFAULTS = {
    'camera': {'source': 'wilor-default', 'calibration': None, 'poses': None, 'pose_scale': 'arbitrary', 'motion': False,
               'python': str(BASE / '.venvs/wilor-vision/bin/python'), 'repo': str(BASE / 'da3'),
               'checkpoint': str(BASE / 'da3/weights/DA3-GIANT'), 'timeout': 1800, 'samples': 16,
               'window': 16, 'overlap': 8, 'process_res': 336, 'focal_tolerance': .1},
    'wilor': {'python': str(BASE / 'WiLoR/.venv/bin/python'), 'repo': str(BASE / 'WiLoR'),
              'checkpoint': str(BASE / 'WiLoR/pretrained_models/wilor_final.ckpt'),
              'detector': str(BASE / 'WiLoR/pretrained_models/detector.pt'),
              'model_config': str(BASE / 'WiLoR/pretrained_models/model_config.yaml'),
              'mano': str(BASE / 'WiLoR/mano_data/MANO_RIGHT.pkl'), 'confidence': .3, 'timeout': 1800,
              'batch_size': 16},
    'mask': {'enabled': False, 'edge': False, 'confidence': .5, 'python': str(BASE / '.venvs/wilor-vision/bin/python'),
             'repo': str(BASE / 'sam3'), 'checkpoint': str(BASE / 'sam3/checkpoints/sam3.pt'), 'timeout': 3600,
             'backend': 'image', 'max_video_gb': 4},
    'tracking': {'enabled': False, 'method': 'native'}, 'jump': {'enabled': False, 'method': 'native'},
    'refine': {'enabled': False, 'python': str(BASE / '.venvs/wilor-dynhamr/bin/python'), 'repo': str(BASE / 'Dyn-HaMR'),
               'timeout': 7200, 'opt_scale': True, 'root_iters': 50, 'smooth_iters': 300, 'lbfgs_max_iter': 20,
               'camera_mode': 'moving', 'run_prior': True, 'boundary_trim': 3,
               'prior_config': str(BASE / 'Dyn-HaMR/dyn-hamr/HMP/hmp_config.yaml')},
    'depth_bounds': {'enabled': True, 'min': .05, 'max': .4},
    'gaps': {'enabled': False, 'max_gap_seconds': 10 / 30}, 'publish': {'stage': 'raw'},
}


def load_options(path: Path) -> dict:
    obj = yaml.safe_load(Path(path).read_text()) or {}
    if not isinstance(obj, dict):
        raise ValueError('pipeline config must be a mapping')
    out = deepcopy(DEFAULTS)
    if set(obj) - set(out):
        raise ValueError(f'unknown configuration sections: {set(obj) - set(out)}')
    for section, values in obj.items():
        if not isinstance(values, dict) or set(values) - set(out[section]):
            raise ValueError(f'unknown configuration keys in {section}')
        out[section].update(values)
    for values in out.values():
        for key in ('python', 'repo', 'checkpoint', 'detector', 'model_config', 'mano', 'calibration', 'poses', 'prior_config'):
            if values.get(key) is not None:
                p = Path(values[key]).expanduser()
                values[key] = str((ROOT / p).absolute() if not p.is_absolute() else p.absolute())
        if 'enabled' in values and not isinstance(values['enabled'], bool):
            raise ValueError('enabled must be a boolean')
        if 'timeout' in values and values['timeout'] <= 0:
            raise ValueError('timeout must be positive')
    if out['camera']['source'] not in ('da3', 'provided', 'egodex', 'wilor-default'):
        raise ValueError('unknown camera source')
    if out['camera']['pose_scale'] not in ('metric', 'arbitrary'):
        raise ValueError('unknown camera pose_scale')
    if out['mask']['backend'] not in ('image', 'author-video') or out['mask']['max_video_gb'] <= 0:
        raise ValueError('invalid mask backend/memory limit')
    if any(out[key]['method'] not in ('native', 'author') for key in ('tracking', 'jump')):
        raise ValueError('unknown tracking/jump method')
    if out['refine']['camera_mode'] not in ('moving', 'author-static'):
        raise ValueError('unknown refine camera_mode')
    if not isinstance(out['refine']['run_prior'], bool):
        raise ValueError('refine.run_prior must be a boolean')
    trim = out['refine']['boundary_trim']
    if isinstance(trim, bool) or not isinstance(trim, int) or trim < 0:
        raise ValueError('refine.boundary_trim must be a nonnegative integer')
    if out['refine']['enabled'] and out['refine']['camera_mode'] == 'author-static' and (out['camera']['poses'] or out['camera']['motion']):
        raise ValueError('author-static cannot consume explicit camera motion/poses')
    if not 0 < out['camera']['overlap'] < out['camera']['window'] or out['camera']['samples'] < 1:
        raise ValueError('invalid camera sampling/window')
    if out['camera']['focal_tolerance'] < 0 or out['camera']['process_res'] < 28:
        raise ValueError('invalid camera reliability/resolution')
    if out['publish']['stage'] not in ('raw', 'filtered', 'refined', 'final'):
        raise ValueError('unknown publish stage')
    if not 0 < out['wilor']['confidence'] < 1 or not 0 < out['mask']['confidence'] < 1:
        raise ValueError('confidence must be in (0,1)')
    batch = out['wilor']['batch_size']
    if isinstance(batch, bool) or not isinstance(batch, int) or batch < 1:
        raise ValueError('wilor.batch_size must be a positive integer')
    if not 0 < out['depth_bounds']['min'] < out['depth_bounds']['max']:
        raise ValueError('invalid depth bounds')
    if min(out['refine']['root_iters'], out['refine']['smooth_iters'], out['refine']['lbfgs_max_iter']) < 1:
        raise ValueError('optimizer iterations must be positive')
    if out['gaps']['max_gap_seconds'] < 0:
        raise ValueError('gap duration cannot be negative')
    return out


@lru_cache(maxsize=128)
def _hash_file(path: str, size: int, mtime_ns: int) -> str:
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def content_identity(path: str | Path) -> dict:
    identity = file_identity(Path(path))
    return {**identity, 'sha256': _hash_file(identity['path'], identity['size'], identity['mtime_ns'])}


def validate_published(src: Path, dst: Path, options: dict | None = None) -> dict:
    path = Path(dst) / HANDS_WILOR
    artifact = read_artifact(path, expected_kind='prediction')
    meta = artifact.meta
    if meta['input'] != file_identity(video_path(src)) or meta['video_content'] != content_identity(video_path(src)):
        raise ValueError('WiLoR input changed; use a new output directory')
    calibration = meta.get('calibration_input')
    if calibration is not None and file_identity(Path(calibration['path'])) != calibration:
        raise ValueError('WiLoR calibration changed')
    for key, identity in meta.get('camera_inputs', {}).items():
        if content_identity(identity['path']) != identity:
            raise ValueError(f'WiLoR {key} changed')
    if options and options.get('pipeline_config'):
        config = load_options(Path(options['pipeline_config']))
        if config != meta['pipeline_options']:
            raise ValueError('WiLoR pipeline configuration changed')
    for record in meta.get('artifacts', []):
        upstream = read_artifact(Path(record['path']), expected_kind=record['kind'])
        if upstream.meta['signature'] != record['signature']:
            raise ValueError('WiLoR upstream artifact changed')
    return meta
