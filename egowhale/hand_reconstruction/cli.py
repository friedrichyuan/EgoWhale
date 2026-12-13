#!/usr/bin/env python3
"""Run only EgoWhale's ego2robot-synchronized WiLoR node."""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', type=Path, required=True, help='Raw MP4 video; pass annotated HDF5 files directly to Retarget')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--python', type=Path)
    parser.add_argument('--camera-source', choices=('auto', 'da3'), default='auto')
    args = parser.parse_args()
    if args.video.suffix.lower() != '.mp4':
        parser.error('hand_reconstruction only accepts MP4 videos; pass annotated HDF5 files directly to Retarget')
    from egowhale.hand_reconstruction.step import HandReconstruction
    node = HandReconstruction(camera_mode=args.camera_source, python=args.python, pipeline_config=args.config)
    try:
        node.run(args.video.resolve(), args.output.resolve())
    finally:
        node.release()
    print(f"Done: {args.output.resolve() / 'action/wilor_ego2robot/optimized_hand_points.mp4'}", flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
