# Acknowledgements

EgoWhale builds on the following open-source projects, models, and robot assets. We thank their authors for sharing their work.

- [Ego2Robot](https://arxiv.org/abs/2608.02580) & [ego2robot_blog](https://github.com/www-Ye/ego2robot_blog): the core egocentric-to-robot synthesis recipe and the dual-Piper quality curation protocol.
- [SAM 3](https://github.com/facebookresearch/sam3): sparse keyframe human segmentation (`Segment` stage and optional hand masking).
- [Cutie](https://github.com/hkchengrex/Cutie): dense temporal mask propagation across video frames (`Segment` stage).
- [STTN](https://github.com/researchmm/STTN): fast flow-free spatiotemporal video inpainting (default `Inpaint` backend).
- [ProPainter](https://github.com/sczhou/ProPainter): optical-flow-guided ROI video inpainting (`--inpaint-model propainter`).
- [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3): monocular depth estimation and camera intrinsics/extrinsics (`Depth` and `Hand Reconstruction` stages).
- [cuRobo](https://curobo.org/): GPU-accelerated parallel base search, whole-episode inverse kinematics, and smooth approach trajectory optimization (`Base + IK` and `Approach` stages).
- [MuJoCo](https://mujoco.org/): headless EGL rendering of robot arms, semantic part masks, gripper depth, and L1 trajectory replay (`Render` and `Curate` stages).
- [AnyHand](https://github.com/chen-si-cs/AnyHand) & [WiLoR](https://github.com/rolpotamias/WiLoR): 3D hand reconstruction from unlabeled MP4 videos (`Hand Reconstruction` stage).
- [MANO](https://mano.is.tue.mpg.de/): parametric 3D hand model used in hand reconstruction.
- [ARX_Model](https://github.com/ARXroboticsX/ARX_Model): ARX ACone URDF and STL mesh assets.
- [Ray](https://www.ray.io/): distributed multi-GPU actor scheduling powering `egowhale.batch`.
