"""Two independent PiPer instances assembled in memory from the Menagerie source.

No generated assets are installed. cuRobo's file-based URDF reader receives a
process-owned anonymous file descriptor containing kinematics from the same MJCF.
"""
import copy
import os
import warnings
import xml.etree.ElementTree as ET
from functools import cached_property

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from egowhale.paths import ASSETS

from .base import Robot, SolveGroup

SOURCE = ASSETS / "robots/piper/mjcf/piper.xml"
BOUNDS = np.array([.30, .30, .20, np.deg2rad(35.)])


def _numbers(values):
    return " ".join(str(float(v)) for v in values)


class PiperRobot(Robot):
    name = "piper"
    roots = {"left": "left_base_link", "right": "right_base_link"}
    tcp_sites = ("left_tcp", "right_tcp")

    @cached_property
    def source_model(self):
        return mujoco.MjModel.from_xml_path(str(SOURCE))

    @cached_property
    def tcp_transform(self):
        """Match Ego2Robot attachment_site position and hand-to-tool axis mapping.

        Reference target axes are X=approach,Y=palm normal,Z=grasp.
        Its attachment target is [-Y,-Z,X]; represent that mapping in
        this adapter's TCP so the solver still consumes the unchanged hand target.
        """
        model = self.source_model
        # The source asset omits the site; the reference places it on link6.
        center = np.array([0., 0., .13503])
        site_rotation = Rotation.from_quat([0., 0., 1., 0.]).as_matrix()  # XML wxyz=(0,0,0,1)
        hand_to_attachment = np.array([[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]])
        return center, site_rotation @ hand_to_attachment.T

    def scene_spec(self):
        tree = ET.parse(SOURCE).getroot()
        tree.find("compiler").set("meshdir", str(SOURCE.parent / "assets"))
        for tag in ("actuator", "equality", "contact", "keyframe"):
            item = tree.find(tag)
            if item is not None:
                tree.remove(item)
        world = tree.find("worldbody")
        source = world.find("body")
        world.remove(source)
        center, rotation = self.tcp_transform
        for side in ("left", "right"):
            body = copy.deepcopy(source)
            tool = next(b for b in body.iter("body") if b.get("name") == "link6")
            ET.SubElement(tool, "site", name="tcp", pos=_numbers(center),
                          quat=_numbers(Rotation.from_matrix(rotation).as_quat()[[3, 0, 1, 2]]), size="0.005")
            for elem in body.iter():
                if elem.get("name"):
                    elem.set("name", side + "_" + elem.get("name"))
            world.append(body)
        ET.SubElement(world, "camera", name=self.camera)
        return mujoco.MjSpec.from_string(ET.tostring(tree, encoding="unicode"))

    def _urdf(self, side):
        model = self.source_model
        root = ET.Element("robot", name=side + "_piper")
        prefix = side + "_"
        ET.SubElement(root, "link", name=prefix + "base_link")
        for i in range(1, 7):
            body = model.body(f"link{i}")
            joint = model.joint(f"joint{i}")
            ET.SubElement(root, "link", name=prefix + body.name)
            node = ET.SubElement(root, "joint", name=prefix + joint.name, type="revolute")
            ET.SubElement(node, "parent", link=prefix + model.body(int(body.parentid[0])).name)
            ET.SubElement(node, "child", link=prefix + body.name)
            rpy = Rotation.from_quat(body.quat[[1, 2, 3, 0]]).as_euler("xyz")
            ET.SubElement(node, "origin", xyz=_numbers(body.pos), rpy=_numbers(rpy))
            ET.SubElement(node, "axis", xyz=_numbers(joint.axis))
            ET.SubElement(node, "limit", lower=str(joint.range[0]), upper=str(joint.range[1]), effort="100", velocity="5.5")
        center, rotation = self.tcp_transform
        ET.SubElement(root, "link", name=prefix + "tcp")
        node = ET.SubElement(root, "joint", name=prefix + "tool_fixed", type="fixed")
        ET.SubElement(node, "parent", link=prefix + "link6")
        ET.SubElement(node, "child", link=prefix + "tcp")
        # The tool frame is at an Euler singularity. SciPy's canonical third-angle
        # choice represents exactly the same rotation (covered by the FK test).
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Gimbal lock detected.*", category=UserWarning)
            tool_rpy = Rotation.from_matrix(rotation).as_euler("xyz")
        ET.SubElement(node, "origin", xyz=_numbers(center), rpy=_numbers(tool_rpy))
        return ET.tostring(root, encoding="utf-8")

    @cached_property
    def measured_reach(self):
        """Deterministic asset calibration, including the authored TCP offset.

        An empirical search scale, not a proof that every point inside is reachable.
        Keep the local RNG independent of experiment/solver seeds.
        """
        model = self.source_model
        import mujoco
        data = mujoco.MjData(model)
        center, _ = self.tcp_transform
        columns = [model.joint(f"joint{i}").qposadr[0] for i in range(1,7)]
        limits = np.array([model.joint(f"joint{i}").range for i in range(1,7)])
        rng = np.random.default_rng(20261128)
        maximum = 0.
        root, tip = model.body('base_link').id, model.body('link6').id
        for q in rng.uniform(limits[:,0], limits[:,1], size=(5000,6)):
            data.qpos[columns] = q
            mujoco.mj_forward(model, data)
            tcp = data.xpos[tip] + data.xmat[tip].reshape(3,3) @ center
            maximum = max(maximum, float(np.linalg.norm(tcp-data.xpos[root])))
        return float(np.ceil(maximum*100)/100)

    @cached_property
    def groups(self):
        result = []
        self._urdf_files = []
        for side_index, side in enumerate(("left", "right")):
            # Keep the fd alive for this adapter; no disk asset or cleanup job is needed.
            fd = os.memfd_create(side + "_piper.urdf", os.MFD_CLOEXEC)
            handle = os.fdopen(fd, "w+b")
            handle.write(self._urdf(side))
            handle.flush()
            self._urdf_files.append(handle)
            joints = tuple(f"{side}_joint{i}" for i in range(1, 7))
            tools = (side + "_tcp",)
            lower, upper = self.limits(joints)
            home = self.source_model.key("home").qpos[:6].copy()
            config = {"robot_cfg": {"kinematics": {
                "urdf_path": f"/proc/self/fd/{fd}", "asset_root_path": "", "base_link": self.roots[side],
                "tool_frames": list(tools), "collision_link_names": None, "collision_spheres": None,
                "cspace": {"joint_names": list(joints), "default_joint_position": home.tolist(),
                           "null_space_weight": [1.] * 6, "cspace_distance_weight": [1.] * 6,
                           "max_acceleration": 15., "max_jerk": 500.}}}}
            # AgileX standard PiPer published J1–J6 max angular speed.
            speed = np.deg2rad([180., 195., 180., 225., 225., 225.])
            result.append(SolveGroup(side, (side_index,), joints, tools, config, lower, upper, home, self.measured_reach,
                                     BOUNDS.copy(), batch_key="piper", rated_velocity=speed))
        return tuple(result)

    def gripper_positions(self, width, valid):
        result = {}
        for i, side in enumerate(("left", "right")):
            opening = np.where(valid[:, i], np.clip(width[:, i] * .5, 0., .035), 0.)
            result[side + "_joint7"] = opening
            result[side + "_joint8"] = -opening
        return result

    def body_side(self, name):
        for side in ("left", "right"):
            if name.startswith(side + "_"):
                return side
        return None

    def is_gripper(self, model, geom_id):
        name = model.body(int(model.geom_bodyid[geom_id])).name
        return model.geom_group[geom_id] == 2 and name in ("left_link7", "left_link8", "right_link7", "right_link8")

    def hide(self, model):
        model.geom_rgba[model.geom_group == 3, 3] = 0.
        model.site_rgba[:, 3] = 0.

    def quality_model(self):
        # The source already provides collision primitives separate from visual meshes.
        return self.scene_spec().compile()
