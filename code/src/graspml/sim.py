"""PyBullet re-implementation of the GraspGen / ACRONYM labelling protocol.

Floating Panda hand, object free in space, fingers close with gravity off,
then gravity on + shake. Label = object_in_gripper after shaking.
"""
import os
import tempfile

import numpy as np
import pybullet as p
import pybullet_data

from .geometry import R_to_quat, TCP_OFFSET, unit

_HAND_URDF = None


def hand_urdf_path():
    """Write the floating-hand URDF (absolute mesh paths resolved at runtime)."""
    global _HAND_URDF
    if _HAND_URDF and os.path.exists(_HAND_URDF):
        return _HAND_URDF
    D = os.path.join(pybullet_data.getDataPath(), "franka_panda", "meshes")
    inertia = '<inertia ixx="1e-4" iyy="1e-4" izz="1e-4" ixy="0" ixz="0" iyz="0"/>'
    finger = lambda name, y, rot, ax: f'''
  <link name="{name}"><contact><lateral_friction value="1.0"/></contact>
    <inertial><origin xyz="0 {y} 0.02"/><mass value="0.1"/>{inertia}</inertial>
    <visual><origin rpy="0 0 {rot}"/><geometry><mesh filename="{D}/visual/finger.obj"/></geometry></visual>
    <collision><origin rpy="0 0 {rot}"/><geometry><mesh filename="{D}/collision/finger.obj"/></geometry></collision></link>
  <joint name="{name}_joint" type="prismatic"><parent link="panda_hand"/><child link="{name}"/>
    <origin xyz="0 0 0.0584"/><axis xyz="0 {ax} 0"/><limit effort="40" lower="0" upper="0.04" velocity="0.2"/></joint>'''
    urdf = f'''<?xml version="1.0"?>
<robot name="panda_floating_hand">
  <link name="grasp_frame"><inertial><mass value="0.05"/>{inertia}</inertial></link>
  <joint name="frame_to_hand" type="fixed"><parent link="grasp_frame"/><child link="panda_hand"/>
    <origin rpy="0 0 1.5707963268" xyz="0 0 0"/></joint>
  <link name="panda_hand"><inertial><origin xyz="0 0 0.04"/><mass value="0.73"/>{inertia}</inertial>
    <visual><geometry><mesh filename="{D}/visual/hand.obj"/></geometry></visual>
    <collision><geometry><mesh filename="{D}/collision/hand.obj"/></geometry></collision></link>
  {finger("left_finger", 0.01, 0, 1)}
  {finger("right_finger", -0.01, 3.14159265359, -1)}
</robot>'''
    fd, path = tempfile.mkstemp(suffix="_panda_hand.urdf")
    with os.fdopen(fd, "w") as f:
        f.write(urdf)
    _HAND_URDF = path
    return path


class GraspLabeler:
    """Evaluates candidate grasps on one object at a time (DIRECT mode)."""

    def __init__(self, friction=0.8, density=400.0, gui=False):
        self.cid = p.connect(p.GUI if gui else p.DIRECT)
        p.setTimeStep(1 / 240, physicsClientId=self.cid)
        self.hand = p.loadURDF(hand_urdf_path(), useFixedBase=False, physicsClientId=self.cid)
        # links: 0 panda_hand, 1 left_finger, 2 right_finger
        self.fingers = [1, 2]
        for j in self.fingers:
            p.changeDynamics(self.hand, j, lateralFriction=1.0, physicsClientId=self.cid)
        self.cons = p.createConstraint(self.hand, -1, -1, -1, p.JOINT_FIXED, [0, 0, 0], [0, 0, 0], [0, 0, 0],
                                       physicsClientId=self.cid)
        self.friction, self.density = friction, density
        self.obj = None

    def load_object(self, mesh_path, volume):
        if self.obj is not None:
            p.removeBody(self.obj, physicsClientId=self.cid)
        col = p.createCollisionShape(p.GEOM_MESH, fileName=mesh_path, physicsClientId=self.cid)
        mass = float(np.clip(volume * self.density, 0.03, 0.5))
        self.obj = p.createMultiBody(mass, col, -1, [0, 0, 0], physicsClientId=self.cid)
        p.changeDynamics(self.obj, -1, lateralFriction=self.friction, physicsClientId=self.cid)
        self.mass = mass
        return mass

    # ---------------------------------------------------------------- helpers
    def _set_hand(self, pos, quat, opening=0.04):
        p.resetBasePositionAndOrientation(self.hand, pos, quat, physicsClientId=self.cid)
        p.resetBaseVelocity(self.hand, [0, 0, 0], [0, 0, 0], physicsClientId=self.cid)
        for j in self.fingers:
            p.resetJointState(self.hand, j, opening, physicsClientId=self.cid)
            p.setJointMotorControl2(self.hand, j, p.POSITION_CONTROL, targetPosition=opening, force=40,
                                    physicsClientId=self.cid)
        p.changeConstraint(self.cons, pos, quat, maxForce=2000, physicsClientId=self.cid)

    def _finger_contacts(self):
        c = p.getContactPoints(self.hand, self.obj, physicsClientId=self.cid)
        return {cp[3] for cp in c}

    def evaluate(self, T, obj_pose=((0, 0, 0), (0, 0, 0, 1)), shake=True):
        """Return dict(label, collision, contacts...) for a grasp T in object frame (object at origin)."""
        cid = self.cid
        p.setGravity(0, 0, 0, physicsClientId=cid)
        p.resetBasePositionAndOrientation(self.obj, obj_pose[0], obj_pose[1], physicsClientId=cid)
        p.resetBaseVelocity(self.obj, [0, 0, 0], [0, 0, 0], physicsClientId=cid)
        pos, quat = T[:3, 3].tolist(), R_to_quat(T[:3, :3]).tolist()
        self._set_hand(pos, quat)
        p.performCollisionDetection(physicsClientId=cid)
        pen = [cp[8] for cp in p.getContactPoints(self.hand, self.obj, physicsClientId=cid)]
        if pen and min(pen) < -0.003:
            return {"label": 0, "collision": 1, "closed_width": np.nan}

        # close (zero gravity, like ACRONYM)
        for j in self.fingers:
            p.setJointMotorControl2(self.hand, j, p.POSITION_CONTROL, targetPosition=0.0, force=40,
                                    maxVelocity=0.2, physicsClientId=cid)
        for _ in range(120):
            p.stepSimulation(physicsClientId=cid)
        width = sum(p.getJointState(self.hand, j, physicsClientId=cid)[0] for j in self.fingers)
        if not shake:
            return {"label": int(len(self._finger_contacts() & set(self.fingers)) == 2), "collision": 0,
                    "closed_width": width}

        # gravity on + shake: lift, then oscillate along world z and around approach axis
        p.setGravity(0, 0, -9.81, physicsClientId=cid)
        base = np.array(pos)
        R = T[:3, :3]
        for k in range(240):
            t = k / 240
            dz = 0.06 * t if k < 60 else 0.06 * 0.25 + 0.03 * np.sin(2 * np.pi * 3 * t)
            ang = 0.4 * np.sin(2 * np.pi * 2 * t) if k >= 60 else 0.0
            c, s = np.cos(ang), np.sin(ang)
            Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
            Rk = R @ Rz.T @ np.array([[1, 0, 0], [0, np.cos(ang), -np.sin(ang)], [0, np.sin(ang), np.cos(ang)]])
            # rotate around the TCP so the shake is a real torque test
            tcp = base + R[:, 2] * TCP_OFFSET
            new_base = tcp - Rk[:, 2] * TCP_OFFSET + np.array([0, 0, dz])
            p.changeConstraint(self.cons, new_base.tolist(), R_to_quat(Rk).tolist(), maxForce=2000,
                               physicsClientId=cid)
            p.stepSimulation(physicsClientId=cid)
        both = set(self.fingers) <= self._finger_contacts()
        opos = np.array(p.getBasePositionAndOrientation(self.obj, physicsClientId=cid)[0])
        hpos = np.array(p.getBasePositionAndOrientation(self.hand, physicsClientId=cid)[0])
        hR = np.array(p.getMatrixFromQuaternion(p.getBasePositionAndOrientation(self.hand, physicsClientId=cid)[1])).reshape(3, 3)
        near = np.linalg.norm(opos - (hpos + hR[:, 2] * TCP_OFFSET)) < 0.12
        return {"label": int(both and near), "collision": 0, "closed_width": width}

    def close(self):
        p.disconnect(self.cid)
