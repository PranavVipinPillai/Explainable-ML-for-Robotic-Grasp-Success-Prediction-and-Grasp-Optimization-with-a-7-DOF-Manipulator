"""Full Franka Panda (7-DOF) tabletop scene: feasibility checks + grasp execution.

Feasibility set F (slide 5) is implemented as four explicit checks, each returning a reason:
  1. table      - no part of the open gripper below the table surface
  2. width      - object cross-section between the fingers fits the 8 cm jaw
  3. reach      - inverse kinematics reaches grasp AND pre-grasp pose within tolerance and joint limits
  4. collision  - arm/hand collision-free with table at grasp + pre-grasp, and with the object at pre-grasp
"""
import time

import numpy as np
import pybullet as p
import pybullet_data

from .geometry import R_to_quat, TCP_OFFSET, make_T, quat_to_R

ARM = list(range(7))
FINGERS = [9, 10]
HAND = 8
LOWER = np.array([-2.9671, -1.8326, -2.9671, -3.1416, -2.9671, -0.0873, -2.9671])
UPPER = np.array([2.9671, 1.8326, 2.9671, 0.0, 2.9671, 3.8223, 2.9671])
HOME = [0.0, -0.6, 0.0, -2.4, 0.0, 1.9, 0.785]
PREGRASP = 0.10
# grasp-frame (GraspGen) -> PyBullet panda_hand frame: hand is rotated +90deg about z
RZ90 = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])
# control points on the open gripper, in grasp frame (palm box + finger tips)
_CP = np.array([[sx * 0.105, sy * 0.03, z] for sx in (-1, 1) for sy in (-1, 1) for z in (0.0, 0.066)] +
               [[sx * 0.05, sy * 0.012, z] for sx in (-1, 1) for sy in (-1, 1) for z in (0.066, 0.112)])


class TabletopScene:
    def __init__(self, gui=False, friction=0.8, density=400.0):
        self.cid = p.connect(p.GUI if gui else p.DIRECT)
        c = self.cid
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=c)
        p.setTimeStep(1 / 240, physicsClientId=c)
        p.setGravity(0, 0, -9.81, physicsClientId=c)
        self.table = p.loadURDF("plane.urdf", physicsClientId=c)
        self.robot = p.loadURDF("franka_panda/panda.urdf", [0, 0, 0], useFixedBase=True,
                                flags=p.URDF_USE_SELF_COLLISION_EXCLUDE_PARENT, physicsClientId=c)
        for j in FINGERS:
            p.changeDynamics(self.robot, j, lateralFriction=1.0, physicsClientId=c)
        self.friction, self.density, self.obj, self.save = friction, density, None, None
        self.realtime = False          # True = sleep 1/240 s per step so a GUI window plays at real speed

    # ------------------------------------------------------------------ scene
    def place_object(self, mesh_path, mesh, rng, xy=None, collision_path=None):
        """collision_path: optional V-HACD decomposition (one convex part per OBJ object) for non-convex meshes."""
        c = self.cid
        if self.obj is not None:
            p.removeBody(self.obj, physicsClientId=c)
        col = p.createCollisionShape(p.GEOM_MESH, fileName=collision_path or mesh_path, physicsClientId=c)
        vis = p.createVisualShape(p.GEOM_MESH, fileName=mesh_path, rgbaColor=[0.95, 0.6, 0.15, 1], physicsClientId=c)
        vol = abs(mesh.volume) if mesh.is_watertight else mesh.convex_hull.volume * 0.5
        mass = float(np.clip(vol * self.density, 0.03, 0.5))
        xy = xy if xy is not None else [rng.uniform(0.42, 0.62), rng.uniform(-0.2, 0.2)]
        yaw = rng.uniform(-np.pi, np.pi)
        q = p.getQuaternionFromEuler([0, 0, yaw])
        R = quat_to_R(q)
        zmin = (mesh.vertices @ R.T)[:, 2].min()
        self.obj = p.createMultiBody(mass, col, vis, [xy[0], xy[1], -zmin + 0.002], q, physicsClientId=c)
        p.changeDynamics(self.obj, -1, lateralFriction=self.friction, physicsClientId=c)
        self.reset_robot()
        for _ in range(360):                      # let it settle into a stable resting pose
            p.stepSimulation(physicsClientId=c)
        self.save = p.saveState(physicsClientId=c)
        return self.object_pose()

    def object_pose(self):
        pos, q = p.getBasePositionAndOrientation(self.obj, physicsClientId=self.cid)
        return make_T(quat_to_R(q), np.array(pos))

    def reset_robot(self, q=HOME, opening=0.04):
        for j, v in zip(ARM, q):
            p.resetJointState(self.robot, j, v, physicsClientId=self.cid)
        for j in FINGERS:
            p.resetJointState(self.robot, j, opening, physicsClientId=self.cid)
        self._hold(q, opening)

    def _hold(self, q, opening):
        p.setJointMotorControlArray(self.robot, ARM, p.POSITION_CONTROL, targetPositions=list(q),
                                    forces=[87] * 4 + [12] * 3, physicsClientId=self.cid)
        p.setJointMotorControlArray(self.robot, FINGERS, p.POSITION_CONTROL, targetPositions=[opening] * 2,
                                    forces=[40, 40], physicsClientId=self.cid)

    # ------------------------------------------------------------------ IK
    def ik(self, Tw):
        """IK for the panda_hand link to reach grasp-frame pose Tw (world). Returns (q, pos_err, ang_err)."""
        c = self.cid
        Rh = Tw[:3, :3] @ RZ90
        quat = R_to_quat(Rh).tolist()
        best = None
        for rest in (HOME, [0, 0, 0, -1.6, 0, 1.8, 0.785], [0.6, -0.3, 0, -2.0, 0, 2.2, 0.785], [-0.6, -0.3, 0, -2.0, 0, 2.2, 0.785]):
            for j, v in zip(ARM, rest):
                p.resetJointState(self.robot, j, v, physicsClientId=c)
            q = p.calculateInverseKinematics(self.robot, HAND, Tw[:3, 3].tolist(), quat, lowerLimits=LOWER.tolist(),
                                             upperLimits=UPPER.tolist(), jointRanges=(UPPER - LOWER).tolist(),
                                             restPoses=list(rest), maxNumIterations=200, residualThreshold=1e-5,
                                             physicsClientId=c)[:7]
            for j, v in zip(ARM, q):
                p.resetJointState(self.robot, j, v, physicsClientId=c)
            ls = p.getLinkState(self.robot, HAND, computeForwardKinematics=True, physicsClientId=c)
            pe = np.linalg.norm(np.array(ls[4]) - Tw[:3, 3])
            Ra = quat_to_R(ls[5])
            ae = np.arccos(np.clip((np.trace(Ra.T @ Rh) - 1) / 2, -1, 1))
            within = np.all(np.array(q) >= LOWER - 1e-3) and np.all(np.array(q) <= UPPER + 1e-3)
            score = pe + 0.05 * ae + (0 if within else 10)
            if best is None or score < best[3]:
                best = (np.array(q), pe, ae, score, within)
            if pe < 0.005 and ae < 0.05 and within:
                break
        return best[0], best[1], best[2], best[4]

    def _set_q(self, q, opening=0.04):
        for j, v in zip(ARM, q):
            p.resetJointState(self.robot, j, v, physicsClientId=self.cid)
        for j in FINGERS:
            p.resetJointState(self.robot, j, opening, physicsClientId=self.cid)

    def _contacts(self, a, b, links=None, margin=0.0):
        pts = p.getClosestPoints(a, b, margin, physicsClientId=self.cid)
        return [x for x in pts if (links is None or x[3] in links) and x[8] < -0.002]

    # ------------------------------------------------------------------ feasibility
    def feasibility(self, Tw, width_exceeds):
        """Return (feasible, reason, q_grasp, q_pre).
        Always checks against the scene as placed (restores the saved state first), so a previous
        execution that moved or lifted the object cannot influence the check."""
        if getattr(self, "save", None) is not None:
            p.restoreState(self.save, physicsClientId=self.cid)
        cp = (Tw[:3, :3] @ _CP.T).T + Tw[:3, 3]
        if cp[:, 2].min() < 0.003:
            return False, "table", None, None
        if width_exceeds:
            return False, "width", None, None
        pre = Tw.copy(); pre[:3, 3] -= Tw[:3, 2] * PREGRASP
        qg, pe, ae, ok = self.ik(Tw)
        if not (ok and pe < 0.01 and ae < 0.1):
            return False, "reach", None, None
        qp, pe2, ae2, ok2 = self.ik(pre)
        if not (ok2 and pe2 < 0.01 and ae2 < 0.1):
            return False, "reach", None, None
        arm_links = list(range(-1, 11))
        for q, check_obj in ((qg, False), (qp, True)):
            self._set_q(q)
            p.performCollisionDetection(physicsClientId=self.cid)
            if self._contacts(self.robot, self.table, links=arm_links):
                return False, "collision", None, None
            # arm links (not hand/fingers) must never touch the object; at pre-grasp nothing may
            links = arm_links if check_obj else list(range(-1, 7))
            if self._contacts(self.robot, self.obj, links=links):
                return False, "collision", None, None
        return True, "ok", qg, qp

    # ------------------------------------------------------------------ execution
    def execute(self, Tw, q_pre, record=None, lift=0.15):
        """Pre-grasp -> straight-line approach -> close -> lift. Returns 1 if object is lifted."""
        c = self.cid
        p.restoreState(self.save, physicsClientId=c)
        self._set_q(q_pre); self._hold(q_pre, 0.04)
        z0 = p.getBasePositionAndOrientation(self.obj, physicsClientId=c)[0][2]
        Rh = R_to_quat(Tw[:3, :3] @ RZ90).tolist()
        q = q_pre

        def go(target_pos, steps, opening):
            nonlocal q
            for k in range(steps):
                if k % 4 == 0:
                    q = p.calculateInverseKinematics(self.robot, HAND, target_pos(k / steps), Rh, lowerLimits=LOWER.tolist(),
                                                     upperLimits=UPPER.tolist(), jointRanges=(UPPER - LOWER).tolist(),
                                                     restPoses=list(q), maxNumIterations=50, physicsClientId=c)[:7]
                    self._hold(q, opening)
                self._step()
                if record is not None and k % record["every"] == 0:
                    record["cb"]()

        start = Tw[:3, 3] - Tw[:3, 2] * PREGRASP
        go(lambda s: (start + (Tw[:3, 3] - start) * min(1, s * 1.15)).tolist(), 160, 0.04)
        for k in range(120):
            self._hold(q, 0.0)
            self._step()
            if record is not None and k % record["every"] == 0:
                record["cb"]()
        go(lambda s: (Tw[:3, 3] + np.array([0, 0, lift * s])).tolist(), 240, 0.0)
        for k in range(60):
            self._step()
        z1 = p.getBasePositionAndOrientation(self.obj, physicsClientId=c)[0][2]
        touching = {x[3] for x in p.getContactPoints(self.robot, self.obj, physicsClientId=c)}
        return int((z1 - z0) > 0.08 and set(FINGERS) <= touching)

    def _step(self):
        p.stepSimulation(physicsClientId=self.cid)
        if self.realtime:
            time.sleep(1 / 240)

    def close(self):
        p.disconnect(self.cid)
