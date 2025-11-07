# grasp_ring_filter.py
import math
from typing import Dict, List, Tuple, Optional
import os, tempfile
import robotic as ry

Vec2 = Tuple[float, float]

class GraspFilter:

    def __init__(
        self,
        C: ry.Config,
        ego_name: str = "ego",
        obj_name: str = "obj",
        margin: float = 0.03,
        ring_scale: float = 1.0,

        target_spacing: float = 0.04,  # desired arc-length spacing along ring (m)
        theta0: float = 0.0,
        phases: int = 1,               # >1 to add interleaved (overlapping) samples
    ):

        self.C = ry.Config()

        g_str = C.write()
        fd, path = tempfile.mkstemp(suffix=".g")
        with os.fdopen(fd, "w") as f:
            f.write(g_str)
        self.C.addFile(path)
        os.unlink(path)

        self.ego_name = ego_name
        self.obj_name = obj_name

        self.margin = float(margin)
        self.ring_scale = float(ring_scale)

        self.target_spacing = float(target_spacing)
        self.theta0 = float(theta0)
        self.phases = int(phases)

        # --- ego geometry / z ---
        ego_fr = self.C.getFrame(self.ego_name)
        ego_sz = ego_fr.getSize()  # ssCylinder: [diam_x, diam_y, height, ...]
        if ego_sz is None or len(ego_sz) < 1:
            raise RuntimeError("Ego frame must have a valid ssCylinder size.")
        diam = float(ego_sz[0]) if len(ego_sz) == 1 else float(0.5 * (ego_sz[0] + ego_sz[1]))
        self.ego_radius = 0.5 * diam
        self.ego_z = float(ego_fr.getPosition()[2])
        self.ego_size = list(ego_sz)

        # --- object geometry / pose ---
        obj_fr = self.C.getFrame(self.obj_name)
        self.obj_size = obj_fr.getSize()  # ssBox: [sx, sy, sz, r]
        if self.obj_size is None or len(self.obj_size) < 2:
            raise RuntimeError("Object must be an ssBox (size at least [sx, sy, ...]).")
        self.obj_xy0 = (float(obj_fr.getPosition()[0]), float(obj_fr.getPosition()[1]))
        self.obj_z = float(obj_fr.getPosition()[2])


    def _estimate_ring_radius(self) -> float:
        sx, sy = float(self.obj_size[0]), float(self.obj_size[1])
        r = float(self.obj_size[3]) if len(self.obj_size) >= 4 else 0.0
        half_diag_eff = 0.5 * math.hypot(sx + 2.0 * r, sy + 2.0 * r)
        return (half_diag_eff + self.ego_radius + self.margin) * self.ring_scale

    def _decide_N(self, ring_r: float) -> int:
        s = max(0.02, self.target_spacing)
        N = max(8, math.ceil((2.0 * math.pi * ring_r) / s))
        if N % 8 != 0:
            N += (8 - (N % 8))
        return N

    def _ring_samples(self, center: Vec2, radius: float, N: int, theta0: float) -> List[Tuple[float, Vec2]]:
        out = []
        for k in range(N):
            th = theta0 + 2.0 * math.pi * (k / N)
            out.append((th, (center[0] + radius * math.cos(th),
                             center[1] + radius * math.sin(th))))
        return out

    def _set_xy(self, frame_name: str, xy: Vec2, z_fixed: Optional[float] = None) -> None:
        fr = self.C.getFrame(frame_name)
        z = self.ego_z if z_fixed is None else z_fixed
        fr.setPosition([float(xy[0]), float(xy[1]), float(z)])

    def _contact_point_on_object(self, center_xy: Vec2, theta: float) -> Vec2:
        sx, sy = float(self.obj_size[0]), float(self.obj_size[1])
        r = float(self.obj_size[3]) if len(self.obj_size) >= 4 else 0.0
        hx = max(1e-6, 0.5 * sx - r)
        hy = max(1e-6, 0.5 * sy - r)
        c, s = math.cos(theta), math.sin(theta)
        denom_x = abs(c) / hx
        denom_y = abs(s) / hy
        d = 1.0 / max(denom_x, denom_y, 1e-9)
        return (center_xy[0] + d * c, center_xy[1] + d * s)

    def _batch_check_ring(
        self,
        samples: List[Tuple[float, Vec2]],
        ignore_obj: bool,
        clone_tag: str,
    ) -> Tuple[List[Tuple[float, Vec2]], List[Tuple[float, Vec2, str]]]:

        # stash & disable real ego
        ego_fr = self.C.getFrame(self.ego_name)
        try:
            ego_contact_old = int(ego_fr.getAttributes().get("contact", 1))
        except Exception:
            ego_contact_old = 1
        ego_old_pos = list(ego_fr.getPosition())
        ego_fr.setContact(0)
        ego_fr.setPosition([9999.0, 9999.0, self.ego_z])

        # create clones
        clone_names: List[str] = []
        for i, (_th, pos) in enumerate(samples):
            name = f"{self.ego_name}__{clone_tag}_{i}"
            clone_names.append(name)
            f = self.C.addFrame(name)
            f.setShape(ry.ST.ssCylinder, self.ego_size)
            f.setColor([0.8, 0.8, 0.8, 0.0])  # transparent
            f.setPosition([pos[0], pos[1], self.ego_z])
            f.setContact(1)

        # collide once
        self.C.computeCollisions()
        collisions = self.C.getCollisions(belowMargin=0.0)

        # parse
        def _name(x): return x if isinstance(x, str) else x.name()
        clone_set = set(clone_names)
        blocked_flags = [False] * len(samples)
        blocked_by: List[Optional[str]] = [None] * len(samples)

        for (f1, f2, dist) in collisions:
            n1, n2 = _name(f1), _name(f2)
            is1, is2 = n1 in clone_set, n2 in clone_set
            if not (is1 or is2):
                continue
            if is1 and is2:  # ignore clone–clone contacts
                continue
            clone_name, other = (n1, n2) if is1 else (n2, n1)
            if ignore_obj and other == self.obj_name:
                continue
            idx = clone_names.index(clone_name)
            blocked_flags[idx] = True
            blocked_by[idx] = other

        feasible: List[Tuple[float, Vec2]] = []
        blocked: List[Tuple[float, Vec2, str]] = []
        for i, (th, pos) in enumerate(samples):
            if blocked_flags[i]:
                blocked.append((th, pos, blocked_by[i] or "unknown"))
            else:
                feasible.append((th, pos))

        # cleanup clones
        for name in clone_names:
            self.C.delFrame(name)
        ego_fr.setPosition(ego_old_pos)
        ego_fr.setContact(int(ego_contact_old))

        return feasible, blocked

    # main method
    def compute(
        self,
        goal_xy: Vec2,
        ring_scale: Optional[float] = None,
        theta0: Optional[float] = None,
        phases: Optional[int] = None,
    ) -> Dict:
        if ring_scale is not None:
            self.ring_scale = float(ring_scale)
        if theta0 is not None:
            self.theta0 = float(theta0)
        if phases is not None:
            self.phases = int(phases)

        ring_r = self._estimate_ring_radius()
        N = self._decide_N(ring_r)

        # phase shifts to interleave samples if requested
        # phases=2 -> second pass shifted by half a bin
        phase_shifts = [
            self.theta0 + (i / max(1, self.phases)) * (2.0 * math.pi / N)
            for i in range(self.phases)
        ]

        # build start samples
        start_samples: List[Tuple[float, Vec2]] = []
        for ph in phase_shifts:
            start_samples.extend(self._ring_samples(self.obj_xy0, ring_r, N, ph))

        # build goal samples
        self._set_xy(self.obj_name, goal_xy, z_fixed=self.obj_z)
        goal_samples: List[Tuple[float, Vec2]] = []
        for ph in phase_shifts:
            goal_samples.extend(self._ring_samples(goal_xy, ring_r, N, ph))

        start_ok, start_blocked = self._batch_check_ring(
            samples=start_samples, ignore_obj=False, clone_tag="start"
        )
        goal_ok, goal_blocked = self._batch_check_ring(
            samples=goal_samples, ignore_obj=False, clone_tag="goal"
        )

        # restore object
        self._set_xy(self.obj_name, self.obj_xy0, z_fixed=self.obj_z)

        # grasp points on the object for each feasible stance
        start_grasps = [
            {"theta": th, "pos": self._contact_point_on_object(self.obj_xy0, th)}
            for (th, _p) in start_ok
        ]
        goal_grasps = [
            {"theta": th, "pos": self._contact_point_on_object(goal_xy, th)}
            for (th, _p) in goal_ok
        ]

        out = {
            "start_center": self.obj_xy0,
            "goal_center": goal_xy,
            "ring_radius": ring_r,
            "N_effective": N,
            "phases": self.phases,
            "start": [{"theta": th, "pos": p} for th, p in start_ok],
            "goal":  [{"theta": th, "pos": p} for th, p in goal_ok],
            "start_grasps": start_grasps,
            "goal_grasps":  goal_grasps,
        }

        return out

    # Visualization
    def _obj_top_z(self) -> float:
        sz = self.obj_size  # ssBox: [sx, sy, sz, r]
        obj_thick = float(sz[2]) if len(sz) >= 3 else 0.1
        return self.obj_z + 0.5 * obj_thick

    def add_grasp_markers_on_object(
            self,
            C_live: ry.Config,
            result: Dict,
            start_color=(0.1, 0.8, 0.1, 1.0),
            goal_color=(0.1, 0.1, 0.85, 1.0),
            scale: float = 0.025,
            z_offset: float = 0.02,
            radial_offset: float = 0.05,
            draw_goal_ghost: bool = True,
            ghost_color=(0.0, 0.0, 1.0, 0.25),
    ) -> None:

        # object size and heights
        sx, sy = float(self.obj_size[0]), float(self.obj_size[1])
        sz = float(self.obj_size[2]) if len(self.obj_size) >= 3 else 0.1
        start_top_z = self.obj_z + 0.5 * sz + z_offset
        goal_top_z = self.obj_z + 0.5 * sz + z_offset

        gx, gy = result["goal_center"]
        if draw_goal_ghost:
            ghost = C_live.addFrame("obj_goal_ghost")
            ghost.setShape(ry.ST.ssBox, [
                sx, sy, sz,
                float(self.obj_size[3]) if len(self.obj_size) >= 4 else 0.0
            ])
            ghost.setColor(list(ghost_color))
            ghost.setPosition([gx, gy, self.obj_z])
            ghost.setContact(0)


        for i, it in enumerate(result.get("start_grasps", [])):
            th = float(it["theta"])
            px, py = it["pos"]
            px += radial_offset * math.cos(th)
            py += radial_offset * math.sin(th)
            f = C_live.addFrame(f"viz_grasp_start_{i}")
            f.setShape(ry.ST.sphere, [scale])
            f.setColor(list(start_color))
            f.setPosition([px, py, start_top_z])
            f.setContact(0)

        for i, it in enumerate(result.get("goal_grasps", [])):
            th = float(it["theta"])
            px, py = it["pos"]
            px += radial_offset * math.cos(th)
            py += radial_offset * math.sin(th)
            f = C_live.addFrame(f"viz_grasp_goal_{i}")
            f.setShape(ry.ST.sphere, [scale])
            f.setColor(list(goal_color))
            f.setPosition([px, py, goal_top_z])
            f.setContact(0)
