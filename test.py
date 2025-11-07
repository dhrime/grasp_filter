# test_view_grasps_fixed.py
import robotic as ry
from GraspFilter import GraspFilter

C = ry.Config()
C.addFile("config/maze-easy.g")

ego = "ego"
obj = "obj"
goal_xy = tuple(C.getFrame("goal").getPosition()[0:2])

gf = GraspFilter(C, "ego", "obj", phases=1)
res = gf.compute(goal_xy, return_debug=True)

gf.add_grasp_markers_on_object(
    C, res,
    radial_offset=0.05,
    draw_goal_ghost=True
)

C.view(True)
C.view_close()

