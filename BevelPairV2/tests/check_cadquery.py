"""可选的离线实体检查。需 CadQuery 2.8，采用相同毛坯、刀槽和装配矩阵。"""
from math import pi, radians
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cadquery as cq
from bevel_geometry import Params, solve, frames, check_mesh

O, Z = (0, 0, 0), (0, 0, 1)


def cutter_wire(gear):
    middle, segments = gear.cutter()
    sides = []
    for sign in (1, -1):
        edges = []
        for pts in segments:
            v = [cq.Vector(x, sign*y, z) for x, y, z in pts]
            edges.append(cq.Edge.makeLine(*v) if len(v) == 2 else cq.Edge.makeSpline(v))
        sides.append(edges)
    left, right = sides
    root = cq.Edge.makeThreePointArc(left[0].startPoint(), cq.Vector(*middle), right[0].startPoint())
    top = cq.Edge.makeLine(left[-1].endPoint(), right[-1].endPoint())
    return cq.Wire.assembleEdges(left + right + [root, top])


def model(gear):
    blank = cq.Workplane("XZ").polyline(gear.blank).close().revolve().val()
    profile = cutter_wire(gear)
    # 截去毛坯内端以外的刀尖，避免所有阵列实例在锥顶共点。
    inner = .7*(1.-gear.width/gear.distance)
    cutter = cq.Solid.makeLoft([profile.scale(inner), profile], ruled=True)
    assert blank.isValid() and cutter.isValid()
    tools = [cutter.rotate(O, Z, 360*i/gear.z) for i in range(gear.z)]
    body = blank.cut(*tools)
    assert body.isValid() and len(body.Solids()) == 1 and 0 < body.Volume() < blank.Volume()
    return body


def check(deg, z1, z2, steps=5):
    p = Params(teeth1=z1, teeth2=z2, shaftAngle=radians(deg))
    pair = solve(p)
    check_mesh(p, pair)
    print(f'{deg} deg, {z1}/{z2}', flush=True)
    bodies = [model(g) for g in pair.gears]
    print('volumes (mm^3)', [round(b.Volume()*1000, 3) for b in bodies], flush=True)
    for i in range(steps):
        axes = frames(p, 2*pi*i/(z1*steps))
        a, b = [body.moved(cq.Plane(O, x, z).location) for body, (x, y, z) in zip(bodies, axes)]
        # 求实体公共部分。另用最小距离检查，防止布尔空结果误报通过。
        overlap = a.intersect(b).Volume()*1000
        gap = a.distance(b)*10
        print(f'{i}/{steps}: common mm^3={overlap:.8f}, distance mm={gap:.6f}', flush=True)
        assert abs(overlap) < 1.e-6 and gap > 1.e-5


if __name__ == '__main__':
    if len(sys.argv) > 1:
        check(*map(int, sys.argv[1:]))
    else:
        for case in [(60, 15, 30), (90, 15, 30), (110, 15, 30), (120, 24, 24)]:
            check(*case)
