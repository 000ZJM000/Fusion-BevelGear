#Author-R. Marchese (原清单) / BevelPair V2
#Description-相交轴外啮合直锥齿轮副。保留回转、放样切除、圆周阵列建模流程。
import math
import traceback
import adsk.core as core
import adsk.fusion as fusion
import adsk

from .bevel_geometry import Params, solve, frames, check_mesh

COMMAND_ID = 'BevelPairV2_IntersectingAxes'
TITLE = '直锥齿轮副 · 可调轴交角 V2'
_handlers = []
real = core.ValueInput.createByReal
point = core.Point3D.create

# Fusion 实数值为 cm / rad，界面显示 mm / deg。
FIELDS = (
    ('shaftAngle', '轴交角 Σ', 'deg'),
    ('module', '大端模数 m', 'mm'),
    ('teeth1', '轮 1 齿数 z1', None),
    ('teeth2', '轮 2 齿数 z2', None),
    ('faceWidth', '齿宽 b', 'mm'),
    ('pressureAngle', '压力角 α', 'deg'),
    ('shift1', '轮 1 变位 x1', ''),
    ('shift2', '轮 2 变位 x2', ''),
    ('backlash', '总侧隙 j（变位前）', 'mm'),
    ('addendumFactor', '齿顶高系数 ha*', ''),
    ('clearanceFactor', '顶隙系数 c*', ''),
    ('rootFillet', '大端齿根圆角 Rf', 'mm'),
)


def read_inputs(inputs):
    values = {}
    for key, label, unit in FIELDS:
        obj = inputs.itemById(key)
        if unit is not None and not obj.isValidExpression:
            raise ValueError(f'请检查「{label}」的输入值及单位。')
        values[key] = obj.value
    p = Params(**values)
    pair = solve(p)
    check_mesh(p, pair)
    return p, pair


def transform(frame):
    matrix = core.Matrix3D.create()
    axes = [core.Vector3D.create(*v) for v in frame]
    if not matrix.setWithCoordinateSystem(point(0, 0, 0), *axes):
        raise RuntimeError('齿轮装配坐标系无效。')
    return matrix


def checked(obj, step):
    if not obj:
        raise RuntimeError(step + '失败。')
    if obj.healthState == fusion.FeatureHealthStates.ErrorFeatureHealthState:
        raise RuntimeError(step + '失败。' + obj.errorOrWarningMessage)
    return obj


def to_sketch(sketch, xyz):
    # 使用组件本地的三维坐标，避免假定 XZ 草图的 +Y 就是组件 +Z。
    v = sketch.modelToSketchSpace(point(*xyz))
    if abs(v.z) > 1e-5:
        raise RuntimeError(f'几何点偏离草图平面 {abs(v.z)*10:.6f} mm。')
    return point(v.x, v.y, 0)


def single_profile(sketch, name):
    if sketch.profiles.count != 1:
        raise RuntimeError(f'{name}应有 1 个闭合轮廓，实际为 {sketch.profiles.count} 个。')
    return sketch.profiles.item(0)


def make_blank(comp, gear):
    sketch = comp.sketches.add(comp.xZConstructionPlane)
    sketch.name = '毛坯截面与分锥母线'
    lines = sketch.sketchCurves.sketchLines
    pts = [to_sketch(sketch, (r, 0, z)) for r, z in gear.blank]
    first = lines.addByTwoPoints(pts[0], pts[1])
    last = first
    for pt in pts[2:]:
        last = lines.addByTwoPoints(last.endSketchPoint, pt)
    lines.addByTwoPoints(last.endSketchPoint, first.startSketchPoint)
    d, length = gear.delta, gear.plane_distance
    end = to_sketch(sketch, (length*math.sin(d), 0, length*math.cos(d)))
    line = lines.addByTwoPoints(sketch.originPoint, end)
    line.isConstruction = True
    revs = comp.features.revolveFeatures
    rev = revs.createInput(single_profile(sketch, '毛坯'), comp.zConstructionAxis,
                           fusion.FeatureOperations.NewBodyFeatureOperation)
    rev.setAngleExtent(False, real(2*math.pi))
    checked(revs.add(rev), '回转毛坯')
    return line


def cutter_plane(comp, line):
    planes = comp.constructionPlanes
    try:
        # 在齿轮组件内解析分锥母线。沿用旧版脚本的比例距离接口。
        path = comp.features.createPath(line, False)
        plane = planes.createInput()
        if not plane.setByDistanceOnPath(path, real(1.)):
            raise RuntimeError('无法在分锥母线末端定义平面。')
        return checked(planes.add(plane), '切削平面')
    except RuntimeError as err:
        raise RuntimeError(f'建立分锥母线末端的切削平面失败。{err}') from err


def make_gap(comp, line, gear):
    plane = cutter_plane(comp, line)
    sketch = comp.sketches.add(plane)
    sketch.name = '球面渐开线齿槽'
    curves = sketch.sketchCurves
    middle, segments = gear.cutter()
    sides = []
    sketch.isComputeDeferred = True
    try:
        for sign in (1, -1):
            start = end = None
            for chain in segments:
                pts = [to_sketch(sketch, (x, sign*y, z)) for x, y, z in chain]
                if end is not None:
                    pts[0] = end
                if len(pts) == 2:
                    edge = curves.sketchLines.addByTwoPoints(*pts)
                else:
                    fit = core.ObjectCollection.create()
                    for pt in pts:
                        fit.add(pt)
                    edge = curves.sketchFittedSplines.add(fit)
                if start is None:
                    start = edge.startSketchPoint
                end = edge.endSketchPoint
            sides.append((start, end))
        (left, top_l), (right, top_r) = sides
        curves.sketchLines.addByTwoPoints(top_l, top_r)
        curves.sketchArcs.addByThreePoints(right, to_sketch(sketch, middle), left)
    finally:
        sketch.isComputeDeferred = False

    lofts = comp.features.loftFeatures
    tool = lofts.createInput(fusion.FeatureOperations.CutFeatureOperation)
    tool.loftSections.add(single_profile(sketch, '齿槽'))
    tool.loftSections.add(line.startSketchPoint)
    tool.participantBodies = [comp.bRepBodies.item(0)]
    return checked(lofts.add(tool), '放样切除')


def create_single_bevel_gear(parent, index, frame, gear):
    occ = parent.occurrences.addNewComponent(transform(frame))
    comp = occ.component
    comp.name = f'轮 {index} · {gear.z} 齿 · δ={math.degrees(gear.delta):.3f}°'
    line = make_blank(comp, gear)
    cut = make_gap(comp, line, gear)
    patterns = comp.features.circularPatternFeatures
    coll = core.ObjectCollection.create()
    coll.add(cut)
    pat = patterns.createInput(coll, comp.zConstructionAxis)
    pat.quantity = real(gear.z)
    pat.patternComputeOption = fusion.PatternComputeOptions.OptimizedPatternCompute
    checked(patterns.add(pat), '齿槽圆周阵列')
    if comp.bRepBodies.count != 1 or not comp.bRepBodies.item(0).isSolid:
        raise RuntimeError(f'轮 {index} 未形成单一封闭实体。')
    for item in list(comp.sketches) + list(comp.constructionPlanes):
        item.isLightBulbOn = False
    return occ


def build(design, p, pair):
    if not design:
        raise ValueError('请先打开可建立内部组件的 Fusion 混合设计。')
    if hasattr(design, 'designIntent') and design.designIntent != fusion.DesignIntentTypes.HybridDesignIntentType:
        raise ValueError('当前文档不支持这组内部组件。请新建或打开混合设计（Hybrid）。')
    group = design.rootComponent.occurrences.addNewComponent(core.Matrix3D.create())
    comp = group.component
    comp.name = (f'直锥齿轮副 {p.teeth1}∶{p.teeth2} · Σ={math.degrees(p.shaftAngle):.3f}°'
                 f' · m={p.module*10:g}')
    for i, (frame, gear) in enumerate(zip(frames(p), pair.gears), 1):
        try:
            create_single_bevel_gear(comp, i, frame, gear)
        except Exception as err:
            raise RuntimeError(f'轮 {i} 建模失败。{err}') from err
    return group


def bind(event, handler):
    event.add(handler)
    _handlers.append(handler)


def update_text(inputs):
    try:
        p, pair = read_inputs(inputs)
        info = pair.summary()
        if p.faceWidth > pair.distance/3:
            info += '\n齿宽超过外锥距的 1/3，建议复核小端尺寸。'
    except ValueError as err:
        info = str(err)
    inputs.itemById('result').text = info


class Changed(core.InputChangedEventHandler):
    def notify(self, args):
        if args.input.id != 'result':
            update_text(args.inputs)


class Validate(core.ValidateInputsEventHandler):
    def notify(self, args):
        try:
            read_inputs(args.inputs)
            args.areInputsValid = True
        except (ValueError, ArithmeticError, RuntimeError):
            args.areInputsValid = False


class Execute(core.CommandEventHandler):
    def notify(self, args):
        try:
            p, pair = read_inputs(args.command.commandInputs)
            app = core.Application.get()
            build(fusion.Design.cast(app.activeProduct), p, pair)
        except Exception as err:
            # 在 Fusion 命令事务内回滚，避免第二轮失败留下半组零件。
            args.executeFailed = True
            args.executeFailedMessage = str(err)
            core.Application.get().log(traceback.format_exc())


class Destroy(core.CommandEventHandler):
    def notify(self, args):
        adsk.terminate()


class Created(core.CommandCreatedEventHandler):
    def notify(self, args):
        try:
            cmd = args.command
            cmd.isExecutedWhenPreEmpted = False
            bind(cmd.destroy, Destroy())
            inputs = cmd.commandInputs
            defaults = Params()
            for key, label, unit in FIELDS:
                value = getattr(defaults, key)
                if unit is None:
                    inputs.addIntegerSpinnerCommandInput(key, label, 5, 500, 1, value)
                else:
                    inputs.addValueInput(key, label, unit, real(value))
            inputs.itemById('shaftAngle').tooltip = '从公共锥顶分别指向两轮大端的轴线夹角，默认 90°。'
            inputs.itemById('backlash').tooltip = '两轮均分，x1+x2=0 时等于大端分度圆总侧隙。'
            box = inputs.addTextBoxCommandInput('result', '', ' ', 5, True)
            box.isFullWidth = True
            update_text(inputs)
            bind(cmd.inputChanged, Changed())
            bind(cmd.validateInputs, Validate())
            bind(cmd.execute, Execute())
        except Exception:
            core.Application.get().userInterface.messageBox(traceback.format_exc(), TITLE)


def run(context):
    app = core.Application.get()
    try:
        defs = app.userInterface.commandDefinitions
        old = defs.itemById(COMMAND_ID)
        if old:
            old.deleteMe()
        _handlers.clear()
        cmd = defs.addButtonDefinition(COMMAND_ID, TITLE, '在混合设计中生成共锥顶的两只直锥齿轮', '')
        bind(cmd.commandCreated, Created())
        cmd.execute()
        adsk.autoTerminate(False)
    except Exception:
        app.userInterface.messageBox(traceback.format_exc(), TITLE)


def stop(context):
    cmd = core.Application.get().userInterface.commandDefinitions.itemById(COMMAND_ID)
    if cmd:
        cmd.deleteMe()
    _handlers.clear()
