"""直锥齿轮副 V2 • 纯几何。长度统一用 cm，角度统一用 rad。
局部 +Z 从锥顶指向轮背，+X 是第一个齿槽中心。Fusion 与离线测试共用。
"""
from dataclasses import dataclass
from math import (acos, asin, atan, atan2, cos, degrees, isfinite, pi, radians,
                  remainder, sin, sqrt, tan)


@dataclass(frozen=True)
class Params:
    module: float = .2
    teeth1: int = 15
    teeth2: int = 30
    shaftAngle: float = pi / 2
    faceWidth: float = 1.2
    pressureAngle: float = radians(20)
    shift1: float = 0.
    shift2: float = 0.
    backlash: float = .01
    addendumFactor: float = 1.
    clearanceFactor: float = .25
    rootFillet: float = .03


def unit(x):
    return max(-1., min(1., x))


def roll(theta, base):
    # 球面上从基锥切点到齿廓点的大圆弧长（单位球）。
    return acos(unit(cos(theta) / cos(base))) if theta > base else 0.


def involute(theta, base):
    t = roll(theta, base)
    return t / sin(base) - atan2(sin(t), sin(base) * cos(t))


def direction(theta, phi):
    return sin(theta) * cos(phi), sin(theta) * sin(phi), cos(theta)


def frames(p, turn=0.):
    """列向量 (X, Y, Z)，turn 为轮 1 的自转角。两轮相对转速为 -z1/z2。"""
    s, c = sin(p.shaftAngle), cos(p.shaftAngle)

    def spin(x, y, z, angle):
        u, v = cos(angle), sin(angle)
        return (tuple(u*a + v*b for a, b in zip(x, y)),
                tuple(-v*a + u*b for a, b in zip(x, y)), z)

    return (spin((1., 0., 0.), (0., -1., 0.), (0., 0., -1.), turn),
            spin((-c, 0., -s), (0., 1., 0.), (s, 0., -c),
                 (pi - turn * p.teeth1) / p.teeth2))


@dataclass(frozen=True)
class Gear:
    z: int
    delta: float
    distance: float
    width: float
    ha: float
    hf: float
    base: float
    pitch_gap: float
    fillet: float

    @property
    def tip(self):
        return self.delta + atan(self.ha / self.distance)

    @property
    def root(self):
        return self.delta - atan(self.hf / self.distance)

    @property
    def blank(self):
        """回转截面，(半径, 轴向坐标)，与原版相同的直线收缩。"""
        s, c = sin(self.delta), cos(self.delta)
        r, h = self.distance * s, self.distance * c
        # 毛坯根部略高于刀底，为端面留出布尔切除余量。
        hf = self.hf - min(.02 * (2*r/self.z), .1*self.hf)
        a, b = r - hf*c, h + hf*s
        d, e = r + self.ha*c, h - self.ha*s
        k = 1 - self.width / self.distance
        return [(0., b), (a, b), (d, e), (k*d, k*e), (k*a, k*b), (0., k*b)]

    def half_gap(self, theta):
        # 基锥以下按等方位角接至齿根，工作齿面用球面渐开线。
        return self.pitch_gap + involute(theta, self.base) - involute(self.delta, self.base)

    def blend(self):
        """在单位球上用与齿根及齿面相切的小圆过渡，返回接触极角、圆心方位角。"""
        rho = self.fillet
        if not rho:
            return self.root, self.half_gap(self.root)

        def offset(t):
            ca = min(1., sin(self.base)/sin(t))
            sa = sqrt(max(0., 1. - ca*ca))
            # 齿面点沿朝向槽内的单位法向，在球面上移动 rho。
            z = cos(rho)*cos(t) - sin(rho)*sa*sin(t)
            phi = self.half_gap(t) - atan2(sin(rho)*ca,
                                           cos(rho)*sin(t) + sin(rho)*sa*cos(t))
            return z, phi

        lo, hi = self.root, self.delta
        target = cos(self.root + rho)
        if rho >= hi-lo or offset(hi)[0] >= target:
            raise ValueError('齿根圆角过大，已侵入分度线。请减小圆角半径。')
        for _ in range(45):
            mid = (lo + hi) * .5
            if offset(mid)[0] > target:
                lo = mid
            else:
                hi = mid
        phi = offset(hi)[1]
        if phi <= 1e-6:
            raise ValueError('两侧齿根圆角相交。请减小圆角半径。')
        return hi, phi

    def gap_at(self, theta):
        """含过渡段的齿槽半角，供离线干涉检查。"""
        t, phi = self.blend()
        if not self.fillet or theta >= t:
            return self.half_gap(theta)
        c = self.root + self.fillet
        # 用半正矢公式避免小圆半径很小时的相减消差。
        h = (sin(self.fillet/2)**2 - sin((c-theta)/2)**2) / (sin(theta)*sin(c))
        return phi + 2*asin(sqrt(max(0., min(1., h))))

    @property
    def plane_distance(self):
        # 多伸出大端，避免刀具端面与毛坯相切。
        return self.distance * 1.05

    def project(self, theta, phi):
        v = direction(theta, phi)
        den = v[0]*sin(self.delta) + v[2]*cos(self.delta)
        if den <= 0:
            raise ValueError('切削投影越界，请调整齿数或齿高。')
        return tuple(a * self.plane_distance / den for a in v)

    def cutter(self):
        """返回切削平面上的局部 3D 点。右侧各段从根到顶，另一侧关于 XZ 镜像。"""
        start, phi = self.blend()
        segments = []
        if self.fillet:
            blend = [self.root + (start-self.root)*(1-cos(pi*i/16)) for i in range(9)]
            segments.append([self.project(t, self.gap_at(t)) for t in blend])
        # 刀槽的封口弦必须全部在齿顶锥外。
        ext = self.tip + atan(.25 * (2*sin(self.delta)/self.z))
        while True:
            q = self.project(ext, self.half_gap(ext))
            if atan2(q[0], q[2]) > self.tip + 1e-6:
                break
            ext += .25 * (self.tip-self.delta)
            if ext > self.tip + .4:
                raise ValueError('齿槽外端无法封口，请增加齿数或调整齿高。')
        # 分段采样，基锥以下直线，基锥以上按展角加密；精确包含分度点。
        if self.base - start > 1e-6:
            segments.append([self.project(t, self.half_gap(t)) for t in (start, self.base)])
            start = self.base
        knots = []
        for a, b in ((start, self.delta), (self.delta, ext)):
            for i in range(13):
                if knots and not i:
                    continue
                u = i/12
                knots.append(a + (b-a)*(u*u if a == self.base else u))
        segments.append([self.project(t, self.half_gap(t)) for t in knots])
        middle = self.project(self.root, 0.)
        return middle, segments


@dataclass(frozen=True)
class Pair:
    gears: tuple
    distance: float
    backlash: float
    contact_ratio: float
    angle_limit: float

    def summary(self):
        a, b = self.gears
        return (f'分锥角 {degrees(a.delta):.3f}° / {degrees(b.delta):.3f}°\n'
                f'外锥距 {10*self.distance:.3f} mm，净侧隙 {10*self.backlash:.3f} mm\n'
                f'理论重合度 {self.contact_ratio:.2f}，轴交角须小于 {degrees(self.angle_limit):.3f}°')


def check_mesh(p, pair, steps=80):
    """在两齿顶锥相交的球面区域抽样，一次检查任意转角下的齿厚区间。

    在同一射线上，轮1和轮2相位随转动的变化量相反。两轮同时占有这条
    射线的条件，只取决于方位角乘齿数之和（模 2π）和两齿槽半角之和。
    这是几何筛查，未模拟变形、加工误差及拟合样条的局部误差。
    """
    a, b = pair.gears
    sigma = p.shaftAngle
    cs, ss = cos(sigma), sin(sigma)

    def samples(g, other):
        lower = max(g.root, sigma - other.tip)
        for i in range(steps + 1):
            t = lower + (g.tip - lower)*i/steps
            yield t, sin(t), cos(t), g.z*g.gap_at(t)

    second = list(samples(b, a))
    for t1, s1, c1, g1 in samples(a, b):
        for t2, s2, c2, g2 in second:
            if (t1+t2 <= sigma + 1e-11 or t1+t2+sigma > 2*pi
                    or abs(t1-t2) > sigma):
                continue
            # 球面余弦定理；两个局部 +Y 方向相反。
            u = acos(unit((c2-cs*c1)/(ss*s1)))
            v = acos(unit((c1-cs*c2)/(ss*s2)))
            skew = abs(remainder(a.z*u - b.z*v, 2*pi))
            if g1+g2-pi-skew < -1.e-5:
                raise ValueError('滚动采样发现齿面干涉。请增加齿数或侧隙，或减小齿顶高、圆角。')


def solve(p):
    if not all(isfinite(a) for a in vars(p).values()):
        raise ValueError('参数中含无效数字。')
    m, z1, z2, sigma, alpha = p.module, p.teeth1, p.teeth2, p.shaftAngle, p.pressureAngle
    if not all(isinstance(z, int) and 5 <= z <= 500 for z in (z1, z2)):
        raise ValueError('齿数须为 5～500 的整数。')
    if m <= 0 or p.faceWidth <= 0:
        raise ValueError('模数和齿宽须大于 0。')
    if not 0 < alpha < pi/2:
        raise ValueError('压力角须在 0° 与 90° 之间。')
    if p.addendumFactor <= 0 or min(p.clearanceFactor, p.backlash, p.rootFillet) < 0:
        raise ValueError('齿顶高系数须为正，顶隙、侧隙和圆角不能为负。')
    limit = acos(-min(z1, z2)/max(z1, z2))
    if not 0 < sigma < limit - 1e-10:
        raise ValueError(f'{z1}/{z2} 齿的外啮合直锥齿轮要求 0° < 轴交角 < {degrees(limit):.4f}°。'
                         '请减小轴交角或使两齿数更接近。')
    s, c = sin(sigma), cos(sigma)
    d1 = atan2(z1*s, z2 + z1*c)
    d2 = atan2(z2*s, z1 + z2*c)
    distance = m*z1/(2*sin(d1))
    if p.faceWidth >= distance - 1e-6:
        raise ValueError(f'齿宽必须小于外锥距 {10*distance:.4f} mm。')
    if distance > 1e4:
        raise ValueError('锥距过大，超出建模范围。请增加轴交角或减小模数。')
    shifts = p.shift1 + p.shift2
    net = p.backlash - 2*m*shifts*tan(alpha)
    if net < -1e-10 or shifts > p.clearanceFactor + 1e-10:
        raise ValueError('变位之和过大，齿侧或齿顶将干涉。建议 x1 和 x2 互为相反数。')
    gears = []
    for i, (z, d, x) in enumerate(((z1, d1, p.shift1), (z2, d2, p.shift2)), 1):
        ha = m*(p.addendumFactor + x)
        hf = m*(p.addendumFactor + p.clearanceFactor - x)
        base = asin(sin(d)*cos(alpha))
        # 总侧隙由两个轮均分，齿槽每侧增量为 j/(4*r)。
        gap = (pi/2 - 2*x*tan(alpha) + p.backlash/(2*m))/z
        gear = Gear(z, d, distance, p.faceWidth, ha, hf, base, gap, atan(p.rootFillet/distance))
        if min(ha, hf) <= 0 or gear.root <= 1e-6:
            raise ValueError(f'轮 {i} 的齿高或齿根半径无效，请调整变位、齿高或齿数。')
        if gear.half_gap(gear.root) <= 1e-6 or gear.half_gap(gear.tip) >= pi/z - 1e-6:
            raise ValueError(f'轮 {i} 的齿顶或齿槽过窄，请减小侧隙、齿高或调整变位。')
        gear.blend()
        gears.append(gear)
    # 有效接触长度受另一轮工作齿面下限（基锥或圆角切点）截断。
    up, down = [], []
    for g in gears:
        pitch = roll(g.delta, g.base)
        up.append(roll(g.tip, g.base) - pitch)
        down.append(pitch - roll(g.blend()[0], g.base))
    contact = (min(up[0], down[1]) + min(up[1], down[0])) / (2*pi*sin(gears[0].base)/z1)
    if contact < 1.:
        raise ValueError(f'理论重合度仅 {contact:.3f}，无法保证连续啮合。请增加齿数或调整齿高、压力角。')
    return Pair(tuple(gears), distance, max(0., net), contact, limit)
