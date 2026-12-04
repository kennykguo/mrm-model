"""Draw companion optical and thermal views of the eight-ring bus."""
import base64
import hashlib
import json
import subprocess
import sys
from functools import lru_cache
from html import escape
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from build_excalidraw_atlas import Drawing, scene

INK, GREY, BLUE, HEAT, LINE = "#20252b", "#566471", "#246a9d", "#ab4e24", "#ccd5db"
CENTERS = range(163, 1627, 183)
SOURCE = 3
LANES = "ABCDEFGH"


@lru_cache(None)
def render_math(tex):
    command = ["node", str(ROOT / "tools/katex/tex2svg.js")]
    result = subprocess.run(command, input=json.dumps([tex]), text=True,
                            capture_output=True, check=True)
    return json.loads(result.stdout)["items"][0]


class Sheet:
    def __init__(self, name):
        self.name = name
        self.d = Drawing(name, "", "", "")
        self.d.elements.clear()
        self.svg = []
        self.files = {}

    def text(self, x, y, words, size=22, color=INK, center=False):
        anchor = "middle" if center else "start"
        self.svg.append(f'<text x="{x}" y="{y+size}" text-anchor="{anchor}" '
                        f'font-family="SFMono-Regular,Menlo,monospace" font-size="{size}" '
                        f'fill="{color}">{escape(words)}</text>')
        width = len(words)*size*.61
        e = self.d.text(x, y, words)
        e.update(x=float(x-width/2 if center else x), width=width, height=size*1.25,
                 fontSize=size, fontFamily=3, strokeColor=color,
                 textAlign="center" if center else "left")

    def path(self, points, color=LINE, width=2, arrow=False):
        points = [(float(x),float(y)) for x,y in points]
        coords = " ".join(f"{x},{y}" for x,y in points)
        self.svg.append(f'<polyline points="{coords}" stroke="{color}" '
                        f'stroke-width="{width}" fill="none" stroke-linejoin="round"/>')
        item = self.d.path(points)
        item.update(strokeColor=color,strokeWidth=width,roughness=0)
        if arrow:
            a,b = map(np.array,points[-2:])
            direction = (b-a)/np.linalg.norm(b-a)
            side = np.array([-direction[1],direction[0]])
            self.path([b-12*direction+5*side,b,b-12*direction-5*side],color,width)

    def ring(self,x,y,r,color,fill="white"):
        self.svg.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill}" '
                        f'stroke="{color}" stroke-width="4"/>')
        self.d.shape("ellipse",float(x-r),y-r,2*r,2*r).update(
            strokeColor=color,backgroundColor=fill,strokeWidth=4,roughness=0)

    def math(self,x,y,tex,size=26,color=INK):
        item=render_math(tex)
        w,h=item["w"]*size,item["h"]*size
        svg=item["svg"].replace("<svg ",f'<svg width="{w}" height="{h}" color="{color}" ')
        url="data:image/svg+xml;base64,"+base64.b64encode(svg.encode()).decode()
        key=hashlib.sha1(svg.encode()).hexdigest()
        self.files[key]=dict(id=key,mimeType="image/svg+xml",created=1,dataURL=url)
        self.d.element("image",x,y,w,h,fileId=key,status="saved",scale=[1,1],
                       crop=None,customData={"latex":tex})
        self.svg.append(f'<image x="{x}" y="{y}" width="{w}" height="{h}" href="{url}"/>')

    def save(self, height=930):
        body="\n".join(self.svg)
        (OUT/f"{self.name}.svg").write_text(
            f'<svg xmlns="http://www.w3.org/2000/svg" width="1600" height="{height}" viewBox="0 0 1600 {height}">'
            '<rect width="100%" height="100%" fill="white"/>'+body+'</svg>')
        native=scene(self.d.elements)
        native["files"]=self.files
        (OUT/f"{self.name}.excalidraw").write_text(json.dumps(native,indent=2)+"\n")


def arc(sheet, x, y, radius, start, stop, color):
    angles = np.linspace(start, stop, 22)
    sheet.path([(x+radius*np.cos(a), y+radius*np.sin(a)) for a in angles],
               color, 2, True)


def diamond(sheet, x, y, r):
    sheet.path([(x-r,y),(x,y-r),(x+r,y),(x,y+r),(x-r,y)], INK, 2)


def bank(sheet, heat=False):
    sheet.path([(28,111),(1570,111)], GREY if heat else BLUE, 3, True)
    for index,x in enumerate(CENTERS):
        lane = LANES[index]
        color = HEAT if index == SOURCE else INK
        sheet.ring(x,159,43,color,"#fff1e8" if index == SOURCE else "white")
        sheet.math(x-10,150,lane,25,color)
        sheet.path([(x+54,207),(x-54,207)],GREY,2,True)
        if not heat:
            for y in (116,202):
                sheet.ring(x,y,4,GREY)
            for dx in (-43,43):
                diamond(sheet,x+dx,159,5)
            sheet.math(x-98,72,rf"P_{{{lane}}}",24,BLUE)


def field_pair(sheet, x, guide_y, name, left):
    """Place the incident and outgoing fields beside their physical port."""
    sheet.text(x+33,guide_y-79,name,19,INK,True)
    for incoming in (True,False):
        y = guide_y-21 if incoming else guide_y+21
        # Incident fields travel toward the ring from their own port.
        rightward = left == incoming
        a,b = (x+78,x+132) if rightward else (x+132,x+78)
        color = BLUE if incoming else GREY
        sheet.math(x-16,y-12,rf"{'s' if incoming else 'o'}_{{\rm {name}}}",21,color)
        sheet.path([(a,y),(b,y)],color,2,True)


def optical_drawing():
    s=Sheet("optical-cascade")
    bank(s)
    s.text(35,18,"optical bus",23,BLUE)
    s.math(213,20,r"\lambda_\ell",26,BLUE)
    s.math(958,18,r"P_A=b_{\rm in,A}P_{\rm laser}",24,BLUE)
    s.math(1494,72,r"P_{\rm out}",25,BLUE)
    for i,x in enumerate(CENTERS[:-1]):
        a,b=LANES[i:i+2]
        s.math(x+6,242,rf"P_{b}=b_{{{a}{b}}}\,\mathcal{{T}}_{a}P_{a}",18,BLUE)
    s.path([(42,302),(1558,302)])
    s.text(62,314,"ring D · four ports",24)
    x,y,r=481,610,145
    s.ring(x,y,r,INK)
    for h,side,k in ((444,-1,"bus"),(776,1,"drop")):
        s.path([(55,h),(889,h)],GREY,3)
        s.path([(x,h),(x,y+side*r)],GREY,2)
        s.ring(x,y+side*r,8,GREY)
        s.math(x+22,h+(-41 if side<0 else 15),rf"(t_{{\rm {k}}},\,-i k_{{\rm {k}}})",23)
    field_pair(s,90,444,"input",True)
    field_pair(s,701,444,"through",False)
    field_pair(s,90,776,"drop",True)
    field_pair(s,701,776,"add",False)
    for dx,which in ((-r,"a"),(r,"b")):
        diamond(s,x+dx,y,11)
        s.text(x+dx+(-166 if dx<0 else 30),y-31,"scatterer "+which,17,GREY)
        s.math(x+dx+(-76 if dx<0 else 32),y+3,rf"\rho_{which}",23)
    arc(s,x,y,108,3.75,5.9,BLUE)
    arc(s,x,y,108,2.75,.4,GREY)
    s.math(x-34,y-65,r"u_{\rm CW}",26,BLUE)
    s.math(x-35,y+45,r"v_{\rm CCW}",26,GREY)
    s.math(964,362,r"s_{p},\ o_{p}",27)
    s.text(1120,358,"incident / outgoing field",19)
    s.math(964,440,r"\mathcal{T}_i=P_i^{\rm through}/P_i",28,BLUE)
    s.text(964,496,"ring power transmission",19,GREY)
    s.math(964,565,r"b_{ij}=P_j/P_i^{\rm through}",28,BLUE)
    s.text(964,621,"waveguide power transmission",19,GREY)
    s.math(964,697,r"P_{\rm out}=b_{H\rm o}\,\mathcal{T}_H P_H",28,BLUE)
    s.text(964,751,"output waveguide",19,GREY)
    s.math(62,864,r"\rho_a=\rho_b=\rho(\phi)",24)
    s.math(660,864,r"P_{\rm abs,D}=\sum_{\ell}\left\langle\eta_D P_{\rm loss,D,\ell}\right\rangle_{\rm bit}",26,HEAT)
    s.save()


def thermal_drawing():
    from mrm import params
    from mrm.plant import thermal

    system = params.assembly_device_worlds(params.io_load_device("g26"), uncertainty="nominal",
                            variation="off").thermal.system
    sheet = Sheet("thermal-crosstalk")
    green = "#377662"
    sheet.text(50, 25, "thermal lags", 34)
    sheet.text(50, 80, "G26 · nominal", 19, GREY)

    def marker(x, y, kind):
        if kind == thermal.LAG_OPT_SELF:
            sheet.ring(x, y, 3, HEAT, HEAT)
        elif kind == thermal.LAG_OPT_CROSS_RING:
            sheet.path([(x,y-5),(x+5,y),(x,y+5),(x-5,y),(x,y-5)], BLUE, 2)
        elif kind == thermal.LAG_OPT_OTHER:
            sheet.path([(x-4,y),(x+4,y)], green, 2)
            sheet.path([(x,y-4),(x,y+4)], green, 2)
        else:
            sheet.path([(x-3.5,y),(x+3.5,y)], GREY, 2)

    sheet.text(327, 8, "initial thermal pass · new power input", 17, GREY)
    for x, kind, name, power, timing in (
        (327, thermal.LAG_EXOGENOUS, "LAG_EXOGENOUS", "known external power", "substep endpoints"),
        (625, thermal.LAG_OPT_CROSS_RING, "LAG_OPT_CROSS_RING", "source-ring absorption", "previous substep"),
        (949, thermal.LAG_OPT_SELF, "LAG_OPT_SELF", "none yet", "local absorption unknown"),
        (1261, thermal.LAG_OPT_OTHER, "LAG_OPT_OTHER", "none yet", "updated power after solve"),
    ):
        marker(x, 53, kind)
        sheet.text(x + 15, 39, name, 19)
        sheet.text(x + 15, 66, power, 17)
        sheet.text(x + 15, 89, timing, 16, GREY)
    sheet.path([(48,128),(1552,128)])
    sheet.text(51,166,"observer",20,GREY)
    sheet.math(194,165,r"T",25)
    sheet.text(51,254,"source",20,GREY)
    sheet.math(158,253,r"P",25)
    group_x = [340+154*i for i in range(len(LANES))]
    sheet.path([(253,153),(1487,153)],BLUE,2,True)
    for x,lane in zip(group_x,LANES):
        sheet.ring(x,183,24,INK)
        sheet.text(x,170,lane,20,INK,True)
    observer_x = {}
    for i,(kind,ring) in enumerate(zip(system.obs_kind,system.obs_ring)):
        if kind == thermal.OBS_TEMP:
            x, label = 1520, "die"
        else:
            offset, label = {thermal.OBS_RING:(-43,"ring"),thermal.OBS_HEATER:(0,"h"),
                             thermal.OBS_PD:(43,"PD")}[kind]
            x = group_x[ring]+offset
        observer_x[i] = x
        sheet.text(x,236,label,16,GREY,True)

    source_y = {}
    source_labels = {thermal.SRC_HEATER:"heater",thermal.SRC_WG:"absorption",
                     thermal.SRC_JUNCTION:"junction",thermal.SRC_DRIVER:"driver"}
    for ring,lane in enumerate(LANES):
        top = 295 + 104*ring
        sheet.path([(48,top-7),(1552,top-7)],LINE,1)
        sheet.ring(80,top+43,21,INK)
        sheet.text(80,top+30,lane,20,INK,True)
        indices = [i for i,r in enumerate(system.src_ring) if r==ring]
        for j,i in enumerate(indices):
            y = top+9+j*24
            source_y[i] = y
            sheet.text(131,y-11,source_labels[system.src_kind[i]],16,GREY)
    boundary = 295 + len(LANES)*104
    sheet.path([(48,boundary-7),(1552,boundary-7)],LINE,1)
    sites = {"aggressor":"aggressor","aggressor_pd_adjacent":"PD-adjacent aggressor"}
    for j,i in enumerate(system.aggressor_src):
        y = boundary+14+j*34
        source_y[i] = y
        sheet.text(49,y-11,sites[system.src_names[i]],17,GREY)
    for x in [x+77 for x in group_x]:
        sheet.path([(x,231),(x,boundary+68)],LINE,1)

    paths = {}
    for m, (src, obs) in enumerate(zip(system.lag_src,system.lag_obs)):
        paths.setdefault((src,obs),[]).append(m)
    for (src,obs), lags in paths.items():
        for j,m in enumerate(lags):
            x = observer_x[obs] + (j-(len(lags)-1)/2)*9
            y = source_y[src]
            start = len(sheet.d.elements)
            sheet.svg.append(f'<g><title>lag {m} · {escape(system.src_names[src])} → '
                             f'{escape(system.obs_names[obs])}</title>')
            marker(x,y,system.lag_kind[m])
            sheet.svg.append('</g>')
            for element in sheet.d.elements[start:]:
                element["groupIds"] = [f"lag-{m}"]
                element["customData"] = {"lagIndex":m, "source":system.src_names[src],
                                          "observer":system.obs_names[obs]}
    sheet.text(51,1230,"h · heater resistor",17,GREY)
    sheet.text(439,1230,"PD · monitor photodiode",17,GREY)
    sheet.text(923,1230,"die · temperature sensor",17,GREY)
    sheet.save(height=1290)


def thermal_overview():
    from itertools import combinations

    from mrm import params
    from mrm.plant import thermal

    system = params.assembly_device_worlds(params.io_load_device("g26"), uncertainty="nominal", variation="off").thermal.system
    s = Sheet("thermal-paths")

    def centered_math(x, y, tex, size, color=INK):
        width = size * render_math(tex)["w"]
        s.math(x - width / 2, y, tex, size, color)

    def resistor(x, y):
        points = [(-39, 0), (-27, 0), (-22, -8), (-14, 8), (-6, -8),
                  (2, 8), (10, -8), (18, 8), (23, 0), (39, 0)]
        s.path([(x + dx, y + dy) for dx, dy in points], HEAT, 3)

    for cx, kind, power, color, muted in (
        (401, thermal.SRC_HEATER, r"P_{\rm h,", HEAT, "#ba998a"),
        (1199, thermal.SRC_WG, r"P_{\rm abs,", BLUE, "#86a6be"),
    ):
        # A chord carries a separate source-to-observer path in each direction.
        paths = {(system.src_ring[src], system.obs_ring[obs])
                 for src, obs in zip(system.lag_src, system.lag_obs)
                 if system.src_kind[src] == kind and system.obs_kind[obs] == thermal.OBS_RING}
        center = np.array([cx, 375])
        angles = np.arange(len(LANES)) * np.pi / 4 - 5 * np.pi / 8
        radial = np.column_stack((np.cos(angles), np.sin(angles)))
        nodes = center + 225 * radial
        if kind == thermal.SRC_HEATER:
            resistor(cx - 98, 47)
        else:
            arc(s, cx - 102, 47, 17, 0.1, 5.9, BLUE)
        s.math(cx - 37, 30, power + r"i}\;\longrightarrow\;T_j", 33, color)

        for i, j in combinations(range(len(nodes)), 2):
            if (i, j) not in paths and (j, i) not in paths:
                continue
            direction = (nodes[j] - nodes[i]) / np.linalg.norm(nodes[j] - nodes[i])
            start = nodes[i] + 44 * direction
            end = nodes[j] - 44 * direction
            stroke = color if (i, j) == (0, 1) else muted
            weight = 3 if (i, j) == (0, 1) else 1.7
            s.path([start, end], stroke, weight, (i, j) in paths)
            if (j, i) in paths:
                normal = np.array([-direction[1], direction[0]])
                s.path([start + 12*direction + 5*normal, start,
                        start + 12*direction - 5*normal], stroke, weight)

        for i, (node, outward) in enumerate(zip(nodes, radial)):
            if (i, i) in paths:
                tangent = np.array([-outward[1], outward[0]])
                angles = np.linspace(-2.25, 2.25, 32)
                loop = [node + (53 + 22*np.cos(t))*outward + 22*np.sin(t)*tangent for t in angles]
                s.path(loop, color, 2.3, True)
            x, y = node
            s.ring(x, y, 34, color)
            centered_math(x, y - 12, LANES[i], 29)
        centered_math(cx, 694, power + r"A}\to T_B\qquad " + power + r"B}\to T_A", 26, color)

    s.path([(800, 28), (800, 735)], LINE, 1)
    s.path([(50, 761), (1550, 761)], LINE, 1)
    green = "#377662"
    s.text(79, 784, "heat sources", 30)
    s.text(1060, 784, "temperatures", 30)
    s.text(84, 835, "each ring A–H", 19, GREY)
    s.text(1064, 835, "each ring A–H", 19, GREY)

    def diode(x, y, color, illuminated=False):
        s.path([(x-27,y),(x-12,y)], color, 2)
        s.path([(x-12,y-12),(x+8,y),(x-12,y+12),(x-12,y-12)], color, 2)
        s.path([(x+9,y-13),(x+9,y+13)], color, 2)
        s.path([(x+9,y),(x+26,y)], color, 2)
        if illuminated:
            for dx in (-10, 3):
                s.path([(x+dx-12,y-32),(x+dx,y-17)], BLUE, 1.8, True)

    source_rows = (
        (890, "tuning heater", "h", HEAT),
        (950, "waveguide absorption", "abs", BLUE),
        (1010, "PN junction", "J", HEAT),
        (1070, "electrical driver", "drv", HEAT),
        (1180, "aggressor heater", "agg", HEAT),
        (1240, "aggressor heater near PD", "agg,near\\,PD", HEAT),
    )
    s.text(84, 1124, "external sites", 19, GREY)
    for y, label, subscript, color in source_rows:
        x = 118
        if subscript == "abs":
            arc(s, x, y, 15, 0.1, 5.9, color)
        elif subscript == "J":
            diode(x, y, color)
        elif subscript == "drv":
            s.path([(x-21,y-14),(x+13,y),(x-21,y+14),(x-21,y-14)], color, 2)
            s.path([(x+13,y),(x+27,y)], color, 2)
        else:
            resistor(x, y)
        s.text(188, y-17, label, 21)
        suffix = ",i" if y <= 1070 else ""
        s.math(530, y-14, rf"P_{{\rm {subscript}{suffix}}}", 23, color)
        s.path([(650,y),(714,y)], GREY, 1.8)

    s.path([(714,890),(714,1240)], GREY, 2)
    s.path([(714,1040),(969,1040)], GREY, 2.5, True)
    centered_math(841, 994, r"Z_{o\leftarrow s}", 29)
    s.path([(975,890),(975,1220)], green, 2)
    for y, label, subscript in ((890, "ring", "j"), (970, "heater resistor", "h,j"),
                                (1050, "monitor photodiode", "PD,j"), (1220, "die sensor", "die")):
        s.path([(975,y),(1032,y)], green, 2, True)
        x = 1090
        if subscript == "j":
            s.ring(x,y,17,BLUE)
        elif subscript == "h,j":
            resistor(x,y)
        elif subscript == "PD,j":
            diode(x,y,green,illuminated=True)
        else:
            s.ring(x,y+7,6,green)
            s.path([(x-3,y+1),(x-3,y-17),(x+3,y-17),(x+3,y+1)],green,2)
        s.text(1153, y-16, label, 21)
        s.math(1430, y-13, rf"T_{{\rm {subscript}}}", 24, green)
    s.math(1375, 1093, r"I_{\rm dark}(T_{\rm PD,j})", 21, green)
    s.text(1064, 1155, "die", 19, GREY)

    s.path([(50,1291),(1550,1291)], LINE, 1)
    s.text(79, 1311, "initial thermal pass", 24)
    for x, label, rule, color in (
        (79, "external power", r"P(t_n),\; P(t_{n+1})", HEAT),
        (449, "absorption → other ring", r"P_{\rm abs,i}^{\rm prev}", BLUE),
        (841, "absorption → same ring", r"\varnothing\to P_{\rm abs,i}(T_i)", BLUE),
        (1210, "absorption → other sites", r"\varnothing\to P_{\rm abs,i}^{\rm new}", green),
    ):
        s.text(x, 1364, label, 19)
        s.math(x, 1401, rule, 25, color)
    s.save(height=1476)


def self_heating_loop():
    s = Sheet("self-heating-loop")

    def label(x, y, words, symbol, color):
        s.text(x, y, words, 24, INK, True)
        width = render_math(symbol)["w"] * 32
        s.math(x - width / 2, y + 42, symbol, 32, color)

    def link(start, control, end, color):
        points = []
        for t in np.linspace(0, 1, 28):
            points.append((1-t)**2*np.array(start) + 2*(1-t)*t*np.array(control) + t*t*np.array(end))
        s.path(points, color, 3, True)

    # The ring and its bus stay inside the feedback loop.
    x, y = 800, 407
    for dx in (-24, 0, 24):
        t = np.linspace(0, 1, 25)
        s.path([(x + dx + 3*np.sin(2*np.pi*v), y - 97 - 33*v) for v in t], HEAT, 2)
    s.ring(x, y, 85, INK)
    s.ring(x, y, 77, INK)
    arc(s, x, y, 59, -2.6, -0.4, BLUE)
    arc(s, x, y, 59, 2.6, 0.4, BLUE)
    s.text(x, y-16, "ring k", 24, INK, True)
    s.path([(596, 507), (1004, 507)], BLUE, 3, True)
    s.text(800, 525, "bus waveguide", 19, GREY, True)
    s.math(600, 465, r"\lambda_L", 26, BLUE)

    label(800, 43, "ring temperature", r"T_k=T_{\rm base}+\sum_{m\to k}x_m", HEAT)
    label(1270, 161, "resonance", r"\lambda_r(T_k)", BLUE)
    label(1270, 553, "detuning", r"\Delta\lambda=\lambda_r-\lambda_L", BLUE)
    label(800, 711, "circulating fields", r"u_{\rm CW},\;v_{\rm CCW}", BLUE)
    label(316, 553, "absorbed optical power",
          r"\sum_\ell\!\left\langle\eta_{\rm abs}P_{\rm loss}\right\rangle_{\rm bit}", HEAT)
    label(316, 161, "self-heating lags", r"\tau_m\dot x_m=-x_m+R_m P_{\rm abs}", HEAT)

    link((1002, 90), (1133, 94), (1190, 153), BLUE)
    s.text(1163, 45, "thermo-optic shift", 19, GREY, True)
    s.path([(1270, 257), (1270, 282)], BLUE, 2, True)
    s.path([(1270, 491), (1270, 535)], BLUE, 3, True)
    link((1179, 646), (1110, 735), (950, 754), BLUE)
    link((646, 754), (494, 737), (405, 645), HEAT)
    s.text(475, 757, "intrinsic loss", 19, GREY, True)
    s.path([(316, 529), (316, 282)], HEAT, 3, True)
    s.math(340, 385, r"P_{\rm abs}", 28, HEAT)
    link((411, 151), (484, 93), (597, 90), HEAT)
    s.text(467, 45, "stored heat", 19, GREY, True)

    # Local transmission dip for one fixed laser and one resonance.
    gx, gy, right = 1092, 430, 1458
    s.text(gx, 292, "transmission", 18, GREY)
    s.path([(gx, 322), (gx, gy), (right, gy)], GREY, 1.8, True)
    laser, resonance = 1239, 1310
    for cx, shade in ((1258, LINE), (resonance, BLUE)):
        points = [(v, 329 + 87/(1+((v-cx)/24)**2)) for v in np.linspace(gx+4, right-9, 150)]
        s.path(points, shade, 2.5)
    s.path([(1258, 313), (resonance, 313)], HEAT, 2, True)
    for v in range(324, gy, 12):
        s.path([(laser, v), (laser, min(v+6,gy))], GREY, 1.5)
    s.path([(resonance, 417), (resonance, gy+5)], BLUE, 1.5)
    s.math(laser-20, gy+10, r"\lambda_L", 23, GREY)
    s.math(resonance-8, gy+10, r"\lambda_r", 23, BLUE)
    s.math(right+9, gy-8, r"\lambda", 23, GREY)
    s.save(height=837)


def thermal_sweeps():
    name = "eight-ring-thermal-sweeps"
    centers = {ring: 292 + 170*i for i, ring in enumerate(LANES)}
    first_y, bus_y, second_y = 63, 200, 337
    green = "#286858"
    default_target = "D"
    svg_views = []

    def math_at_center(view, x, y, tex, size, color):
        width = render_math(tex)["w"] * size
        view.math(x - width/2, y, tex, size, color)

    for target in LANES:
        view = Sheet(name)
        x = centers[target]
        side = -1 if target == LANES[-1] else 1
        tap = x + 64*side

        view.text(48, first_y-23, "pass 1", 31)
        view.text(48, first_y+20, "solved values", 18, GREY)
        view.text(48, second_y-23, "pass 2", 31)
        view.text(48, second_y+20, f"solve ring {target}", 18, GREY)

        for y in (first_y, second_y):
            for left, right in zip(LANES, LANES[1:]):
                selected = y == second_y and right == target
                view.path([(centers[left]+33,y),(centers[right]-35,y)],
                          BLUE if selected else "#96a9b6", 3.1 if selected else 1.8, True)
            for ring, center in centers.items():
                focused = ring == target
                color = (green if y == first_y else BLUE) if focused else GREY
                fill = ("#e9f5f0" if y == first_y else "#edf4fb") if focused else "white"
                view.ring(center, y, 25, color, fill)
                view.text(center, y-16, ring, 24, INK, True)

        # Only the seven neighbors contribute to the change in cross-ring heating.
        neighbors = [center for ring, center in centers.items() if ring != target]
        rail_start = min(*neighbors, tap)
        rail_end = max(*neighbors, tap)
        view.path([(rail_start,bus_y),(rail_end,bus_y)], HEAT, 2.3)
        for ring, center in centers.items():
            same = ring == target
            value = rf"T_{ring}^{{(1)}}" if same else rf"P_{{\rm abs,{ring}}}^{{(1)}}"
            view.path([(center,first_y+28),(center,first_y+41)], green if same else HEAT, 1.8)
            math_at_center(view, center, 114, value, 25, green if same else HEAT)
            if not same:
                view.path([(center,154),(center,bus_y)], HEAT, 1.8)
                view.ring(center, bus_y, 2, HEAT, HEAT)

        # The vertical temperature path crosses the heat rail without joining it.
        view.path([(x,154),(x,second_y-32)], "white", 9)
        view.path([(x,154),(x,second_y-32)], green, 2.4, True)
        view.path([(tap,bus_y),(tap,second_y-64),(x+23*side,second_y-23)], HEAT, 2.6, True)
        view.ring(tap, bus_y, 2, HEAT, HEAT)

        start_label = x-85 if side == 1 else x+60
        heat_label = tap+131*side
        view.text(start_label, 240, "start temp.", 16, green, True)
        view.text(heat_label, 222, "neighbor heat", 18, HEAT, True)
        math_at_center(view, heat_label, 251, r"P^{\rm prev}\!\to P^{(1)}", 21, HEAT)

        prior = LANES.index(target) - 1
        if prior < 0:
            view.path([(x-133,second_y),(x-35,second_y)], BLUE, 3, True)
            light_label = x - 100
            light_symbol = r"P_{\rm bus\,in}^{(2)}"
        else:
            light_label = (x + centers[LANES[prior]])/2
            light_symbol = rf"P_{{\rm in,{target}}}^{{(2)}}"
        math_at_center(view, light_label, second_y+20, light_symbol, 21, BLUE)
        math_at_center(view, x, second_y+59,
                       rf"T_{target}^{{(2)}},\;P_{{\rm abs,{target}}}^{{(2)}}", 25, BLUE)

        display = "inline" if target == default_target else "none"
        svg_views.append(f'<g data-view="{target}" style="display:{display}">'
                         + "".join(view.svg) + '</g>')
        if target == default_target:
            export = view

    export.svg = [
        '<title>Inputs to a ring on pass two</title>'
        '<desc>Choose a lower ring. Green shows its starting temperature. '
        'Orange shows the seven absorbed powers that revise its neighbor heating after pass one. '
        'Blue shows its incoming optical power in pass two.</desc>',
        *svg_views,
    ]
    for ring, x in centers.items():
        pressed = str(ring == default_target).lower()
        export.svg.append(f'<circle class="receiver" data-ring="{ring}" cx="{x}" cy="{second_y}" '
                          f'r="34" fill="transparent" tabindex="0" role="button" '
                          f'aria-pressed="{pressed}" aria-label="Inputs to ring {ring} on pass two">'
                          f'<title>Inputs to ring {ring}</title></circle>')
    export.svg.append("""<style>
      svg {max-width:100%;height:auto;display:block}
      .receiver {cursor:pointer;outline:none}
      .receiver:focus-visible {stroke:#20252b;stroke-width:2;stroke-dasharray:4 4}
    </style>
    <script><![CDATA[
      const views = document.querySelectorAll('[data-view]');
      const buttons = document.querySelectorAll('[data-ring]');
      function selectRing(ring) {
        for (const view of views) view.style.display = view.dataset.view === ring ? 'inline' : 'none';
        for (const button of buttons) button.setAttribute('aria-pressed', String(button.dataset.ring === ring));
      }
      for (const button of buttons) {
        button.addEventListener('click', () => selectRing(button.dataset.ring));
        button.addEventListener('keydown', event => {
          if (event.key === 'Enter' || event.key === ' ') {
            event.preventDefault();
            selectRing(button.dataset.ring);
          }
        });
      }
    ]]></script>""")
    export.save(height=455)
    (OUT / f"{name}.html").write_text(f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Inputs to a ring on pass two</title>
<style>
  body {{ margin:0; background:#fff }}
  iframe {{ display:block; width:100%; border:0; aspect-ratio:1600 / 455 }}
</style>
<iframe src="{name}.svg" title="Inputs to a ring on pass two"></iframe></html>
""")


if __name__=="__main__":
    optical_drawing()
    thermal_drawing()
    thermal_overview()
    self_heating_loop()
    thermal_sweeps()
