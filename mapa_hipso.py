"""Relieve hipsométrico de una provincia (RD) en dos estilos:

  generar_poster_hipso(...)  ->  póster "Geo Edición": fondo blanco, marco doble, título espaciado, nombres de las provincias
                                  vecinas y del mar/Haití, leyenda de altitud, brújula y escala.
  generar_render_hipso(...)  ->  render limpio en Blender: relieve con tinte oliva→marrón flotando sobre un suelo blanco azulado,
                                  con sombra larga y suave. Sin texto.

    from mapa_hipso import generar_poster_hipso, generar_render_hipso
    lim = dict(archivo="provincias.gpkg", campo="TOPONIMIA")
    generar_poster_hipso("Ocoa", limites=lim)                       # relieve sombreado en Python (rápido)
    generar_poster_hipso("Ocoa", limites=lim, blender=ruta)         # relieve renderizado con Blender
    generar_render_hipso("Ocoa", limites=lim, blender=ruta)         # versión B (requiere Blender)
"""
import math, os, json, subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy import ndimage as ndi
import mapa_cobertura as mc
from mapa_poster import _fuente, _texto, _escala_nice

BLANCO = (247, 247, 246)
FONDO_B = (243, 246, 252)
TINTA = (84, 96, 86)
COBRE = (176, 112, 82)
GRIS = (120, 124, 120)
LINEA = (196, 202, 194)

# rampas hipsométricas: (fracción de la altitud, color)
RAMPA_A = [(0.00, (190, 218, 172)), (0.14, (208, 228, 180)), (0.32, (238, 230, 190)), (0.52, (232, 190, 132)),
           (0.74, (192, 130, 78)), (1.00, (124, 72, 38))]
RAMPA_B = [(0.00, (104, 120, 56)), (0.16, (124, 134, 66)), (0.36, (168, 150, 92)), (0.56, (152, 112, 74)),
           (0.78, (116, 76, 54)), (1.00, (86, 54, 44))]


def _rampa(t, stops):
    xs = [s[0] for s in stops]; out = np.zeros(t.shape + (3,), np.float32)
    for c in range(3): out[..., c] = np.interp(t, xs, [s[1][c] for s in stops])
    return out


def _preparar(provincia, trabajo, dem, limites, margen=0):
    """Límite + DEM de la provincia. Devuelve la rejilla suavizada, la máscara y los datos geográficos."""
    mc.FUENTE_LIMITES = limites
    D = mc.cargar_datos(provincia, trabajo, 2024, dem, (), sin_lc=True, margen=margen)
    z, X0, Y1, W, H, RES, K, polys, tr = (D[k] for k in ("z", "X0", "Y1", "W", "H", "RES", "K", "polys", "tr"))
    h2, w2 = H // K, W // K; cs = float(RES * K)
    z = z.reshape(h2, K, w2, K).mean((1, 3))
    SS = 2; mk = Image.new("L", (w2 * SS, h2 * SS), 0); d = ImageDraw.Draw(mk)
    px = lambda ring: [((x - X0) / cs * SS, (Y1 - y) / cs * SS) for x, y in (tr.transform(p[0], p[1]) for p in ring)]
    for pl in polys:
        d.polygon(px(pl[0]), fill=255)
        for hole in pl[1:]: d.polygon(px(hole), fill=0)
    alfa = np.asarray(mk.resize((w2, h2), Image.LANCZOS))
    z0 = ndi.gaussian_filter(z, 1.0); zs = ndi.gaussian_filter(z, 1.0 if K > 1 else 2.0)
    dentro = z0[alfa > 127]
    zlo = float(np.percentile(dentro, 0.5)) if dentro.size else 0.0
    zhi = float(np.percentile(dentro, 99.8)) if dentro.size else 100.0
    return dict(slug=D["slug"], z0=z0, zs=zs, mk=mk, alfa=alfa, w2=w2, h2=h2, cs=cs, X0=X0, Y1=Y1, zlo=zlo, zhi=zhi, dentro=dentro)


def _color(P, rampa, gamma, zlo=None, zhi=None):
    zlo = P["zlo"] if zlo is None else zlo; zhi = P["zhi"] if zhi is None else zhi
    t = np.clip((P["z0"] - zlo) / max(zhi - zlo, 1.0), 0, 1) ** gamma
    return _rampa(t, rampa)


def _paso_nice(rango, max_marcas=6):
    for s in (10, 20, 25, 50, 100, 200, 250, 500, 1000):
        if rango / s <= max_marcas: return s
    return 1000


def _comando(params, blender):
    import mapa_blender as mb
    return mb._comando_blender(params, blender)


def _correr_blender(blender, carp, P, rgb, z0, ex, ancho, muestras, gpu, az, el, sol, amb, extra):
    """Escribe color/altura, lanza render_bl.py y devuelve (render, alfa_o_None)."""
    os.makedirs(carp, exist_ok=True)
    Image.fromarray(np.dstack([rgb.astype(np.uint8), P["alfa"]]), "RGBA").save(f"{carp}/color.png")
    np.save(f"{carp}/height.npy", z0.astype(np.float32)); json.dump({"w": P["w2"], "h": P["h2"], "cs": P["cs"]}, open(f"{carp}/meta.json", "w"))
    paso = max(1, math.ceil(math.sqrt(P["w2"] * P["h2"] / 3.5e6)))
    prm = dict(carpeta=carp, salida=f"{carp}/render.png", ancho=ancho, muestras=muestras, paso=paso, azimut=az, elevacion=el, exageracion=ex,
               sol=sol, ambiente=amb, gpu=gpu, zmin=P["zlo"]); prm.update(extra)
    json.dump(prm, open(f"{carp}/params.json", "w"))
    return prm, paso


# ----------------------------------------------------------------------------------------------------------------------------
# VERSIÓN B: render limpio con sombra larga
# ----------------------------------------------------------------------------------------------------------------------------
def generar_render_hipso(provincia, salida=None, trabajo="trabajo_hipso", dem=None, limites=None, blender=None, orientacion="auto",
                         ancho_render=3600, muestras=24, gpu=False, azimut=315, elevacion=28, sol=5.2, ambiente=0.55, sol_ang=12,
                         exageracion=None, separacion=0.05, sombra=0.5, gamma_color=0.85, fondo=FONDO_B, reutilizar_render=False, mostrar=True):
    """Render de la provincia (hipsometría oliva→marrón) flotando sobre un suelo blanco azulado, con sombra larga y suave.
    blender: ruta al ejecutable (mapa_blender.instalar_blender()). elevacion: del sol (menos = sombra más larga). separacion: altura del relieve sobre el
    suelo, como fracción del lado mayor. sombra: intensidad de la sombra (0-1). exageracion: vertical (auto si None)."""
    if not blender: raise SystemExit("la versión B necesita Blender: blender=mapa_blender.instalar_blender()")
    P = _preparar(provincia, trabajo, dem, limites); slug = P["slug"]; salida = salida or f"render_{slug}_hipso.jpg"
    horiz = P["w2"] / P["h2"] >= 1.0 if orientacion == "auto" else orientacion == "horizontal"
    p99 = max(P["zhi"] - P["zlo"], 100.0)
    ex = exageracion or float(np.clip(3.0 * (1500 / p99) ** 0.6, 2.5, 8.0))
    paso = max(1, math.ceil(math.sqrt(P["w2"] * P["h2"] / 3.5e6)))
    Wm, Hm = (len(range(0, P["w2"], paso)) - 1) * P["cs"] * paso, (len(range(0, P["h2"], paso)) - 1) * P["cs"] * paso
    sep = separacion * max(Wm, Hm)
    L = min((p99 * ex + sep) / math.tan(math.radians(elevacion)), 0.45 * max(Wm, Hm))        # alcance de la sombra del punto más alto
    sx, sy = -math.sin(math.radians(azimut)) * L, -math.cos(math.radians(azimut)) * L
    sx, sy = sx * 0.65, sy * 0.65                                                          # el extremo de la sombra se puede recortar un poco
    A = float(np.clip((Wm + abs(sx)) / (Hm + abs(sy)), 0.75, 4 / 3)) if orientacion == "auto" else ((4 / 3) if horiz else (3 / 4))
    nw, nh = (Wm + abs(sx)) * 1.09, (Hm + abs(sy)) * 1.09
    FW = max(nw, nh * A); FH = FW / A
    if FH < nh: FH = nh; FW = FH * A
    RW = int(round(ancho_render * (1 if A >= 1 else A)))
    print(f"{provincia}: relieve útil {p99:.0f} m, exageración ×{ex:.1f}, sol a {elevacion}°, sombra ≈{L/1000:.1f} km, render {RW}×{int(RW/A)} px")
    carp = os.path.abspath(f"{trabajo}/{slug}_render_b"); rgb = _color(P, RAMPA_B, gamma_color)
    extra = dict(suelo=True, marco=[FW / Wm, FH / Hm], desplaza=-(sx / 2) / Wm, camara_dy=(sy / 2) / Hm, separacion_m=sep, sol_ang=sol_ang,
                 mundo=[0.86, 0.91, 1.0], alfa_salida=f"{carp}/alfa.png")
    prm, _ = _correr_blender(blender, carp, P, rgb, P["z0"], ex, RW, muestras, gpu, azimut, elevacion, sol, ambiente, extra)
    out_png = prm["salida"]
    if not (reutilizar_render and os.path.exists(out_png) and os.path.exists(prm["alfa_salida"])):
        for f in (out_png, prm["alfa_salida"]):
            if os.path.exists(f): os.remove(f)
        r = subprocess.run(_comando(f"{carp}/params.json", blender), capture_output=True, text=True)
        if r.returncode or not os.path.exists(out_png):
            print(r.stdout[-1500:], r.stderr[-2500:]); raise SystemExit("falló el render de Blender")
    R = np.asarray(Image.open(out_png).convert("RGBA"), np.float32) / 255.0
    At = np.asarray(Image.open(prm["alfa_salida"]).convert("RGBA"), np.float32)[..., 3] / 255.0
    At = np.clip(ndi.gaussian_filter(At, 0.6), 0, 1)
    rgb_t, A1 = R[..., :3], R[..., 3]
    a_s = np.clip((A1 - At) / np.maximum(1 - At, 1e-3), 0, 1) * (At < 0.999)                  # alfa de la sombra sobre el suelo
    a_s = ndi.gaussian_filter(a_s, 1.2)
    bg = np.array(fondo, np.float32) / 255.0
    k = np.array([0.62, 0.52, 0.34]) * sombra * 1.6                                          # la sombra pierde menos azul: queda azulada
    base = bg[None, None, :] * (1 - np.clip(a_s[..., None] * k[None, None, :], 0, 0.95))
    out = rgb_t * At[..., None] + base * (1 - At[..., None])
    img = Image.fromarray(np.clip(out * 255, 0, 255).astype(np.uint8))
    img.save(salida, quality=95, dpi=(200, 200)); print("listo:", salida, img.size)
    if mostrar:
        try:
            from IPython.display import display; display(img.resize((img.width // 4, img.height // 4)))
        except Exception: pass
    return salida


# ----------------------------------------------------------------------------------------------------------------------------
# VERSIÓN A: póster "Geo Edición"
# ----------------------------------------------------------------------------------------------------------------------------
def _capa_texto(txt, fo, tracking, ang):
    tmp = ImageDraw.Draw(Image.new("L", (10, 10))); tr = tracking * fo.size
    w = int(sum(tmp.textlength(ch, font=fo) + tr for ch in txt) - tr) + 6; h = int(fo.size * 1.35)
    lay = Image.new("L", (w, h), 0); dl = ImageDraw.Draw(lay); x = 3
    for ch in txt: dl.text((x, 0), ch, font=fo, fill=255); x += tmp.textlength(ch, font=fo) + tr
    return lay.rotate(ang, expand=True, resample=Image.BICUBIC)


def _brujula(dr, cx, cy, r, col, fo):
    for rr, w in ((r * 1.0, 3), (r * 0.78, 2)): dr.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], outline=col, width=w)
    pts = []
    for i in range(8):
        rad = r * (1.12 if i % 2 == 0 else 0.62); a = math.radians(i * 45 - 90)
        pts.append((cx + rad * math.cos(a), cy + rad * math.sin(a)))
    for i, tip in enumerate(pts):
        for lado, tono in ((-1, col), (1, (170, 176, 168))):
            a = math.radians(i * 45 - 90 + lado * 22.5); b = (cx + 0.17 * r * math.cos(a), cy + 0.17 * r * math.sin(a))
            dr.polygon([tip, b, (cx, cy)], fill=tono)
    dr.text((cx, cy - r * 1.12 - 14), "N", font=fo, fill=col, anchor="ms")


def _vecinos(limites, provincia, tr_ll):
    """Provincias vecinas (cada una con un tramo de frontera) y tramos libres (mar / Haití) del límite de la provincia."""
    import geopandas as gpd
    from shapely.ops import linemerge, unary_union
    g = gpd.read_file(limites["archivo"]).to_crs(32619); campo = limites["campo"]
    nm = g[campo].map(lambda s: mc._norm(str(s))); obj = mc._norm(provincia)
    sel = g[nm == obj]
    if sel.empty: return None, [], None
    pg = sel.geometry.union_all() if hasattr(sel.geometry, "union_all") else sel.geometry.unary_union
    borde = pg.boundary; otros = g[nm != obj]; veci = []; cerca = []
    for nombre, geo in zip(otros[campo], otros.geometry):
        if not geo.intersects(pg.buffer(80)): continue
        zona = geo.boundary.buffer(70); inter = borde.intersection(zona)
        if inter.is_empty or inter.length < 2500: continue
        cerca.append(zona); veci.append((str(nombre), inter))
    libre = borde.difference(unary_union(cerca)) if cerca else borde
    return pg, veci, libre


def _punto_tramo(geom, pg):
    """Del tramo más largo: punto medio, ángulo de la tangente (grados, mapa) y normal hacia fuera."""
    from shapely.ops import linemerge
    from shapely.geometry import Point
    ls = [geom] if geom.geom_type == "LineString" else [x for x in getattr(geom, "geoms", []) if x.geom_type in ("LineString", "MultiLineString")]
    lines = []
    for x in ls:
        m = linemerge(x) if x.geom_type == "MultiLineString" else x
        lines += list(m.geoms) if m.geom_type == "MultiLineString" else [m]
    if not lines: return None
    ln = max(lines, key=lambda q: q.length)
    a, b, c = ln.interpolate(0.5, normalized=True), ln.interpolate(0.40, normalized=True), ln.interpolate(0.60, normalized=True)
    tx, ty = c.x - b.x, c.y - b.y; n = math.hypot(tx, ty) or 1.0; tx, ty = tx / n, ty / n
    nx, ny = -ty, tx
    if pg.contains(Point(a.x + nx * 300, a.y + ny * 300)): nx, ny = -nx, -ny
    ang = math.degrees(math.atan2(ty, tx))
    if ang > 90: ang -= 180
    if ang <= -90: ang += 180
    return a.x, a.y, ang, nx, ny, ln.length


RAMPA_ALPINA = [(0.00, (112, 184, 180)), (0.18, (142, 210, 184)), (0.38, (190, 226, 186)), (0.58, (236, 234, 196)),
                (0.78, (246, 244, 232)), (1.00, (252, 252, 255))]
FONDO_ALPINO = (233, 235, 233)


def _sentinel(P, slug, trabajo, capa="s2cloudless"):
    """Mosaico Sentinel-2 cloudless (EOX, 2016, CC BY 4.0) remuestreado a la rejilla de la provincia. Devuelve (h,w,3) float o None."""
    import httpx, io
    from concurrent.futures import ThreadPoolExecutor
    from pyproj import Transformer
    from rasterio.transform import from_origin
    from rasterio.warp import reproject, Resampling
    w2, h2, cs, X0, Y1 = P["w2"], P["h2"], P["cs"], P["X0"], P["Y1"]
    cf = f"{trabajo}/{slug}_s2.npy"
    if os.path.exists(cf) and np.load(cf, mmap_mode="r").shape == (h2, w2, 3): return np.load(cf).astype(np.float32)
    ll = Transformer.from_crs(32619, 4326, always_xy=True)
    xs = [X0, X0 + w2 * cs]; ys = [Y1, Y1 - h2 * cs]
    pts = [ll.transform(x, y) for x in xs for y in ys]
    lon0, lon1 = min(p[0] for p in pts) - 0.002, max(p[0] for p in pts) + 0.002; lat0, lat1 = min(p[1] for p in pts) - 0.002, max(p[1] for p in pts) + 0.002
    rd = max(0.0001, max(lon1 - lon0, lat1 - lat0) / 5500.0); nx, ny = math.ceil((lon1 - lon0) / rd), math.ceil((lat1 - lat0) / rd)
    mos = np.zeros((ny, nx, 3), np.uint8); T = 1800
    def pedir(ij):
        i, j = ij; w = min(T, nx - i); h = min(T, ny - j)
        a0 = lon0 + i * rd; a1 = a0 + w * rd; b1 = lat1 - j * rd; b0 = b1 - h * rd
        url = (f"https://tiles.maps.eox.at/wms?service=WMS&version=1.1.1&request=GetMap&layers={capa}&styles=&srs=EPSG:4326"
               f"&bbox={a0:.6f},{b0:.6f},{a1:.6f},{b1:.6f}&width={w}&height={h}&format=image/jpeg")
        for k in range(4):
            try:
                r = httpx.get(url, timeout=120)
                if r.status_code == 200:
                    im = Image.open(io.BytesIO(r.content)).convert("RGB")
                    if im.size != (w, h): im = im.resize((w, h))
                    return i, j, np.asarray(im)
            except Exception: pass
            import time; time.sleep(2 + 2 * k)
        return i, j, None
    jobs = [(i, j) for j in range(0, ny, T) for i in range(0, nx, T)]
    with ThreadPoolExecutor(3) as ex:
        for i, j, a in ex.map(pedir, jobs):
            if a is None: print("  AVISO: no se pudo bajar Sentinel-2; sin textura"); return None
            mos[j:j + a.shape[0], i:i + a.shape[1]] = a
    out = np.zeros((h2, w2, 3), np.float32)
    for b in range(3):
        reproject(mos[..., b].astype(np.float32), out[..., b], src_transform=from_origin(lon0, lat1, rd, rd), src_crs="EPSG:4326",
                  dst_transform=from_origin(X0, Y1, cs, cs), dst_crs="EPSG:32619", resampling=Resampling.bilinear)
    np.save(cf, np.clip(out, 0, 255).astype(np.uint8)); return out


def _d_numpy(P, exageracion):
    z = P["zs"]; cs = P["cs"]
    gy, gx = np.gradient(z * exageracion, cs); slope = np.arctan(np.hypot(gx, gy)); asp = np.arctan2(-gx, gy)
    hs = lambda az, alt: np.sin(np.radians(alt)) * np.cos(slope) + np.cos(np.radians(alt)) * np.sin(slope) * np.cos(np.radians(az) - asp)
    ps = ((315, 36, .50), (250, 40, .22), (20, 42, .18), (0, 70, .10))
    return sum(w * hs(a, e) for a, e, w in ps) - sum(w * math.sin(math.radians(e)) for a, e, w in ps)


def _relieve_alpino(P, base, zlo, zhi, exageracion, tinte, s2=None, lc=None, tex=0.8, d_ext=None):
    """Relieve tipo 'cartografía suiza' (ver video Utah): tinte por altura (paleta alpina), textura Sentinel-2 solo en el terreno bajo y plano,
    agua y zonas urbanas con su color, sombras frías y luz cálida."""
    z = P["zs"]; cs = P["cs"]
    if d_ext is not None: d = d_ext                                                    # sombreado ya calculado (p. ej. render de Blender)
    else:
        gy, gx = np.gradient(z * exageracion, cs); slope = np.arctan(np.hypot(gx, gy)); asp = np.arctan2(-gx, gy)
        hs = lambda az, alt: np.sin(np.radians(alt)) * np.cos(slope) + np.cos(np.radians(alt)) * np.sin(slope) * np.cos(np.radians(az) - asp)
        ps = ((315, 36, .50), (250, 40, .22), (20, 42, .18), (0, 70, .10))
        sh = sum(w * hs(a, e) for a, e, w in ps); flat = sum(w * math.sin(math.radians(e)) for a, e, w in ps)
        d = sh - flat
    col = base.copy()
    if s2 is not None:
        lo, hi = np.percentile(s2.reshape(-1, 3)[::37], [2, 98], axis=0)
        tx = np.clip((s2 - lo) / (hi - lo + 1e-6), 0, 1) * 255
        lum = tx.mean(-1, keepdims=True); tx = lum + 0.55 * (tx - lum)
        tx = 0.55 * tx + 0.45 * np.array([250, 240, 205], np.float32)
        sl_deg = np.degrees(np.arctan(np.hypot(*np.gradient(P["z0"], cs))))
        t = (P["z0"] - zlo) / max(zhi - zlo, 1.0)
        w = (tex * np.clip(1 - sl_deg / 12.0, 0, 1) * np.clip(1 - (t - 0.05) / 0.30, 0, 1))[..., None]
        col = col * (1 - w) + tx * w
    if lc is not None:
        m7 = (lc == 7)[..., None]; col = np.where(m7, 0.30 * col + 0.70 * np.array([234, 170, 150], np.float32), col); col[lc == 1] = (74, 138, 202)
    col = col * (1 + tinte * d)[..., None]
    frio = np.array([86, 96, 168], np.float32); calido = np.array([255, 238, 200], np.float32)
    ss = np.clip(-d * 2.2, 0, 1)[..., None]; ll_ = np.clip(d * 2.2, 0, 1)[..., None]
    col = col + ss * 0.40 * (frio - col) + ll_ * 0.28 * (calido - col)
    return np.clip(col, 0, 255).astype(np.uint8)


def _picos(P, n=1, sep_m=6000):
    """Las n cimas más altas de la provincia (máximos locales separados al menos sep_m). Devuelve [(fila, col, altitud)]."""
    z = np.where(P["alfa"] > 127, P["z0"], -1e9); r = max(2, int(sep_m / P["cs"] / 2))
    mx = ndi.maximum_filter(z, size=2 * r + 1); cand = np.argwhere((z == mx) & (z > -1e8)); out = []
    for i, j in sorted(cand.tolist(), key=lambda q: -z[q[0], q[1]]):
        if all(math.hypot(i - a, j - b) * P["cs"] >= sep_m for a, b, _ in out): out.append((i, j, float(z[i, j])))
        if len(out) >= n: break
    return out


def _perfil_dim(P, fila, ancho_px, u, k, maximo=820):
    """Altura de la curva (px) para lograr la exageración vertical k en un perfil de ancho_px (el panel mide 340u más que la curva)."""
    cols = np.where(P['alfa'][fila] > 127)[0]; zz = P['z0'][fila, int(cols.min()):int(cols.max()) + 1]
    paso = _paso_nice(float(zz.max() - zz.min()), 5); zr = math.ceil(float(zz.max()) / paso) * paso - math.floor(float(zz.min()) / paso) * paso
    pxm = (ancho_px - 400 * u) / max((cols.max() - cols.min()) * P['cs'], 1)
    return float(np.clip(zr * k * pxm, 240 * u, maximo * u))


def _perfil(img, P, fila, rect, u, rampa, gamma, zlo, zhi, lat, fcs, fct, panel):
    """Panel con el perfil de elevación (oeste→este) a lo largo de una fila de la rejilla, con relleno degradado por altitud."""
    x0, y0, x1, y1 = [int(v) for v in rect]; dr = ImageDraw.Draw(img)
    dr.rounded_rectangle([x0, y0, x1, y1], radius=int(26 * u), fill=panel)
    cols = np.where(P["alfa"][fila] > 127)[0]; c0, c1 = int(cols.min()), int(cols.max()); zz = P["z0"][fila, c0:c1 + 1]
    paso = _paso_nice(float(zz.max() - zz.min()), 5); zmin = math.floor(float(zz.min()) / paso) * paso; zmax = math.ceil(float(zz.max()) / paso) * paso
    cx0, cx1 = x0 + 70 * u, x1 - 330 * u; cy0, cy1 = y0 + 190 * u, y1 - 150 * u            # (la altura del panel ya fija la exageración)
    dr.text((x0 + 70 * u, y0 + 42 * u), f"Perfil de elevación de oeste a este, a {lat:.2f}° N", font=fcs, fill=TINTA)
    xs = cx0 + np.arange(len(zz)) / max(len(zz) - 1, 1) * (cx1 - cx0); ys = cy1 - (zz - zmin) / max(zmax - zmin, 1) * (cy1 - cy0)
    H = int(cy1 - cy0); el = zmin + (np.arange(H)[::-1] / max(H - 1, 1)) * (zmax - zmin)
    gcol = _rampa(np.clip((el - zlo) / max(zhi - zlo, 1.0), 0, 1) ** gamma, rampa).astype(np.uint8)
    grad = Image.fromarray(np.repeat(gcol[:, None, :], int(cx1 - cx0) + 1, 1)); mk = Image.new("L", grad.size, 0)
    poly = [(x - cx0, y - cy0) for x, y in zip(xs, ys)] + [(cx1 - cx0, cy1 - cy0), (0, cy1 - cy0)]
    ImageDraw.Draw(mk).polygon(poly, fill=255); img.paste(grad, (int(cx0), int(cy0)), mk)
    dr.line(list(zip(xs, ys)), fill=(52, 56, 66), width=max(2, int(4 * u)), joint="curve")
    dr.line([cx0, cy1, cx1, cy1], fill=(120, 124, 124), width=max(1, int(2 * u)))
    for v in np.arange(zmin, zmax + 0.1, paso):                                                   # eje de altitud a la derecha + barra de color
        yv = cy1 - (v - zmin) / max(zmax - zmin, 1) * (cy1 - cy0)
        dr.line([cx1 + 14 * u, yv, cx1 + 34 * u, yv], fill=GRIS, width=max(1, int(2 * u))); dr.text((cx1 + 46 * u, yv), f"{int(v)}", font=fct, fill=GRIS, anchor="lm")
    dr.text((cx1 + 46 * u, cy0 - 56 * u), "m", font=fct, fill=GRIS, anchor="lm")
    ip = int(np.argmax(zz)); xp, yp = xs[ip], ys[ip]
    dr.polygon([(xp, yp - 12 * u), (xp - 14 * u, yp - 40 * u), (xp + 14 * u, yp - 40 * u)], fill=(52, 56, 66))
    dr.text((xp, yp - 52 * u), f"{zz[ip]:.0f} m".replace(",", " "), font=fcs, fill=TINTA, anchor="ms")
    dr.text((cx0, cy1 + 28 * u), "O", font=fct, fill=GRIS, anchor="la"); dr.text((cx1, cy1 + 28 * u), "E", font=fct, fill=GRIS, anchor="ra")
    k = ((cy1 - cy0) / max(zmax - zmin, 1)) / ((cx1 - cx0) / max((c1 - c0) * P["cs"], 1))
    dr.text((x0 + 70 * u, y1 - 64 * u), f"Exageración vertical ×{k:.1f}. Punto más alto del perfil: {zz.max():.0f} m. Punto más bajo: {zz.min():.0f} m.", font=fct, fill=GRIS)


def generar_poster_hipso(provincia, salida=None, trabajo="trabajo_hipso", dem=None, limites=None, titulo=None, subtitulo=None,
                         fuente_limites=None, elaboracion=None, orientacion="auto", lado_largo=6000, tinte_relieve=1.1, exageracion=2.0,
                         gamma_color=1.0, etiquetas=True, blender=None, ancho_render=3600, muestras=24, gpu=False, azimut=315, elevacion=34,
                         sol=4.4, ambiente=0.9, exageracion_bl=None, reutilizar_render=False, mostrar=True,
                         estilo_relieve="hipso", textura=True, agua=True, picos=1, nombres_picos=None, perfil=False, exag_perfil=3.0, fondo=None):
    """estilo_relieve='alpino': paleta fría, sombras azuladas y luz cálida, textura Sentinel-2 solo en el terreno bajo y plano (textura=True), agua/zonas
    urbanas de la cobertura Esri (agua=True), cima(s) con su altitud (picos=n) y panel de perfil de elevación (perfil=True).
    Póster 'Geo Edición' con relieve hipsométrico. Sin blender: sombreado de relieve en Python. Con blender: relieve renderizado en Cycles.
    etiquetas=True rotula las provincias vecinas, el mar y Haití (necesita limites=dict(archivo='provincias.gpkg', campo='TOPONIMIA'))."""
    P = _preparar(provincia, trabajo, dem, limites); slug = P["slug"]; salida = salida or f"poster_{slug}_hipso.jpg"
    elaboracion = elaboracion or ("Blender+Claude" if blender else "Claude")
    fuente_lim = fuente_limites or ("IGN (División Político-Administrativa 2023)" if limites else "OpenStreetMap")
    w2, h2, cs, X0, Y1, mk = P["w2"], P["h2"], P["cs"], P["X0"], P["Y1"], P["mk"]
    zlo, zhi = P["zlo"], P["zhi"]; paso_z = _paso_nice(zhi - zlo); zlo = math.floor(zlo / paso_z) * paso_z; zhi = math.ceil(zhi / paso_z) * paso_z
    alpino = estilo_relieve == "alpino"; RAMPA = RAMPA_ALPINA if alpino else RAMPA_A
    if alpino and gamma_color == 1.0: gamma_color = 0.9
    subtitulo = subtitulo or ("RELIEVE SOMBREADO" if alpino else "EDICIÓN GEO HIPSOMÉTRICA"); fondo = fondo or (FONDO_ALPINO if alpino else BLANCO)
    if alpino and blender and ambiente == 0.9: ambiente = 0.8                         # luz ambiente: sombras de Cycles más suaves que solo con sol
    if alpino and blender and elevacion == 34: elevacion = 48                         # sol más alto: menos sombra proyectada dura
    rgb = _color(P, RAMPA, gamma_color, zlo, zhi)
    src_rgba = None
    if blender and not alpino:
        carp = os.path.abspath(f"{trabajo}/{slug}_poster_bl"); p99 = max(P["zhi"] - P["zlo"], 100.0)
        ex = exageracion_bl or float(np.clip(3.0 * (1500 / p99) ** 0.6, 3.0, 9.0))
        prm, _ = _correr_blender(blender, carp, P, rgb * 255, P["z0"], ex, ancho_render, muestras, gpu, azimut, elevacion, sol, ambiente,
                                 dict(suelo=False, marco=[1.0, 1.0], desplaza=0.0))
        out_png = prm["salida"]
        if not (reutilizar_render and os.path.exists(out_png)):
            if os.path.exists(out_png): os.remove(out_png)
            r = subprocess.run(_comando(f"{carp}/params.json", blender), capture_output=True, text=True)
            if r.returncode or not os.path.exists(out_png):
                print(r.stdout[-1500:], r.stderr[-2500:]); raise SystemExit("falló el render de Blender")
        src_rgba = Image.open(out_png).convert("RGBA")
    elif alpino:
        s2 = _sentinel(P, slug, trabajo) if textura else None
        lc_s = None
        if agua:
            try:
                Dl = mc.cargar_datos(provincia, trabajo, 2024, dem, (), sin_lc=False); K_ = Dl["K"]
                lc_s = Dl["lc"][K_ // 2::K_, K_ // 2::K_][:h2, :w2].copy(); del Dl
            except BaseException as e: print("  aviso: sin cobertura Esri (agua/urbano):", repr(e))
        d_bl = None
        if blender:                                                                    # híbrido: Cycles da la luz y las sombras; el color se aplica en Python
            carp = os.path.abspath(f"{trabajo}/{slug}_alpino_bl"); p99 = max(P["zhi"] - P["zlo"], 100.0)
            ex = exageracion_bl or float(np.clip(3.0 * (1500 / p99) ** 0.6, 2.5, 9.0))
            prm, _ = _correr_blender(blender, carp, P, np.full((h2, w2, 3), 205.0), P["z0"], ex, ancho_render, muestras, gpu, azimut, elevacion, sol, ambiente,
                                     dict(suelo=False, marco=[1.0, 1.0], desplaza=0.0))
            out_png = prm["salida"]
            if not (reutilizar_render and os.path.exists(out_png)):
                if os.path.exists(out_png): os.remove(out_png)
                r = subprocess.run(_comando(f"{carp}/params.json", blender), capture_output=True, text=True)
                if r.returncode or not os.path.exists(out_png):
                    print(r.stdout[-1500:], r.stderr[-2500:]); raise SystemExit("falló el render de Blender")
            R = Image.open(out_png).convert("RGBA"); Lm = np.asarray(R.convert("L").resize((w2, h2), Image.LANCZOS), np.float32) / 255.0
            Am = P["alfa"] > 127; sl0 = np.degrees(np.arctan(np.hypot(*np.gradient(P["z0"], cs))))
            plano = Am & (sl0 < 1.5); Lf = float(np.median(Lm[plano])) if plano.sum() > 500 else float(np.median(Lm[Am]))
            d_bl = Lm / max(Lf, 1e-3) - 1.0
            d_ref = _d_numpy(P, exageracion)                                           # se iguala el contraste al del sombreado en Python
            d_bl = d_bl * float(d_ref[Am].std() / max(d_bl[Am].std(), 1e-6)); d_bl = np.where(d_bl < 0, d_bl * 0.75, d_bl); d_bl = np.clip(d_bl, -0.6, 0.6); d_bl[~Am] = 0
        out = _relieve_alpino(P, rgb, zlo, zhi, exageracion, tinte_relieve, s2, lc_s, d_ext=d_bl)
        src_rgba = Image.fromarray(out).convert("RGBA"); src_rgba.putalpha(mk.resize((w2, h2), Image.LANCZOS))
    else:
        z = P["zs"]
        gy, gx = np.gradient(z * exageracion, cs); slope = np.arctan(np.hypot(gx, gy)); asp = np.arctan2(-gx, gy)
        hs = lambda az, alt: np.sin(np.radians(alt)) * np.cos(slope) + np.cos(np.radians(alt)) * np.sin(slope) * np.cos(np.radians(az) - asp)
        sh = 0.55 * hs(315, 40) + 0.25 * hs(270, 40) + 0.20 * hs(20, 45)
        flat = 0.55 * math.sin(math.radians(40)) + 0.25 * math.sin(math.radians(40)) + 0.20 * math.sin(math.radians(45))
        f = np.clip(1.05 + tinte_relieve * (sh - flat), 0.55, 1.30)
        f = f * (1 + 0.30 * np.clip((ndi.gaussian_filter(z, 14) - z) / 120.0, -0.5, 0.5))
        out = np.clip(rgb * f[..., None], 0, 255).astype(np.uint8)
        src_rgba = Image.fromarray(out).convert("RGBA"); src_rgba.putalpha(mk.resize((w2, h2), Image.LANCZOS))

    # ---------- lienzo ----------
    horiz = (orientacion == "horizontal") or (orientacion == "auto" and w2 / h2 >= 1.0)
    CW, CH = (lado_largo, int(lado_largo * 3 / 4)) if horiz else (int(lado_largo * 3 / 4), lado_largo)
    u = min(CW, CH) / 4000.0
    img = Image.new("RGB", (CW, CH), fondo); dr = ImageDraw.Draw(img)
    fo_ = int(110 * u); gap_m = int(34 * u)
    dr.rectangle([fo_, fo_, CW - fo_, CH - fo_], outline=LINEA, width=max(2, int(5 * u)))
    dr.rectangle([fo_ + gap_m, fo_ + gap_m, CW - fo_ - gap_m, CH - fo_ - gap_m], outline=LINEA, width=max(2, int(3 * u)))
    xi0, yi0, xi1, yi1 = (fo_ + gap_m + 120 * u, fo_ + gap_m + 110 * u, CW - fo_ - gap_m - 120 * u, CH - fo_ - gap_m - 110 * u)
    # título arriba a la derecha
    tit = (titulo or provincia).upper(); ft = _fuente("Light", 300 * u); trk = 0.30
    wt = sum(dr.textlength(ch, font=ft) + trk * ft.size for ch in tit) - trk * ft.size
    while wt > (xi1 - xi0) * 0.62 and ft.size > 110 * u:
        ft = _fuente("Light", ft.size - 10); wt = sum(dr.textlength(ch, font=ft) + trk * ft.size for ch in tit) - trk * ft.size
    ty = yi0; _texto(dr, (xi1 - wt, ty), tit, ft, TINTA, tracking=trk)
    yl = ty + ft.size * 1.42; dr.line([xi1 - wt, yl, xi1, yl], fill=TINTA, width=max(2, int(4 * u)))
    cxm = xi1 - wt / 2; dd = 15 * u; dr.polygon([(cxm, yl - dd), (cxm + dd, yl), (cxm, yl + dd), (cxm - dd, yl)], fill=fondo, outline=TINTA)
    fs = _fuente("Regular", 62 * u); ys = yl + 52 * u
    _texto(dr, (xi1, ys), subtitulo, fs, COBRE, tracking=0.34, anchor_right=True)
    rect_tit = (xi1 - wt - 60 * u, yi0 - 40 * u, xi1 + 60 * u, ys + 62 * u * 1.5)

    # bloques inferiores: leyenda+créditos (izq), brújula (centro), escala (der)
    base_y = yi1; fcs = _fuente("Regular", 42 * u); fct = _fuente("Regular", 36 * u)
    lg_w = 1550 * u; lg_h = 40 * u; lx0 = xi0; ly0 = base_y - 330 * u
    filas = [f"Elevación: Copernicus GLO-30 (DEM 30 m)"]
    if alpino and textura: filas.append("Textura: Sentinel-2 cloudless 2016, EOX IT Services GmbH (CC BY 4.0)")
    if alpino and agua: filas.append("Agua y zonas urbanas: Esri Land Cover 2024 (Sentinel-2, 10 m)")
    filas += [f"Límites: {fuente_lim}", f"Elaboración: {elaboracion}"]
    nfil = sum(f.count("\n") + 1 for f in filas)
    rect_leg = (lx0 - 20 * u, ly0 - 90 * u, lx0 + lg_w + 140 * u, base_y + 10 * u)
    rb = 135 * u; cbx, cby = CW / 2, base_y - rb * 1.35
    rect_bru = (cbx - rb * 1.5, cby - rb * 1.7, cbx + rb * 1.5, base_y + 10 * u)
    sc_w = 1250 * u; rect_esc = (xi1 - sc_w - 120 * u, base_y - 260 * u, xi1 + 10 * u, base_y + 10 * u)

    # colocar el mapa (lo más grande posible) fuera de esos bloques
    mg = int(190 * u) if etiquetas else int(40 * u)
    bx0, by0, bx1, by1 = int(xi0 - 60 * u + mg * 0.4), int(yi0 - 60 * u + mg * 0.4), int(xi1 + 60 * u - mg * 0.4), int(yi1 + 60 * u - mg * 0.4)
    base = min((bx1 - bx0) / w2, (by1 - by0) / h2)
    mask_small = np.asarray((src_rgba.getchannel("A")).resize((w2, h2), Image.LANCZOS), np.float32) / 255
    zonas = (rect_tit, rect_leg, rect_bru, rect_esc)
    if perfil:
        pk0 = _picos(P, 1)[0]; alto_p = _perfil_dim(P, pk0[0], (xi1 - xi0) + 80 * u, u, exag_perfil, 820 if not horiz else 380) + 340 * u
        rect_perf = (xi0 - 40 * u, rect_leg[1] - 60 * u - alto_p, xi1 + 40 * u, rect_leg[1] - 60 * u); zonas += (rect_perf,)
    sc_ok = None; pad = 110 * u if etiquetas else 60 * u
    for s_ in np.arange(1.0, 0.40, -0.02):
        sc = base * s_; fw, fh_ = int(w2 * sc), int(h2 * sc)
        cand = [(ox, oy) for oy in np.linspace(by0, by1 - fh_, 9) for ox in np.linspace(bx0, bx1 - fw, 9)]
        cx0, cy0 = (bx0 + bx1 - fw) / 2, (by0 + by1 - fh_) / 2; cand.sort(key=lambda p: (p[0] - cx0) ** 2 + (p[1] - cy0) ** 2)
        for ox, oy in cand:
            ox, oy = int(ox), int(oy); hit = False
            for (a, b, c, d_) in zonas:
                a, b, c, d_ = a - pad, b - pad, c + pad, d_ + pad
                i0, i1 = int(max(0, (a - ox) / sc)), int(min(w2, (c - ox) / sc)); j0, j1 = int(max(0, (b - oy) / sc)), int(min(h2, (d_ - oy) / sc))
                if i1 > i0 and j1 > j0 and (mask_small[j0:j1, i0:i1] > 0.5).any(): hit = True; break
            if not hit: sc_ok = sc; pos = (ox, oy); break
        if sc_ok: break
    sc = sc_ok or base * 0.5; fw, fh_ = int(w2 * sc), int(h2 * sc)
    ox, oy = pos if sc_ok else (int((bx0 + bx1 - fw) / 2), int((by0 + by1 - fh_) / 2))
    rr = src_rgba.resize((fw, fh_), Image.LANCZOS if sc < 1 else Image.BICUBIC)
    # sombra suave bajo la provincia
    sombra = Image.new("L", (CW, CH), 0); sombra.paste(rr.getchannel("A").point(lambda v: int(v * 0.55)), (ox + int(26 * u), oy + int(34 * u)))
    sombra = sombra.filter(ImageFilter.GaussianBlur(30 * u))
    img.paste(Image.new("RGB", (CW, CH), (128, 134, 146)), (0, 0), sombra.point(lambda v: int(v * 0.55)))
    img.paste(rr.convert("RGB"), (ox, oy), rr.getchannel("A")); dr = ImageDraw.Draw(img)
    m_px = cs / sc                                                                # metros por píxel del lienzo

    # ---------- etiquetas: provincias vecinas, mar, Haití ----------
    if etiquetas and limites:
        try:
            from pyproj import Transformer
            pg, veci, libre = _vecinos(limites, provincia, None)
            if pg is None: raise ValueError('provincia no encontrada en el archivo de límites')
            ocu = Image.new("L", (CW // 4, CH // 4), 0); od = ImageDraw.Draw(ocu)
            ocu.paste(rr.getchannel("A").resize((max(1, fw // 4), max(1, fh_ // 4))).point(lambda v: 255 if v > 40 else 0), (ox // 4, oy // 4))
            for (a, b, c, d_) in zonas: od.rectangle([a / 4, b / 4, c / 4, d_ / 4], fill=255)
            to_ll = Transformer.from_crs(32619, 4326, always_xy=True)
            etq = []                                                              # (texto, tramo, fuente_tam, tracking)
            for nombre, inter in veci: etq.append((nombre, inter, 58 * u, 0.38))
            libres = {"HAITÍ": [], "MAR CARIBE": [], "OCÉANO ATLÁNTICO": []}
            from shapely.ops import linemerge, substring
            lm = linemerge(libre) if libre.geom_type == "MultiLineString" else libre
            lns = list(lm.geoms) if hasattr(lm, "geoms") else [lm]
            for ln in lns:
                if ln.geom_type != "LineString" or ln.length < 6000: continue
                npz = max(1, int(ln.length // 3000)); lim_ = np.linspace(0, ln.length, npz + 1); clases = []
                for i in range(npz):                                               # se clasifica cada tramo de ~3 km: costa y frontera con Haití pueden ir seguidas
                    seg = substring(ln, lim_[i], lim_[i + 1]); pp = _punto_tramo(seg, pg)
                    if not pp: clases.append(None); continue
                    x, y, ang, nx, ny, _l = pp; lon, lat = to_ll.transform(x, y)
                    if lon < -71.45 and nx < -0.4 and lat > 18.03: clases.append("HAITÍ")
                    elif lat > 19.0 or (lon > -68.6 and nx > 0.3): clases.append("OCÉANO ATLÁNTICO")
                    else: clases.append("MAR CARIBE")
                i = 0
                while i < npz:                                                     # tramos consecutivos de la misma clase -> una línea
                    j = i
                    while j + 1 < npz and clases[j + 1] == clases[i]: j += 1
                    if clases[i]:
                        tr_ = substring(ln, lim_[i], lim_[j + 1])
                        if tr_.length >= 6000: libres[clases[i]].append((tr_.length, tr_))
                    i = j + 1
            for k, lst in libres.items():
                if lst: etq.append((k, max(lst, key=lambda q: q[0])[1], 66 * u, 0.55))
            for nombre, tramo, tam, trk_ in sorted(etq, key=lambda e: -e[1].length):
                pp = _punto_tramo(tramo, pg)
                if not pp: continue
                x, y, ang, nx, ny, _L = pp; fo = _fuente("Light", tam); capa = _capa_texto(nombre.upper(), fo, trk_, ang)
                hh = 0.5 * tam * 1.2; puesto = False
                for k_ in range(7):
                    dist = 85 * u + hh + k_ * 45 * u
                    cxp = ox + (x - X0) / cs * sc + nx * dist / 1.0 * 1.0; cyp = oy + (Y1 - y) / cs * sc - ny * dist
                    px0, py0 = int(cxp - capa.width / 2), int(cyp - capa.height / 2)
                    if px0 < xi0 - 60 * u or py0 < yi0 - 60 * u or px0 + capa.width > xi1 + 60 * u or py0 + capa.height > yi1 + 60 * u: continue
                    pq = capa.resize((max(1, capa.width // 4), max(1, capa.height // 4)))
                    reg = np.asarray(ocu.crop((px0 // 4, py0 // 4, px0 // 4 + pq.width, py0 // 4 + pq.height)))
                    if reg.shape == np.asarray(pq).shape and ((reg > 0) & (np.asarray(pq) > 30)).any(): continue
                    img.paste(Image.new("RGB", capa.size, GRIS), (px0, py0), capa); puesto = True
                    od.rectangle([px0 // 4, py0 // 4, px0 // 4 + pq.width, py0 // 4 + pq.height], fill=255); break
                if not puesto: print(f"  etiqueta omitida (sin espacio): {nombre}")
        except Exception as e:
            print("  aviso: no se pudieron rotular los vecinos:", repr(e))
    dr = ImageDraw.Draw(img)

    # ---------- cimas y perfil ----------
    pks = _picos(P, max(picos, 1 if perfil else 0)) if (picos or perfil) else []
    for i, (r_, c_, zp) in enumerate(pks[:picos] if picos else []):
        xp, yp = ox + (c_ + 0.5) * sc, oy + (r_ + 0.5) * sc; tt = 20 * u
        dr.polygon([(xp, yp - tt), (xp - tt * 0.9, yp + tt * 0.7), (xp + tt * 0.9, yp + tt * 0.7)], fill=(52, 56, 66), outline=(250, 250, 250))
        nom = (nombres_picos[i] if nombres_picos and i < len(nombres_picos) else ("Punto más alto" if i == 0 else "Cima"))
        dr.text((xp + 34 * u, yp - 38 * u), nom, font=fcs, fill=(52, 56, 66), stroke_width=max(2, int(6 * u)), stroke_fill=(250, 250, 248))
        dr.text((xp + 34 * u, yp + 4 * u), f"{zp:.0f} m".replace(",", " "), font=fct, fill=(52, 56, 66), stroke_width=max(2, int(6 * u)), stroke_fill=(250, 250, 248))
    if perfil and pks:
        from pyproj import Transformer
        r_, c_, _z = pks[0]; lat_ = Transformer.from_crs(32619, 4326, always_xy=True).transform(X0 + c_ * cs, Y1 - r_ * cs)[1]
        _perfil(img, P, r_, rect_perf, u, RAMPA, gamma_color, zlo, zhi, lat_, fcs, fct, tuple(min(255, v + 9) for v in fondo))
    dr = ImageDraw.Draw(img)

    # ---------- leyenda de altitud ----------
    n = int(lg_w); xs_ = np.arange(n) / max(n - 1, 1); barra = _rampa(xs_ ** gamma_color, RAMPA).astype(np.uint8)[None, :, :].repeat(int(lg_h), 0)
    img.paste(Image.fromarray(barra), (int(lx0), int(ly0)))
    dr.rectangle([lx0, ly0, lx0 + lg_w, ly0 + lg_h], outline=(190, 190, 184), width=max(1, int(2 * u)))
    v = zlo
    while v <= zhi + 0.1:
        xt = lx0 + (v - zlo) / max(zhi - zlo, 1) * lg_w
        dr.line([xt, ly0, xt, ly0 - 14 * u], fill=GRIS, width=max(1, int(2 * u)))
        t = f"{int(v)}" + (" m" if v + paso_z > zhi + 0.1 else "")
        dr.text((xt, ly0 - 20 * u), t, font=fcs, fill=GRIS, anchor="ms"); v += paso_z
    yy = ly0 + lg_h + 38 * u
    for ln in filas:
        for l2 in ln.split("\n"): dr.text((lx0, yy), l2, font=fct, fill=(150, 154, 150)); yy += 50 * u

    # ---------- brújula ----------
    _brujula(dr, cbx, cby, rb, (92, 100, 94), _fuente("Regular", 46 * u))

    # ---------- escala ----------
    denom = m_px / (0.0254 / 200.0); denom = int(round(denom / 1000.0) * 1000)
    objetivo = m_px * 0.75 * sc_w / 1000.0
    km = next((v for v in (1, 2, 4, 8, 12, 20, 40, 60, 80, 100, 120, 160, 200) if v >= objetivo * 0.8), 200)       # múltiplos de 4 (4 tramos)
    ancho = km * 1000 / m_px; ex0 = xi1 - ancho; ey0 = base_y - 120 * u
    dr.text((ex0 + ancho / 2, ey0 - 60 * u), f"Escala 1: {denom:,}".replace(",", " "), font=fcs, fill=GRIS, anchor="ms")
    dr.line([ex0, ey0, ex0 + ancho, ey0], fill=GRIS, width=max(2, int(3 * u))); dr.line([ex0, ey0 + 22 * u, ex0 + ancho, ey0 + 22 * u], fill=GRIS, width=max(1, int(2 * u)))
    for i in range(5):
        xt = ex0 + i * ancho / 4; dr.line([xt, ey0 - 8 * u, xt, ey0 + 30 * u], fill=GRIS, width=max(1, int(2 * u)))
        val = km * i / 4; t = (f"{val:g}") + (" km" if i == 4 else "")
        dr.text((xt, ey0 + 44 * u), t, font=fct, fill=GRIS, anchor="ma")
    img.save(salida, quality=94, dpi=(200, 200)); print("listo:", salida, img.size)
    if mostrar:
        try:
            from IPython.display import display; display(img.resize((img.width // 4, img.height // 4)))
        except Exception: pass
    return salida


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("provincia"); ap.add_argument("--estilo", choices=["poster", "render"], default="poster")
    ap.add_argument("-o", "--salida"); ap.add_argument("--trabajo", default="trabajo_hipso"); ap.add_argument("--ign", action="store_true")
    ap.add_argument("--blender"); ap.add_argument("--muestras", type=int, default=24); ap.add_argument("--ancho-render", type=int, default=3600)
    a = ap.parse_args(); lim = dict(archivo="provincias.gpkg", campo="TOPONIMIA") if a.ign else None
    if a.estilo == "render": generar_render_hipso(a.provincia, a.salida, a.trabajo, limites=lim, blender=a.blender, muestras=a.muestras, ancho_render=a.ancho_render, mostrar=False)
    else: generar_poster_hipso(a.provincia, a.salida, a.trabajo, limites=lim, blender=a.blender, muestras=a.muestras, ancho_render=a.ancho_render, mostrar=False)
