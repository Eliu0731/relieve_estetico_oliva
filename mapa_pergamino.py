"""Estilo «pergamino» (referencia: mapa de Tailandia): papel crema con manchas y grano, relieve verde-olivo con sombras cálidas y mucho detalle,
ríos y lagos en azul grisáceo, la provincia como una losa con sombra suave sobre el papel, pueblos con punto, cima con triángulo, nombres de
las vecinas en cursiva sobre el papel, título espaciado abajo y barra de escala.

    from mapa_pergamino import generar_pergamino
    generar_pergamino("San José de Ocoa", titulo="Ocoa", limites=dict(archivo="provincias.gpkg", campo="TOPONIMIA"),
                      dem="gem15", etiquetas="muchas", vecinas=False)

dem        "cop30" (Copernicus GLO-30, por defecto), "gem15" (GEM-15 de Google, 15 m), "terrarium" (AWS, SRTM) o GeoTIFF propios separados por ";".
etiquetas  cantidad de rótulos: "ninguna" | "pocas" | "normal" | "muchas" | "todas"; n_pueblos, n_cimas y n_parajes la afinan uno a uno.
vecinas    nombres de las provincias vecinas sobre el papel (True/False); rotulos_mar: Mar Caribe, Océano Atlántico y Haití (True/False).

Solo Python (sin Blender). Necesita DO.txt de GeoNames en la carpeta de trabajo (se intenta descargar si falta).
"""
import math, os, csv, io, zipfile
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi
import mapa_cobertura as mc
import mapa_hipso as mh

AQUI = os.path.dirname(os.path.abspath(__file__))
PAPEL = (235, 227, 199)
RAMPA_NAT = [(0.00, (90, 128, 50)), (0.18, (110, 138, 56)), (0.38, (146, 146, 74)), (0.58, (176, 152, 96)), (0.80, (152, 120, 82)), (1.00, (124, 94, 66))]


# (pueblos, cimas, parajes) por nivel de etiquetas
NIVELES_ETIQ = {"ninguna": (0, 0, 0), "pocas": (5, 1, 0), "normal": (9, 1, 0), "muchas": (16, 3, 10), "todas": (28, 6, 30)}
NOMBRES_DEM = {"cop30": "Copernicus GLO-30", "gem15": "GEM-15 © Google (CC BY 4.0), 15 m", "terrarium": "AWS Terrain Tiles (SRTM)"}


def _f(arch, tam):
    for c in (os.path.join(AQUI, "fuentes", arch), f"/usr/share/fonts/truetype/google-fonts/{arch}"):
        try: return ImageFont.truetype(c, max(8, int(tam)))
        except Exception: pass
    return ImageFont.load_default()


def _texto(dr, xy, t, fo, fill, tracking=0.0, anchor="l", stroke=None):
    tr = tracking * fo.size; w = sum(dr.textlength(ch, font=fo) + tr for ch in t) - tr; x, y = xy
    if anchor == "c": x -= w / 2
    elif anchor == "r": x -= w
    for ch in t:
        if stroke: dr.text((x, y), ch, font=fo, fill=fill, stroke_width=stroke[0], stroke_fill=stroke[1])
        else: dr.text((x, y), ch, font=fo, fill=fill)
        x += dr.textlength(ch, font=fo) + tr
    return w


def _ruido(rng, H, W, sigma, f=4):
    n = rng.standard_normal((H // f + 2, W // f + 2)).astype(np.float32); n = ndi.gaussian_filter(n, sigma / f); n /= n.std() + 1e-6
    return np.asarray(Image.fromarray(n).resize((W, H), Image.BILINEAR))


def _papel(H, W, semilla=7):
    rng = np.random.default_rng(semilla)
    m = 0.016 * _ruido(rng, H, W, 240) + 0.010 * _ruido(rng, H, W, 80) + 0.008 * _ruido(rng, H, W, 16)
    pap = np.array(PAPEL, np.float32)[None, None, :] * (1 + m[..., None])
    mancha = np.clip((_ruido(rng, H, W, 260) - 1.0) / 1.2, 0, 1) * 0.035                  # manchas de envejecimiento
    pap = pap * (1 - mancha[..., None] * np.array([0.35, 0.55, 0.95], np.float32))
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32); r = np.hypot((xx - W / 2) / (W / 2), (yy - H / 2) / (H / 2)) / 1.414
    return pap * (1 - 0.10 * r ** 2.2)[..., None], rng


def _relieve(P, exag=2.0, vsat=1.0):
    """Color del relieve (verde→olivo→caqui→marrón por altura) con sombreado multidireccional y textura de alta frecuencia."""
    z = P["zs"]; cs = P["cs"]; z0 = P["z0"]
    gy, gx = np.gradient(z * exag, cs); slope = np.arctan(np.hypot(gx, gy)); asp = np.arctan2(-gx, gy)
    hs = lambda az, alt: np.sin(np.radians(alt)) * np.cos(slope) + np.cos(np.radians(alt)) * np.sin(slope) * np.cos(np.radians(az) - asp)
    ps = ((315, 34, .52), (255, 40, .20), (20, 44, .16), (0, 70, .12))
    d = sum(w * hs(a, e) for a, e, w in ps) - sum(w * math.sin(math.radians(e)) for a, e, w in ps)
    hp = ndi.gaussian_filter(z0, 0.7) - ndi.gaussian_filter(z0, max(2.0, 160.0 / cs)); hp = np.clip(hp / (np.percentile(np.abs(hp), 98) + 1e-6), -1, 1)
    d = d + 0.30 * hp
    t = np.clip((z0 - P["zlo"]) / max(P["zhi"] - P["zlo"], 1.0), 0, 1) ** 0.85
    col = mh._rampa(t, RAMPA_NAT)
    emp = np.clip((np.degrees(np.arctan(np.hypot(*np.gradient(z0, cs)))) - 12) / 28, 0, 1)[..., None]
    col = col * (1 - 0.26 * emp) + np.array([118, 98, 60], np.float32) * 0.26 * emp          # laderas empinadas: más pardas
    col = col * (1 + 0.85 * d)[..., None]
    ss = np.clip(-d * 2.0, 0, 1)[..., None]; ll = np.clip(d * 2.0, 0, 1)[..., None]
    col = col + ss * 0.26 * (np.array([62, 58, 30], np.float32) - col) + ll * 0.20 * (np.array([255, 246, 214], np.float32) - col)
    return np.clip(col, 0, 255)


def _geonames(trabajo):
    f = os.path.join(trabajo, "DO.txt")
    if not os.path.exists(f):
        try:
            import httpx
            z = zipfile.ZipFile(io.BytesIO(httpx.get("https://download.geonames.org/export/dump/DO.zip", timeout=120, follow_redirects=True).content))
            open(f, "wb").write(z.read("DO.txt"))
        except Exception as e:
            print("sin GeoNames (pueblos omitidos):", repr(e)[:80]); return []
    return [r for r in csv.reader(open(f, encoding="utf-8"), delimiter="\t", quoting=csv.QUOTE_NONE) if len(r) > 14]


def generar_pergamino(provincia, salida=None, trabajo="trabajo_pergamino", dem=None, limites=None, titulo=None, antetitulo="PROVINCIA DE",
                      ancho=2400, exageracion=2.0, n_pueblos=None, umbral_rios_km2=3.0, agua=True, vecinas=True, mostrar=True,
                      etiquetas="normal", n_cimas=None, n_parajes=None, rotulos_mar=True):
    if not limites: raise SystemExit("necesita limites=dict(archivo='provincias.gpkg', campo='TOPONIMIA')")
    if etiquetas not in NIVELES_ETIQ: raise SystemExit(f"etiquetas debe ser una de {list(NIVELES_ETIQ)}")
    _np, _nc, _npa = NIVELES_ETIQ[etiquetas]
    n_pueblos = _np if n_pueblos is None else int(n_pueblos); n_cimas = _nc if n_cimas is None else int(n_cimas); n_parajes = _npa if n_parajes is None else int(n_parajes)
    _dn = NOMBRES_DEM.get(str(dem or "cop30").strip(), "DEM propio")
    P = mh._preparar(provincia, trabajo, dem, limites); slug = P["slug"]; salida = salida or f"pergamino_{slug}.jpg"
    w2, h2, cs, X0, Y1 = P["w2"], P["h2"], P["cs"], P["X0"], P["Y1"]
    horiz = w2 / h2 > 1.15                                                  # provincias alargadas: lienzo apaisado 5:4
    W = int(ancho); H = int(W * (4 / 5 if horiz else 5 / 4)); u = min(W, H) / 1080.0
    col = _relieve(P, exageracion)
    # ---- agua: lagos/embalses (Esri) y ríos (flujo del DEM) ----
    if agua:
        try:
            D = mc.cargar_datos(provincia, trabajo, 2024, dem, (), sin_lc=False); K = int(round(cs / 10))
            lcw = (D["lc"][::K, ::K][:h2, :w2] == 1).astype(np.float32)
            lcw *= ndi.binary_erosion(P["alfa"] > 200, iterations=max(2, int(round(60 / cs)))).astype(np.float32); lcw = ndi.gaussian_filter(lcw, 0.8)   # sin halo azul en la costa
            col = col * (1 - 0.92 * lcw[..., None]) + np.array([156, 186, 214], np.float32) * 0.92 * lcw[..., None]
        except Exception as e: print("sin cobertura de agua:", repr(e)[:80])
    # ---- lienzo ----
    ancho_disp, alto_disp = 0.76 * W, 0.70 * H; s = min(ancho_disp / w2, alto_disp / h2)
    rw, rh = int(w2 * s), int(h2 * s)
    ox = int((W - rw) / 2); oy = int(0.06 * H + (0.74 * H - rh) * 0.35)
    rel = np.asarray(Image.fromarray(col.astype(np.uint8)).resize((rw, rh), Image.LANCZOS), np.float32)
    al = np.asarray(Image.fromarray(P["alfa"]).resize((rw, rh), Image.LANCZOS), np.float32) / 255.0
    pap, rng = _papel(H, W)
    A = np.zeros((H, W), np.float32); A[oy:oy + rh, ox:ox + rw] = al
    def desplazar(a, dx, dy): return np.roll(np.roll(a, dy, 0), dx, 1)
    s1 = ndi.gaussian_filter(desplazar(A, int(-0.016 * W), int(0.014 * W)), 0.016 * W); s2 = ndi.gaussian_filter(desplazar(A, int(-0.004 * W), int(0.004 * W)), 0.0032 * W)
    m = np.clip(0.62 * s1 + 0.55 * s2, 0, 0.82)[..., None]
    img = pap * (1 - m * (1 - np.array([78, 64, 36], np.float32) / 255.0))
    # ríos sobre el relieve (antes de pegarlo)
    capa = Image.fromarray(rel.astype(np.uint8)); dr0 = ImageDraw.Draw(capa)
    if agua:
        try:
            import mapa_rios as mr
            r0, c0, r1, c1, acc, T = mr._red_flujo(P, umbral_rios_km2)
            ok = ndi.binary_erosion(P["alfa"] > 200, iterations=3)
            for a0, b0, a1, b1, ac in zip(r0, c0, r1, c1, acc):
                if not (ok[int(np.clip(round(a0), 0, h2 - 1)), int(np.clip(round(b0), 0, w2 - 1))] and ok[int(np.clip(round(a1), 0, h2 - 1)), int(np.clip(round(b1), 0, w2 - 1))]): continue
                wd = max(1.0, (0.55 + 0.95 * math.log10(max(ac / T, 1.0))) * u * 0.9)
                dr0.line([(b0 * s, a0 * s), (b1 * s, a1 * s)], fill=(118, 154, 190), width=int(round(wd)))
            print(f"  {len(r0)} tramos de río")
        except Exception as e: print("sin ríos:", repr(e)[:80])
    rel = np.asarray(capa, np.float32)
    reg = img[oy:oy + rh, ox:ox + rw]; img[oy:oy + rh, ox:ox + rw] = rel * al[..., None] + reg * (1 - al[..., None])
    # borde fino de la losa (luz en el canto)
    borde = np.clip(al - ndi.gaussian_filter(al, 0.003 * W), 0, 1)
    img[oy:oy + rh, ox:ox + rw] += borde[..., None] * 38
    fino = rng.normal(0, 2.4, (H, W, 1)).astype(np.float32); img = np.clip(img + fino, 0, 255)       # grano
    im = Image.fromarray(img.astype(np.uint8)); dr = ImageDraw.Draw(im, "RGBA")
    px = lambda x, y: (ox + ((x - X0) / cs + 0.5) * s, oy + ((Y1 - y) / cs + 0.5) * s)
    lum = lambda x, y, r=int(0.02 * W): float(np.asarray(im.crop((int(x - r), int(y - r), int(x + r), int(y + r))).convert("L"), np.float32).mean())
    # ---- pueblos ----
    from pyproj import Transformer
    T4 = Transformer.from_crs(4326, mc.EPSG, always_xy=True); gn = _geonames(trabajo); cand = []
    for r in gn:
        if r[6] != "P": continue
        x, y = T4.transform(float(r[5]), float(r[4])); j, i = (x - X0) / cs, (Y1 - y) / cs
        if 0 <= i < h2 and 0 <= j < w2 and P["alfa"][int(i), int(j)] > 200: cand.append((r[1], int(r[14] or 0), r[7], x, y))
    cand.sort(key=lambda q: (not q[2].startswith("PPLA"), -q[1])); sel = []
    sep_p = 4500 if n_pueblos <= 9 else 3200 if n_pueblos <= 16 else 2400
    for q in cand:
        if len(sel) >= n_pueblos: break
        if all(math.hypot(q[3] - o[3], q[4] - o[4]) > sep_p for o in sel): sel.append(q)
    ocup = []                                                              # rectángulos ya ocupados por rótulos
    def choca(r, m=4):
        return any(r[0] < o[2] + m and r[2] > o[0] - m and r[1] < o[3] + m and r[3] > o[1] - m for o in ocup)
    for k, (nom, pop, fc, x, y) in enumerate(sel):
        cx, cy = px(x, y); cap = fc.startswith("PPLA"); fo = _f("Poppins-Medium.ttf", (19.5 if cap else 13.5) * u); rd = (4.6 if cap else 3.2) * u
        wt = sum(dr.textlength(ch, font=fo) + 0.04 * fo.size for ch in nom.upper()); rect = (cx - rd, cy - fo.size * 0.7, cx + rd + 5 * u + wt, cy + fo.size * 0.7)
        if choca(rect): print("  pueblo omitido (se superpone):", nom); continue
        ocup.append(rect)
        oscuro = lum(cx, cy) < 112; tc = (252, 250, 240) if oscuro else (28, 28, 22); halo = (20, 20, 14, 110) if oscuro else (250, 245, 225, 120)
        dr.ellipse([cx - rd, cy - rd, cx + rd, cy + rd], fill=(250, 248, 238), outline=(40, 40, 30), width=max(1, int(1.2 * u)))
        _texto(dr, (cx + rd + 5 * u, cy - fo.size * 0.62), nom.upper(), fo, tc, tracking=0.04, stroke=(max(1, int(1.6 * u)), halo))
    # ---- parajes (rótulos pequeños, sin mayúsculas) ----
    if n_parajes:
        usados = {q[0] for q in sel}; par = []
        for q in cand:
            if q[0] in usados or len(par) >= n_parajes: continue
            if all(math.hypot(q[3] - o[3], q[4] - o[4]) > 1800 for o in par + sel): par.append(q)
        for nom, pop, fc, x, y in par:
            cx, cy = px(x, y); fo = _f("Poppins-Regular.ttf", 9.6 * u); rd = 2.1 * u
            wt = sum(dr.textlength(ch, font=fo) + 0.02 * fo.size for ch in nom); rect = (cx - rd, cy - fo.size * 0.7, cx + rd + 4 * u + wt, cy + fo.size * 0.7)
            if choca(rect, 3): continue
            ocup.append(rect); oscuro = lum(cx, cy) < 112; tc = (252, 250, 240) if oscuro else (40, 40, 30); halo = (20, 20, 14, 100) if oscuro else (250, 245, 225, 110)
            dr.ellipse([cx - rd, cy - rd, cx + rd, cy + rd], fill=(250, 248, 238), outline=(40, 40, 30), width=max(1, int(0.9 * u)))
            _texto(dr, (cx + rd + 4 * u, cy - fo.size * 0.62), nom, fo, tc, tracking=0.02, stroke=(max(1, int(1.3 * u)), halo))
    # ---- cimas ----
    for i, j, h in (mh._picos(P, n=n_cimas, sep_m=8000 if n_cimas == 1 else 5000) if n_cimas else []):
        x = X0 + (j + .5) * cs; y = Y1 - (i + .5) * cs; cx, cy = px(x, y); nom = None; best = 3000
        for r in gn:
            if r[7] in ("MT", "PK", "HLL", "MTS") and r[1].startswith(("Loma", "Pico", "Alto", "Cerro", "Cordillera")):
                xx, yy = T4.transform(float(r[5]), float(r[4])); dd = math.hypot(xx - x, yy - y)
                if dd < best: best, nom = dd, r[1]
        tr = 7.5 * u; dr.polygon([(cx, cy - tr), (cx + tr, cy + tr * 0.8), (cx - tr, cy + tr * 0.8)], fill=(250, 248, 238), outline=(30, 30, 24))
        oscuro = lum(cx, cy) < 112; tc = (252, 250, 240) if oscuro else (28, 28, 22)
        hl = (20, 20, 14, 120) if oscuro else (250, 245, 225, 130)
        if nom: _texto(dr, (cx + 12 * u, cy - 14 * u), nom, _f("Gelasio-Italic.ttf", 17 * u), tc, tracking=0.03, stroke=(max(1, int(1.5 * u)), hl))
        _texto(dr, (cx + 12 * u, cy + 5 * u), f"{h:,.0f}".replace(",", " "), _f("Poppins-Regular.ttf", 12 * u), tc, stroke=(max(1, int(1.3 * u)), hl))
        ocup.append((cx - tr, cy - 16 * u, cx + 12 * u + (sum(dr.textlength(ch, font=_f("Gelasio-Italic.ttf", 17 * u)) + 0.03 * 17 * u for ch in nom) if nom else 40 * u), cy + 22 * u))
    # ---- vecinas, mar y Haití, en cursiva sobre el papel ----
    Ad = ndi.binary_dilation(A > 0.1, iterations=max(2, int(0.012 * W))).astype(np.float32)
    if vecinas or rotulos_mar:
        try:
            from pyproj import Transformer as _T
            from shapely.ops import linemerge, substring
            pg, veci, libre = mh._vecinos(limites, provincia, None); to_ll = _T.from_crs(mc.EPSG, 4326, always_xy=True)
            etq = [(str(nombre).title(), inter, 4200) for nombre, inter in veci] if vecinas else []
            libres = {"Haití": [], "Mar Caribe": [], "Océano Atlántico": []}
            lm = linemerge(libre) if libre.geom_type == "MultiLineString" else libre
            for ln in (list(lm.geoms) if hasattr(lm, "geoms") else [lm]):
                if ln.geom_type != "LineString" or ln.length < 6000: continue
                npz = max(1, int(ln.length // 3000)); lim_ = np.linspace(0, ln.length, npz + 1); clases = []
                for i in range(npz):                                                 # costa y frontera con Haití pueden ir seguidas
                    seg = substring(ln, lim_[i], lim_[i + 1]); pp = mh._punto_tramo(seg, pg)
                    if not pp: clases.append(None); continue
                    xx, yy, _a, nx_, ny_, _l = pp; lon, lat = to_ll.transform(xx, yy)
                    if lon < -71.45 and nx_ < -0.4 and lat > 18.03: clases.append("Haití")
                    elif lat > 19.0 or (lon > -68.6 and nx_ > 0.3): clases.append("Océano Atlántico")
                    else: clases.append("Mar Caribe")
                i = 0
                while i < npz:                                                       # tramos consecutivos de la misma clase -> uno solo
                    j = i
                    while j + 1 < npz and clases[j + 1] == clases[i]: j += 1
                    if clases[i]:
                        tr_ = substring(ln, lim_[i], lim_[j + 1])
                        if tr_.length >= 6000: libres[clases[i]].append((tr_.length, tr_))
                    i = j + 1
            for k, lst in libres.items():
                if lst and rotulos_mar: etq.append((k, max(lst, key=lambda q: q[0])[1], 6500))
            for nombre, tramo, d in sorted(etq, key=lambda e: -e[1].length):
                r = mh._punto_tramo(tramo, pg)
                if not r: continue
                x, y, ang, nx, ny, lon = r; mar = nombre in ("Mar Caribe", "Océano Atlántico", "Haití")
                puesto = False
                for rot, esc in ((ang if abs(ang) > 18 else 0, 1.0), (0, 1.0), (ang if abs(ang) > 18 else 0, 0.8), (0, 0.8), (90, 0.8)):
                    lay = mh._capa_texto(nombre, _f("Gelasio-Italic.ttf", (24 if mar else 21) * u * esc), 0.36 if mar else 0.22, rot)
                    cx, cy = px(x + nx * d, y + ny * d); ux, uy = nx, -ny           # dirección hacia fuera en el lienzo
                    for _ in range(18):                                             # alejar el rótulo hasta que no pise la provincia ni otro rótulo
                        x0b, y0b = int(cx - lay.width / 2), int(cy - lay.height / 2)
                        reg = Ad[max(y0b, 0):max(y0b + lay.height, 0), max(x0b, 0):max(x0b + lay.width, 0)]
                        if (reg.size == 0 or reg.mean() < 0.005) and not choca((x0b, y0b, x0b + lay.width, y0b + lay.height), 8): break
                        cx += ux * 0.008 * W; cy += uy * 0.008 * W
                    if not (lay.width / 2 + 0.015 * W <= cx <= W - lay.width / 2 - 0.015 * W and lay.height / 2 + 0.02 * H <= cy <= H - lay.height / 2 - 0.02 * H): continue
                    x0b, y0b = int(cx - lay.width / 2), int(cy - lay.height / 2); reg = Ad[y0b:y0b + lay.height, x0b:x0b + lay.width]
                    if (reg.size and reg.mean() > 0.005) or choca((x0b, y0b, x0b + lay.width, y0b + lay.height), 8): continue
                    ocup.append((x0b, y0b, x0b + lay.width, y0b + lay.height)); puesto = True
                    col_t = Image.new("RGBA", lay.size, (96, 112, 140, 235)); im.paste(col_t, (x0b, y0b), lay); break
                if not puesto: print("  rótulo omitido (sin espacio):", nombre)
        except Exception as e: print("sin vecinas:", repr(e)[:120])
    # ---- título y escala: en la esquina con más papel libre ----
    cand_r = {"inf_der": (0.58 * W, 0.80 * H, 0.94 * W, 0.95 * H), "inf_izq": (0.06 * W, 0.80 * H, 0.42 * W, 0.95 * H), "sup_der": (0.58 * W, 0.04 * H, 0.94 * W, 0.19 * H)}
    ocup = {k: float(A[int(v[1]):int(v[3]), int(v[0]):int(v[2])].mean()) for k, v in cand_r.items()}; pos = min(ocup, key=ocup.get)
    x0, y0, x1, y1 = cand_r[pos]; cxt = (x0 + x1) / 2
    ink = (46, 42, 30)
    _texto(dr, (cxt, y0 + 4 * u), antetitulo, _f("Poppins-Regular.ttf", 13 * u), ink, tracking=0.55, anchor="c")
    nombre = (titulo or provincia).upper(); fo = _f("Poppins-Medium.ttf", 33 * u)
    while sum(dr.textlength(ch, font=fo) + 0.30 * fo.size for ch in nombre) > (x1 - x0) and fo.size > 14: fo = _f("Poppins-Medium.ttf", fo.size - 2)
    _texto(dr, (cxt, y0 + 30 * u), nombre, fo, ink, tracking=0.30, anchor="c")
    # escala
    km = [5, 10, 20, 25, 50]; km = max([k for k in km if k * 1000 / cs * s <= 0.85 * (x1 - x0)] or [5])
    L = km * 1000 / cs * s; bx0 = cxt - L / 2; by = y0 + 30 * u + fo.size * 1.7 + 26 * u
    dr.line([(bx0, by), (bx0 + L, by)], fill=ink, width=max(1, int(1.3 * u)))
    for k in range(0, 3):
        xx = bx0 + L * k / 2; dr.line([(xx, by - 4 * u), (xx, by + 4 * u)], fill=ink, width=max(1, int(1.1 * u)))
        _texto(dr, (xx, by + 8 * u), f"{km * k / 2:g}" + (" km" if k == 2 else ""), _f("Poppins-Light.ttf", 10 * u), ink, anchor="c")
    _texto(dr, (0.5 * W, 0.972 * H), f"Relieve: {_dn} · Cobertura: Esri 2024 · Límites: IGN DPA 2023 · Diseño inspirado en mapas de relieve estilo pergamino",
           _f("Poppins-Light.ttf", 10.5 * u), (96, 86, 62), tracking=0.06, anchor="c")
    im.save(salida, quality=94, dpi=(250, 250)); print("listo:", salida, im.size)
    if mostrar:
        try:
            from IPython.display import display; display(im.resize((W // 3, H // 3)))
        except Exception: pass
    return salida
