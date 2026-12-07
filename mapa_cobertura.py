"""Mapa de cobertura del suelo (Esri Land Cover 10 m) sobre relieve sombreado, estilo póster, para una provincia de RD.

Uso (terminal):   python mapa_cobertura.py "La Vega" -o lavega.jpg
Uso (Python):     from mapa_cobertura import generar; generar("La Vega")

Datos (todo público, sin cuentas): Esri Sentinel-2 10m Land Cover (ArcGIS ImageServer), Copernicus GLO-30 (AWS),
límite administrativo de OpenStreetMap (Nominatim).
"""
import argparse, glob, hashlib, io, json, math, os, re, sys, time, unicodedata
from concurrent.futures import ThreadPoolExecutor
import numpy as np, httpx
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi
from pyproj import Transformer
import rasterio
from rasterio.io import MemoryFile
from rasterio.transform import from_origin
from rasterio.warp import reproject, Resampling

EPSG = 32619                      # UTM 19N cubre toda la República Dominicana
ESRI = "https://ic.imagery1.arcgis.com/arcgis/rest/services/Sentinel2_10m_LandCover/ImageServer/exportImage"
UA = {"User-Agent": "mapa-cobertura/1.0"}
PAL = {1: (26, 91, 171), 2: (53, 130, 33), 4: (135, 209, 158), 5: (255, 219, 92), 7: (237, 2, 42),
       8: (237, 233, 228), 9: (242, 250, 255), 11: (235, 207, 165)}
NOMBRES = {1: "Agua", 2: "Árboles", 4: "Vegetación inundada", 5: "Cultivos", 7: "Área construida",
           8: "Suelo desnudo", 9: "Nieve/Hielo", 11: "Pastizal / matorral"}
PESOS = {1: 1.6, 2: 1.0, 4: 1.3, 5: 1.0, 7: 1.5, 8: 1.3, 9: 1.0, 11: 1.0}   # prioridad de lo pequeño al reducir resolución


def _slug(s):
    return re.sub(r"[^a-z0-9]+", "_", unicodedata.normalize("NFKD", s.lower()).encode("ascii", "ignore").decode()).strip("_")


FUENTE_LIMITES = None   # dict(archivo=..., campo=...) -> usa un archivo vectorial propio (IGN, ONE, etc.) en lugar de OSM


def _norm(t):
    return re.sub(r"[^a-z0-9]+", " ", unicodedata.normalize("NFKD", str(t).lower()).encode("ascii", "ignore").decode()).strip()


def _limite_archivo(nombre, destino):
    """Lee el límite de `nombre` en un archivo vectorial (shp/gpkg/geojson): une las entidades cuyo campo coincide."""
    from pyogrio import raw as pr
    from shapely import wkb as _wkb
    from shapely.geometry import mapping
    from shapely.ops import unary_union
    import shapely
    f = FUENTE_LIMITES; capa = f.get("capa")
    meta, fids, geoms, campos = pr.read(f["archivo"], layer=capa, force_2d=True)
    nom = list(meta["fields"]); cols = {n: campos[i] for i, n in enumerate(nom)}
    campo = f.get("campo") or next((n for n in nom if _norm(n) in ("provincia", "prov", "nombre", "name_1", "toponimo", "name")), nom[0])
    if campo not in cols: raise SystemExit(f"El campo «{campo}» no existe. Campos disponibles: {nom}")
    crs = meta.get("crs")
    t = Transformer.from_crs(crs, 4326, always_xy=True) if crs and "4326" not in str(crs) else None
    sel = []
    for g, v in zip(geoms, cols[campo]):
        if g is not None and _norm(v) == _norm(nombre): sel.append(_wkb.loads(bytes(g)))
    if not sel: raise SystemExit(f"«{nombre}» no está en el campo «{campo}» de {f['archivo']}. Valores: {sorted(set(map(str, cols[campo])))[:40]}")
    g = unary_union([x.buffer(0) for x in sel])
    if t is not None: g = shapely.transform(g, lambda c: np.column_stack(t.transform(c[:, 0], c[:, 1])))
    json.dump({"type": "Feature", "properties": {}, "geometry": mapping(g)}, open(destino, "w")); print("límite (archivo):", nombre, "<-", os.path.basename(f["archivo"]))


def descargar_limite(nombre, destino):
    """Acepta varias unidades unidas con «+» (p. ej. «Santo Domingo + Distrito Nacional»): une sus polígonos."""
    if "+" in nombre:
        from shapely.geometry import shape, mapping
        from shapely.ops import unary_union
        gs = []
        for n in [x.strip() for x in nombre.split("+")]:
            tmp = destino + ".tmp"; _descargar_uno(n, tmp); gs.append(shape(json.load(open(tmp))["geometry"]).buffer(0)); os.remove(tmp)
        g = unary_union([x.buffer(0.0004) for x in gs]).buffer(-0.0004)
        json.dump({"type": "Feature", "properties": {}, "geometry": mapping(g)}, open(destino, "w")); return
    _descargar_uno(nombre, destino)


def _descargar_uno(nombre, destino):
    if FUENTE_LIMITES: return _limite_archivo(nombre, destino)
    for q in ({"state": nombre, "country": "Dominican Republic"}, {"state": f"Provincia {nombre}", "country": "Dominican Republic"},
              {"q": f"{nombre} Province, Dominican Republic"}, {"q": f"Provincia {nombre}, República Dominicana"}):
        for intento in range(3):
            try:
                r = httpx.get("https://nominatim.openstreetmap.org/search", headers=UA, timeout=60,
                              params={**q, "format": "jsonv2", "polygon_geojson": 1, "limit": 8}); r.raise_for_status(); break
            except Exception:
                time.sleep(2)
        else:
            continue
        time.sleep(1.1)
        for it in r.json():
            g = it.get("geojson") or {}
            if (g.get("type") in ("Polygon", "MultiPolygon") and it.get("osm_type") == "relation"
                    and 17.3 < float(it["lat"]) < 20.2 and -72.2 < float(it["lon"]) < -68.1
                    and it.get("addresstype") in ("state", "province", "region", "city", "county")):
                json.dump({"type": "Feature", "properties": {}, "geometry": g}, open(destino, "w"))
                print("límite:", it.get("display_name")); return
    raise SystemExit(f"No encontré «{nombre}» en Nominatim. Revisa la ortografía (p. ej. «Monseñor Nouel»).")


def _fuente(nombre, tam):
    cand = {"Bold": ["/usr/share/fonts/opentype/inter/Inter-Bold.otf", "DejaVuSans-Bold.ttf"],
            "Regular": ["/usr/share/fonts/opentype/inter/Inter-Regular.otf", "DejaVuSans.ttf"]}[nombre]
    try:
        import matplotlib; cand.append(os.path.join(matplotlib.get_data_path(), "fonts/ttf", cand[-1]))
    except Exception:
        pass
    for c in cand:
        try: return ImageFont.truetype(c, tam)
        except Exception: pass
    return ImageFont.load_default()


def _terrarium(bb, z=13):
    """Mosaico de teselas AWS Terrarium (SRTM) que cubre bb=(lon0, lat0, lon1, lat1). Devuelve (array de alturas, transform en Web Mercator)."""
    n = 2 ** z; tx = lambda lo: (lo + 180) / 360 * n; ty = lambda la: (1 - math.asinh(math.tan(math.radians(la))) / math.pi) / 2 * n
    x0, x1 = int(tx(bb[0])) - 1, int(tx(bb[2])) + 1; y0, y1 = int(ty(bb[3])) - 1, int(ty(bb[1])) + 1
    mos = np.zeros(((y1 - y0 + 1) * 256, (x1 - x0 + 1) * 256), np.float32)
    def pedir(xy):
        x, y = xy; url = f"https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"; err = None
        for k in range(5):
            try:
                r = httpx.get(url, timeout=60, follow_redirects=True); r.raise_for_status()
                a = np.asarray(Image.open(io.BytesIO(r.content)).convert("RGB"), np.float32); return x, y, a[..., 0] * 256 + a[..., 1] + a[..., 2] / 256 - 32768
            except Exception as e:
                err = e; time.sleep(1 + k)
        raise err
    with ThreadPoolExecutor(8) as ex:
        for x, y, a in ex.map(pedir, [(x, y) for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)]):
            mos[(y - y0) * 256:(y - y0 + 1) * 256, (x - x0) * 256:(x - x0 + 1) * 256] = a
    c = 2 * math.pi * 6378137.0; res = c / (256 * n)
    return mos, from_origin(x0 * 256 * res - c / 2, c / 2 - y0 * 256 * res, res, res)


def cargar_datos(provincia, trabajo="trabajo_cobertura", anio=2024, dem=None, quitar_clases=(), sin_lc=False, margen=0):
    """Descarga/lee límite, cobertura Esri y DEM. Devuelve dict con lc (10 m), z (10 m), rejilla y polígonos."""
    slug = _slug(provincia); os.makedirs(trabajo, exist_ok=True)
    gj = f"{trabajo}/{slug}.geojson"
    if not os.path.exists(gj): descargar_limite(provincia, gj)
    g = json.load(open(gj))["geometry"]
    polys = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
    tr = Transformer.from_crs(4326, EPSG, always_xy=True)
    P = [tr.transform(p[0], p[1]) for pl in polys for p in pl[0]]
    xs, ys = zip(*P)
    RES = 10
    X0 = int(min(xs) // 100 * 100) - 200 - margen; X1 = int(max(xs) // 100 * 100) + 300 + margen
    Y0 = int(min(ys) // 100 * 100) - 200 - margen; Y1 = int(max(ys) // 100 * 100) + 300 + margen
    K = max(1, math.ceil(max(X1 - X0, Y1 - Y0) / RES / 4400))       # factor de reducción: la provincia mide <= ~4400 px
    X1 = X0 + math.ceil((X1 - X0) / (RES * K)) * RES * K; Y1 = Y0 + math.ceil((Y1 - Y0) / (RES * K)) * RES * K
    W, H = (X1 - X0) // RES, (Y1 - Y0) // RES
    print(f"{provincia}: {(X1-X0)/1000:.0f}×{(Y1-Y0)/1000:.0f} km, rejilla {W}×{H} a 10 m, salida a {RES*K} m/px")

    # ---- cobertura Esri ----
    cf = f"{trabajo}/{slug}_lc{anio}.npy"
    if sin_lc: lc = np.zeros((H, W), np.uint8)                     # capa propia: no se descarga la cobertura Esri
    elif os.path.exists(cf) and np.load(cf, mmap_mode="r").shape == (H, W):
        lc = np.load(cf)
    else:
        lc = np.zeros((H, W), np.uint8); CH = 1900
        t = str(int(time.mktime((anio, 7, 1, 0, 0, 0, 0, 0, 0)) * 1000))
        def pedir(ij):
            i, j = ij; w = min(CH, W - i); h = min(CH, H - j); bx0 = X0 + i * RES; by1 = Y1 - j * RES
            p = {"f": "json", "bbox": f"{bx0},{by1-h*RES},{bx0+w*RES},{by1}", "bboxSR": EPSG, "imageSR": EPSG, "size": f"{w},{h}",
                 "format": "tiff", "pixelType": "U8", "interpolation": "RSP_NearestNeighbor", "time": t}
            for k in range(5):
                try:
                    d = httpx.get(ESRI, params=p, timeout=120).json()
                    with MemoryFile(httpx.get(d["href"], timeout=180).content) as mf, mf.open() as s: return i, j, s.read(1)
                except Exception as e:
                    err = e; time.sleep(2 + 2 * k)
            raise err
        jobs = [(i, j) for j in range(0, H, CH) for i in range(0, W, CH)]
        with ThreadPoolExecutor(4) as ex:
            for n, (i, j, a) in enumerate(ex.map(pedir, jobs)):
                lc[j:j + a.shape[0], i:i + a.shape[1]] = a; print(f"  cobertura {n+1}/{len(jobs)}", end="\r")
        print(); np.save(cf, lc)
    nub = np.isin(lc, [10, *quitar_clases])                           # nubes y clases quitadas -> clase vecina
    if nub.any() and not nub.all(): lc = lc[tuple(ndi.distance_transform_edt(nub, return_distances=False, return_indices=True))]
    pal = {c: v for c, v in PAL.items() if c not in quitar_clases}

    # ---- DEM (MDT) ----
    fuente = "cop30" if dem is None else str(dem).strip()
    clave = "dem" if fuente == "cop30" else "dem_" + (fuente if fuente in ("gem15", "terrarium") else "propio_" + hashlib.md5(fuente.encode()).hexdigest()[:8])
    df = f"{trabajo}/{slug}_{clave}.npy"
    if os.path.exists(df) and np.load(df, mmap_mode="r").shape == (H, W):
        z = np.load(df)
    else:
        T_ll = Transformer.from_crs(EPSG, 4326, always_xy=True)
        ll = [T_ll.transform(x, y) for x in (X0, X1) for y in (Y0, Y1)]
        bb = (min(p[0] for p in ll), min(p[1] for p in ll), max(p[0] for p in ll), max(p[1] for p in ll))
        tf = from_origin(X0, Y1, RES, RES); z = np.full((H, W), np.nan, np.float32)
        def _poner(src_band, **kw):
            nonlocal z
            tmp = np.full((H, W), np.nan, np.float32)
            reproject(src_band, tmp, dst_transform=tf, dst_crs=f"EPSG:{EPSG}", resampling=Resampling.cubic, dst_nodata=np.nan, **kw)
            m = np.isnan(z) & ~np.isnan(tmp); z[m] = tmp[m]
        if fuente == "gem15":                                         # DTM de 15 m de Google (CC BY 4.0), ventanas del COG remoto
            import gem15
            urls = gem15.fuentes(bb); print("  DEM: GEM-15 (Google) ·", ", ".join(u.split("/gem-15/")[1] for u in urls))
            for u in urls:
                with gem15.abrir(u, trabajo) as s_: _poner(rasterio.band(s_, 1), src_nodata=(np.nan if s_.nodata is None else s_.nodata))
        elif fuente == "terrarium":                                   # AWS Terrain Tiles (SRTM, ~19 m/px a z13)
            mos, tf_m = _terrarium(bb); print(f"  DEM: AWS Terrarium · mosaico {mos.shape[1]}×{mos.shape[0]}")
            _poner(mos, src_transform=tf_m, src_crs="EPSG:3857")
        else:
            archivos = []
            if fuente == "cop30":
                for la in range(math.floor(bb[1]), math.floor(bb[3]) + 1):
                    for lo in range(math.floor(bb[0]), math.floor(bb[2]) + 1):
                        n = f"Copernicus_DSM_COG_10_{'N' if la>=0 else 'S'}{abs(la):02d}_00_{'E' if lo>=0 else 'W'}{abs(lo):03d}_00_DEM"
                        f = f"{trabajo}/{n}.tif"
                        if not os.path.exists(f):
                            r = None
                            for intento in range(4):
                                try:
                                    r = httpx.get(f"https://copernicus-dem-30m.s3.amazonaws.com/{n}/{n}.tif", timeout=300, follow_redirects=True)
                                    if r.status_code in (200, 404): break
                                except Exception:
                                    pass
                                time.sleep(2 + 2 * intento)
                            if r is None or r.status_code != 200:
                                print(f"  AVISO: no se pudo bajar {n} (código {getattr(r, 'status_code', 'sin respuesta')}); esa zona saldrá sin relieve"); continue
                            open(f, "wb").write(r.content)
                        archivos.append(f)
            else:                                                     # GeoTIFF propios (cualquier CRS), separados por ';'
                for pat in fuente.split(";"): archivos += glob.glob(pat.strip())
            if not archivos: raise SystemExit("No hay DEM para esta zona")
            for f in archivos:
                with rasterio.open(f) as s_: _poner(rasterio.band(s_, 1))
        z = np.nan_to_num(z, nan=0.0); np.save(df, z)

    return dict(slug=slug, lc=lc, z=z, X0=X0, Y1=Y1, W=W, H=H, RES=RES, K=K, polys=polys, tr=tr, pal={c: v for c, v in PAL.items() if c not in quitar_clases})


def _pastel(img, cx, cy, R, pct, pal, S, F, titulo="% de cobertura"):
    """Gráfico de pastel: porcentajes dentro de las porciones grandes y fuera (con línea guía) en las pequeñas. pct = [(clase, %)] de mayor a menor."""
    import math as _m
    tot = sum(p for _, p in pct); SSs = 3; pad = int(R * 0.15); L = 2 * R + 2 * pad
    patch = Image.new("RGBA", (L * SSs, L * SSs), (0, 0, 0, 0)); d = ImageDraw.Draw(patch)
    box = [pad * SSs, pad * SSs, (pad + 2 * R) * SSs, (pad + 2 * R) * SSs]; a0 = -90.0; ang = []
    for c, p in pct:
        a1 = a0 + 360.0 * p / tot; d.pieslice(box, a0, a1, fill=tuple(pal[c]) + (255,), outline=(255, 255, 255, 255), width=max(2, int(2 * S * SSs)))
        ang.append((a0 + a1) / 2 + 90.0); a0 = a1                      # ángulo medio desde las 12 h, en sentido horario
    patch = patch.resize((L, L), Image.LANCZOS); img.paste(patch, (int(cx - R - pad), int(cy - R - pad)), patch)
    dr = ImageDraw.Draw(img); fb = F("Bold", 92); dr.text((cx - dr.textlength(titulo, font=fb) / 2, cy - R - 150 * S), titulo, font=fb, fill=(15, 15, 15))
    fmt = lambda p: f"{p:.0f}%" if p >= 10 else (f"{p:.1f}%" if p >= 1 else (f"{p:.2f}%" if p >= 0.01 else "<0.01%"))
    fi = F("Regular", 58); pos = lambda r, th: (cx + r * _m.sin(_m.radians(th)), cy - r * _m.cos(_m.radians(th)))
    fuera = []
    for (c, p), th in zip(pct, ang):
        if p / tot >= 0.07:
            x, y = pos(0.62 * R, th); col = (255, 255, 255) if sum(pal[c]) * 0.33 < 150 else (45, 45, 45); t = fmt(p)
            dr.text((x - dr.textlength(t, font=fi) / 2, y - 30 * S), t, font=fi, fill=col)
        else: fuera.append((c, p, th))
    for lado in (-1, 1):                                               # etiquetas pequeñas: columna a cada lado, sin solaparse
        g = sorted([f for f in fuera if (_m.sin(_m.radians(f[2])) >= 0) == (lado > 0)], key=lambda f: pos(R, f[2])[1]); prev = -1e9
        for c, p, th in g:
            ex, ey = pos(R, th); ly = max(ey, prev + 74 * S); prev = ly; lx = cx + lado * (R + 150 * S); t = fmt(p)
            dr.line([(ex, ey), (lx - lado * 20 * S, ly)], fill=(70, 80, 110), width=max(2, int(3 * S)))
            dr.text((lx if lado > 0 else lx - dr.textlength(t, font=fi), ly - 30 * S), t, font=fi, fill=(55, 65, 95))


def generar(provincia, salida=None, trabajo="trabajo_cobertura", anio=2024, dem=None, autor=None,
            tinte_relieve=1.9, exageracion=2.2, mostrar=True, quitar_clases=(), limites=None, titulo=None, subtitulo=None, fuente_limites=None, pastel=True):
    """provincia: nombre en Nominatim (p. ej. 'La Vega'). quitar_clases: códigos a ocultar (4 = vegetación inundada, 9 = nieve/hielo, 8 = suelo desnudo...);
    sus píxeles pasan a la clase vecina y desaparecen de la leyenda. dem: None = Copernicus GLO-30, o ruta(s) GeoTIFF separadas por ';'."""
    global FUENTE_LIMITES
    FUENTE_LIMITES = limites          # p. ej. dict(archivo="provincias.gpkg", campo="TOPONIMIA") para usar el IGN en vez de OSM
    fuente_lim = fuente_limites or ("IGN (División Político-Administrativa 2023)" if limites else "OpenStreetMap")
    slug = _slug(provincia)
    salida = salida or f"mapa_{slug}_cobertura.jpg"
    D = cargar_datos(provincia, trabajo, anio, dem, quitar_clases)
    slug, lc, z, X0, Y1, W, H, RES, K, polys, tr, pal = (D[k] for k in ("slug", "lc", "z", "X0", "Y1", "W", "H", "RES", "K", "polys", "tr", "pal"))
    # ---- reducción a K×K con prioridad a clases pequeñas ----
    h2, w2 = H // K, W // K
    best = np.zeros((h2, w2), np.float32); cls = np.full((h2, w2), 11, np.uint8)
    for c, wt in PESOS.items():
        cnt = (lc == c).reshape(h2, K, w2, K).sum((1, 3)).astype(np.float32) * wt
        m = cnt > best; best[m] = cnt[m]; cls[m] = c
    lcs = lc[::K, ::K].copy(); del lc
    z = z.reshape(h2, K, w2, K).mean((1, 3)); cs = float(RES * K)
    z = ndi.gaussian_filter(z, 1.0 if K > 1 else 2.0)
    # ---- máscara de la provincia ----
    SS = 2; mk = Image.new("L", (w2 * SS, h2 * SS), 0); d = ImageDraw.Draw(mk)
    px = lambda ring: [((x - X0) / cs * SS, (Y1 - y) / cs * SS) for x, y in (tr.transform(p[0], p[1]) for p in ring)]
    for pl in polys:
        d.polygon(px(pl[0]), fill=255)
        for hole in pl[1:]: d.polygon(px(hole), fill=0)
    mask = np.asarray(mk.resize((w2, h2), Image.LANCZOS), np.float32) / 255
    cnt = {c: int(((lcs == c) & (mask > 0.5)).sum()) for c in pal}; tot_ = max(1, sum(cnt.values()))
    pct = sorted([(c, 100.0 * n / tot_) for c, n in cnt.items() if n > 0], key=lambda q: -q[1]); del lcs
    pal = {c: v for c, v in pal.items() if c in dict(pct)}        # la leyenda solo lista las clases presentes
    # ---- color + relieve ----
    rgb = np.zeros((h2, w2, 3), np.float32)
    for c, col in pal.items(): rgb[cls == c] = col
    gy, gx = np.gradient(z * exageracion, cs)
    slope = np.arctan(np.hypot(gx, gy)); asp = np.arctan2(-gx, gy)
    hs = lambda az, alt: np.sin(np.radians(alt)) * np.cos(slope) + np.cos(np.radians(alt)) * np.sin(slope) * np.cos(np.radians(az) - asp)
    sh = 0.5 * hs(315, 38) + 0.25 * hs(270, 38) + 0.25 * hs(20, 45)
    flat = 0.5 * math.sin(math.radians(38)) + 0.25 * math.sin(math.radians(38)) + 0.25 * math.sin(math.radians(45))
    f = np.clip(1 + tinte_relieve * (sh - flat), 0.25, 1.45)
    f = f * (1 + 0.35 * np.clip((ndi.gaussian_filter(z, 12 / K * 2) - z) / 120.0, -0.5, 0.5))
    out = np.clip(rgb * f[..., None], 0, 255); del rgb, f, slope, asp, sh

    # ---- lienzo ----
    sup, inf = (1750 if pastel else 1150), 1500
    CW = int(max(w2 + 1300, 0.78 * (h2 + sup + inf))); CH_ = int(h2 + sup + inf)
    S = CW / 5000.0                                                    # escala de tipografías
    ox = (CW - w2) // 2 + int(80 * S); oy = sup
    big = np.zeros((CH_, CW), np.float32); big[oy:oy + h2, ox:ox + w2] = mask
    sombra = ndi.shift(ndi.gaussian_filter(big, 45 * S), (55 * S, -45 * S), order=1)
    can = np.full((CH_, CW, 3), 255, np.float32) * (1 - 0.42 * sombra[..., None]); del sombra
    tile = np.zeros((CH_, CW, 3), np.float32); tile[oy:oy + h2, ox:ox + w2] = out
    can = can * (1 - big[..., None]) + tile * big[..., None]; del tile, big
    img = Image.fromarray(np.clip(can, 0, 255).astype(np.uint8)); del can
    dr = ImageDraw.Draw(img); F = lambda n, s: _fuente(n, int(s * S))
    def centro(t, y, fo, fill=(10, 10, 10)): dr.text(((CW - dr.textlength(t, font=fo)) / 2, y * S), t, font=fo, fill=fill)
    centro(titulo or provincia, 250, F("Bold", 330)); centro(subtitulo or "Uso y Cobertura", 640, F("Regular", 105)); centro(str(anio), 780, F("Regular", 105))
    if pastel:
        _pastel(img, int(CW - 900 * S), int(1330 * S), int(380 * S), pct, pal, S, F)
        dr = ImageDraw.Draw(img)
    lx = int(330 * S); ly = int(CH_ - 1350 * S)
    dr.text((lx, ly), "Leyenda", font=F("Regular", 125), fill=(20, 20, 20)); dr.text((lx, ly + 190 * S), "Clases", font=F("Regular", 80), fill=(20, 20, 20))
    for k, c in enumerate(pal):
        y = ly + (310 + k * 98) * S
        dr.rectangle([lx, y, lx + 145 * S, y + 70 * S], fill=pal[c], outline=(225, 225, 225) if c in (8, 9) else None)
        dr.text((lx + 200 * S, y - 6 * S), NOMBRES[c], font=F("Regular", 78), fill=(20, 20, 20))
    if pastel:
        sil = Image.fromarray((mask * 255).astype(np.uint8)).resize((int(150 * S * w2 / max(w2, h2)) or 1, int(150 * S * h2 / max(w2, h2)) or 1), Image.LANCZOS)
        img.paste(Image.new("RGB", sil.size, (0, 0, 0)), (int(CW - 640 * S), int(CH_ - 470 * S)), sil)
        for k, c in enumerate(pal):
            r_, c_ = divmod(k, 4); dr.rectangle([CW - (380 - c_ * 62) * S, CH_ - (470 - r_ * 62) * S, CW - (322 - c_ * 62) * S, CH_ - (412 - r_ * 62) * S], fill=pal[c])
    cred = f"Fuente: Esri Land Cover {anio} (Sentinel-2, 10 m) y Copernicus GLO-30 | Límite: {fuente_lim}" + (f" | {autor}" if autor else "") + " | Blender+Claude"
    centro(cred, (CH_ / S) - 170, F("Regular", 62), fill=(30, 30, 30))
    img.convert("RGB").save(salida, quality=93)
    print("listo:", salida, img.size)
    if mostrar:
        try:
            from IPython.display import display; display(img.resize((CW // 5, CH_ // 5), Image.LANCZOS))
        except Exception: pass
    return salida


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("provincia"); ap.add_argument("-o", "--salida")
    ap.add_argument("--anio", type=int, default=2024); ap.add_argument("--dem"); ap.add_argument("--autor", default=None)
    ap.add_argument("--trabajo", default="trabajo_cobertura"); ap.add_argument("--quitar", type=int, nargs="*", default=[]); ap.add_argument("--limites"); ap.add_argument("--campo-limites"); ap.add_argument("--titulo"); ap.add_argument("--subtitulo"); a = ap.parse_args()
    generar(a.provincia, a.salida, a.trabajo, a.anio, a.dem, a.autor, mostrar=False, quitar_clases=tuple(a.quitar),
            limites=dict(archivo=a.limites, campo=a.campo_limites) if a.limites else None, titulo=a.titulo, subtitulo=a.subtitulo)
