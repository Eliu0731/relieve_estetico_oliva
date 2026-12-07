"""Mapa «Elevación y ríos» de una provincia (RD), inspirado en el diseño de Milos Popovic para la Península Ibérica:
relieve cobrizo con mucho detalle, red de ríos azul con grosor según el caudal, fondo crema, título arriba a la derecha y créditos centrados abajo.

    from mapa_rios import generar_mapa_rios
    lim = dict(archivo="provincias.gpkg", campo="TOPONIMIA")
    generar_mapa_rios("Ocoa", limites=lim)                    # relieve sombreado en Python
    generar_mapa_rios("Ocoa", limites=lim, blender=ruta)      # luz y sombras renderizadas en Blender (híbrido)

Los ríos se derivan del DEM (Copernicus GLO-30 a 10 m) por acumulación de flujo (pyflwdir): `umbral_km2` fija desde qué cuenca
aportante se dibuja un río (menor = más denso). Con `rios="mis_rios.gpkg"` se usan, en cambio, cauces propios (líneas, cualquier CRS; el grosor sigue el orden de Strahler del campo `campo_orden`, y `orden_min` filtra los de menor orden).
"""
import math, os, json, subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy import ndimage as ndi
import mapa_cobertura as mc
from mapa_poster import _fuente
from mapa_hipso import _preparar, _rampa, _correr_blender, _comando, _d_numpy

CREMA = (240, 237, 231)
RIO = (24, 100, 134)
NEGRO = (28, 28, 28)
RAMPA_TERRENO = [(0.00, (150, 182, 96)), (0.12, (178, 192, 108)), (0.28, (222, 208, 148)), (0.50, (214, 184, 118)), (0.72, (168, 128, 74)),
                 (0.90, (122, 86, 52)), (1.00, (150, 92, 76))]
RIO_TERRENO = (22, 30, 168)
RAMPA_COBRE = [(0.00, (240, 200, 152)), (0.20, (234, 180, 120)), (0.45, (222, 148, 86)), (0.70, (198, 110, 60)),
               (0.88, (166, 82, 46)), (1.00, (126, 58, 36))]


def _red_flujo(P, umbral_km2, res_flujo=30.0, k_pend=2500.0, s_min=0.022, max_relleno=4.0, min_celdas=10):
    """Segmentos de río (celda -> celda aguas abajo) con su área aportante, calculados a la resolución real del DEM (≈30 m; a 10 m el
    remuestreo crea llanos planos que generan líneas paralelas falsas). Devuelve (r0, c0, r1, c1 en celdas de la rejilla P, acc, T)."""
    import pyflwdir
    z = P["z0"]; h, w = z.shape; fg = max(1, int(round(res_flujo / P["cs"])))
    hh, ww = h // fg * fg, w // fg * fg
    zc = z[:hh, :ww].reshape(hh // fg, fg, ww // fg, fg).mean((1, 3)); h2c, w2c = zc.shape
    zc = ndi.gaussian_filter(zc, 0.7)
    dem = np.where(zc <= 0.5, -9999.0, zc).astype(np.float32)                         # el mar corta el flujo
    flw = pyflwdir.from_dem(dem, nodata=-9999.0, outlets="edge")
    import pyflwdir.dem as _D
    relleno = _D.fill_depressions(dem, outlets="edge", nodata=-9999.0)[0] - dem          # cuencas cerradas rellenadas = llanos artificiales (rayas paralelas falsas)
    relleno[dem < -9000] = 0
    acc = flw.upstream_area(unit="cell").astype(np.float64)
    T = max(umbral_km2 * 1e6 / ((P["cs"] * fg) ** 2), 6.0)
    am = np.asarray(Image.fromarray((P["alfa"][:hh, :ww] > 127).astype(np.uint8) * 255).resize((w2c, h2c), Image.BILINEAR)) > 40
    dentro = ndi.binary_dilation(am, iterations=2)
    gy, gx = np.gradient(zc, P["cs"] * fg); S = ndi.gaussian_filter(np.hypot(gx, gy), 1.0)           # pendiente (m/m)
    area_m2 = acc * (P["cs"] * fg) ** 2
    cauce = ((area_m2 * S ** 2 >= k_pend) & (S >= s_min)) | (acc >= 30 * T)                                              # nacimiento por área×pendiente² (Montgomery-Dietrich): sin ríos falsos en llanos
    sel = (acc >= T) & cauce & dentro & (dem > -9000) & (relleno < max_relleno)
    lab, nl = ndi.label(sel, structure=np.ones((3, 3)))                                  # fuera los tramos sueltos cortos
    tam = np.bincount(lab.ravel(), minlength=nl + 1); sel &= (tam[lab] >= min_celdas) | (lab == 0)
    idx = np.flatnonzero(sel.ravel())
    ds = flw.idxs_ds[idx]; ok = ds != idx; idx, ds = idx[ok], ds[ok]
    r0, c0 = np.divmod(idx, w2c); r1, c1 = np.divmod(ds, w2c)
    f = lambda v: (v + 0.5) * fg - 0.5                                                   # centro de la celda gruesa en coordenadas de la rejilla fina
    return f(r0), f(c0), f(r1), f(c1), acc.ravel()[idx], T


def _red_propia(P, ruta, campo_orden="strahler", orden_min=1):
    """Cauces propios (líneas, cualquier CRS; capa con orden de Strahler p. ej. de GRASS r.stream.extract) -> lista de (xs, ys en celdas, orden).
    Solo lee los tramos dentro del rectángulo de la provincia (filtro espacial), así que sirve un gpkg nacional de cientos de MB."""
    import pyogrio
    from shapely.geometry import box
    import geopandas as gpd
    info = pyogrio.read_info(ruta); crs = info["crs"]
    bb = (P["X0"], P["Y1"] - P["h2"] * P["cs"], P["X0"] + P["w2"] * P["cs"], P["Y1"])
    if crs and "32619" not in str(crs):
        bb = tuple(gpd.GeoSeries([box(*bb)], crs=32619).to_crs(crs).total_bounds)
    cols = [campo_orden] if campo_orden in list(info["fields"]) else []
    g = pyogrio.read_dataframe(ruta, bbox=bb, columns=cols)
    if crs and "32619" not in str(crs): g = g.to_crs(32619)
    ords = g[campo_orden].to_numpy() if cols else np.ones(len(g)); lin = []
    for geo, o in zip(g.geometry, ords):
        if o < orden_min or geo is None: continue
        for ln in (geo.geoms if hasattr(geo, "geoms") else [geo]):
            if ln.geom_type == "LineString":
                xy = np.asarray(ln.coords)[:, :2]; lin.append(((xy[:, 0] - P["X0"]) / P["cs"], (P["Y1"] - xy[:, 1]) / P["cs"], float(o)))
    return lin


def generar_mapa_rios(provincia, salida=None, trabajo="trabajo_rios", dem=None, limites=None, titulo=None, linea1=None, diseno="cobre",
                      elaboracion=None, inspirado="Milos Popovic", fuente_limites=None, orientacion="auto", lado_largo=6000,
                      exageracion=None, tinte_relieve=1.15, detalle=0.20, gamma_color=0.85, umbral_km2=0.3, k_pend=2500.0, rios=None, campo_orden='strahler', orden_min=1, recorte_borde_m=None, grosor_rios=1.0,
                      color_rio=None, fondo=None, blender=None, ancho_render=3600, muestras=24, gpu=False, azimut=315, elevacion=40,
                      sol=4.4, ambiente=0.8, exageracion_bl=None, reutilizar_render=False, mostrar=True):
    """Mapa 'Elevación y ríos'. diseno="cobre" (fondo crema, relieve cobrizo, título arriba a la derecha) o "terreno" (fondo blanco, verde→ocre→marrón,
    ríos azul marino con borde oscuro, sombra larga hacia el noroeste, título serif abajo a la derecha, formato cuadrado; inspirado en «Rivers and terrain: Iberia»). umbral_km2: cuenca mínima de un río (0.15 = denso; 2 = solo ríos principales). k_pend: más alto = menos ríos en terreno plano. grosor_rios: factor de ancho.
    blender: ruta al ejecutable para que Cycles dé la luz y las sombras (si no, sombreado en Python)."""
    T = diseno == "terreno"
    fondo = fondo or ((255, 255, 255) if T else CREMA); color_rio = color_rio or (RIO_TERRENO if T else RIO)
    linea1 = linea1 or ("Ríos y relieve" if T else "Elevación y ríos")
    if T and tinte_relieve == 1.15: tinte_relieve = 1.4
    if T and detalle == 0.20: detalle = 0.30
    P = _preparar(provincia, trabajo, dem, limites); slug = P["slug"]; salida = salida or f"rios_{slug}.jpg"
    elaboracion = elaboracion or ("Blender+Claude" if blender else "Claude")
    fuente_lim = fuente_limites or ("IGN (División Político-Administrativa 2023)" if limites else "OpenStreetMap")
    w2, h2, cs, X0, Y1, mk = P["w2"], P["h2"], P["cs"], P["X0"], P["Y1"], P["mk"]
    p99 = max(P["zhi"] - P["zlo"], 100.0)
    ex = exageracion or float(np.clip(2.5 * (1500 / p99) ** 0.5, 2.0, 6.0))
    base = _rampa(np.clip((P["z0"] - P["zlo"]) / max(P["zhi"] - P["zlo"], 1.0), 0, 1) ** gamma_color, RAMPA_TERRENO if T else RAMPA_COBRE)
    Am = P["alfa"] > 127
    d = _d_numpy(P, ex)
    if blender:                                                                        # luz y sombras de Cycles, calibradas al contraste del sombreado en Python
        carp = os.path.abspath(f"{trabajo}/{slug}_rios_bl"); exb = exageracion_bl or float(np.clip(3.0 * (1500 / p99) ** 0.6, 2.5, 9.0))
        prm, _ = _correr_blender(blender, carp, P, np.full((h2, w2, 3), 205.0), P["z0"], exb, ancho_render, muestras, gpu, azimut, elevacion, sol, ambiente,
                                 dict(suelo=False, marco=[1.0, 1.0], desplaza=0.0))
        out_png = prm["salida"]
        if not (reutilizar_render and os.path.exists(out_png)):
            if os.path.exists(out_png): os.remove(out_png)
            r = subprocess.run(_comando(f"{carp}/params.json", blender), capture_output=True, text=True)
            if r.returncode or not os.path.exists(out_png):
                print(r.stdout[-1500:], r.stderr[-2500:]); raise SystemExit("falló el render de Blender")
        Lm = np.asarray(Image.open(out_png).convert("L").resize((w2, h2), Image.LANCZOS), np.float32) / 255.0
        sl0 = np.degrees(np.arctan(np.hypot(*np.gradient(P["z0"], cs)))); plano = Am & (sl0 < 1.5)
        Lf = float(np.median(Lm[plano])) if plano.sum() > 500 else float(np.median(Lm[Am]))
        d_bl = Lm / max(Lf, 1e-3) - 1.0; d_bl = d_bl * float(d[Am].std() / max(d_bl[Am].std(), 1e-6)); d = np.clip(d_bl, -0.7, 0.6)
    zs = P["zs"]; det = np.clip((zs - ndi.gaussian_filter(zs, 8)) / 40.0, -1.5, 1.5)    # texture shading: crestas más claras, valles más oscuros
    d = d + detalle * det
    d = np.where(d < 0, d * 0.7, d)                                                      # sombras menos negras
    col = np.clip(base * np.clip(1 + tinte_relieve * d, 0.42 if T else 0.50, 1.35)[..., None], 0, 255).astype(np.uint8)
    src = Image.fromarray(col).convert("RGBA"); src.putalpha(mk.resize((w2, h2), Image.LANCZOS))

    # ---------- ríos ----------
    if rios:
        lineas = _red_propia(P, rios, campo_orden, orden_min); seg = None
        print(f"  ríos propios: {len(lineas)} tramos")
    else:
        r0, c0, r1, c1, acc, T = _red_flujo(P, umbral_km2, k_pend=k_pend); seg = (r0, c0, r1, c1, acc, T); lineas = None
        print(f"  ríos derivados del DEM: {len(r0)} segmentos (cuenca mínima {umbral_km2} km²)")

    # ---------- lienzo ----------
    horiz = (orientacion == "horizontal") or (orientacion == "auto" and w2 / h2 >= 1.0)
    CW, CH = (lado_largo, lado_largo) if T else ((lado_largo, int(lado_largo * 4 / 5)) if horiz else (int(lado_largo * 4 / 5), lado_largo))
    u = min(CW, CH) / 4000.0
    img = Image.new("RGB", (CW, CH), fondo); dr = ImageDraw.Draw(img)
    tit = (titulo or provincia).upper(); xr = CW - 130 * u
    cred = [f"Elaboración: {elaboracion}" + (f". Diseño inspirado en {inspirado} (milospopovic.net)" if inspirado else ""),
            f"Datos: Copernicus GLO-30 (elevación, 30 m); ríos {'del usuario' if rios else 'derivados del DEM por acumulación de flujo'}; límites: {fuente_lim}"]
    if T:
        f1 = _fuente("SerifRegular", 150 * u); f2 = _fuente("SerifBold", 250 * u)
        while dr.textlength(tit, font=f2) > CW * 0.42 and f2.size > 100 * u: f2 = _fuente("SerifBold", f2.size - 8)
        y2 = CH - 150 * u - f2.size * 1.05; y1 = y2 - 150 * u * 1.25
        w1, w2t = dr.textlength(linea1, font=f1), dr.textlength(tit, font=f2)
        rect_tit = (xr - max(w1, w2t) - 60 * u, y1 - 30 * u, xr + 60 * u, CH)
        fc = _fuente("SerifRegular", 42 * u); xl = 80 * u
        cw_ = max(dr.textlength(t, font=fc) for t in cred); cy0 = CH - 80 * u - len(cred) * 62 * u
        rect_cre = (0, cy0 - 30 * u, xl + cw_ + 60 * u, CH)
    else:
        f1 = _fuente("Regular", 150 * u); f2 = _fuente("Medium", 200 * u)
        while dr.textlength(tit, font=f2) > CW * 0.62 and f2.size > 90 * u: f2 = _fuente("Medium", f2.size - 8)
        y1 = 90 * u; y2 = y1 + 150 * u * 1.15
        w1, w2t = dr.textlength(linea1, font=f1), dr.textlength(tit, font=f2)
        rect_tit = (xr - max(w1, w2t) - 60 * u, y1 - 30 * u, xr + 60 * u, y2 + 200 * u * 1.2)
        fc = _fuente("Regular", 40 * u)
        cw_ = max(dr.textlength(t, font=fc) for t in cred); cy0 = CH - 70 * u - 2 * 58 * u
        rect_cre = (CW / 2 - cw_ / 2 - 60 * u, cy0 - 30 * u, CW / 2 + cw_ / 2 + 60 * u, CH)
    mg = 90 * u; bx0, by0, bx1, by1 = int(mg), int(mg + (0.06 * CH if T else 0)), int(CW - mg), int(CH - mg)
    mask_small = np.asarray(src.getchannel("A"), np.float32) / 255; pad = 40 * u; zonas = (rect_tit, rect_cre)
    base_sc = min((bx1 - bx0) / w2, (by1 - by0) / h2); sc_ok = None
    for s_ in np.arange(1.0, 0.40, -0.02):
        sc = base_sc * s_; fw, fh_ = int(w2 * sc), int(h2 * sc)
        cand = [(ox, oy) for oy in np.linspace(by0, by1 - fh_, 9) for ox in np.linspace(bx0, bx1 - fw, 9)]
        cx0, cy0_ = (bx0 + bx1 - fw) / 2, (by0 + by1 - fh_) / 2; cand.sort(key=lambda p: (p[0] - cx0) ** 2 + (p[1] - cy0_) ** 2)
        for ox, oy in cand:
            ox, oy = int(ox), int(oy); hit = False
            for (a, b, c, d_) in zonas:
                a, b, c, d_ = a - pad, b - pad, c + pad, d_ + pad
                i0, i1 = int(max(0, (a - ox) / sc)), int(min(w2, (c - ox) / sc)); j0, j1 = int(max(0, (b - oy) / sc)), int(min(h2, (d_ - oy) / sc))
                if i1 > i0 and j1 > j0 and (mask_small[j0:j1, i0:i1] > 0.5).any(): hit = True; break
            if not hit: sc_ok = sc; pos = (ox, oy); break
        if sc_ok: break
    sc = sc_ok or base_sc * 0.5; fw, fh_ = int(w2 * sc), int(h2 * sc)
    ox, oy = pos if sc_ok else (int((bx0 + bx1 - fw) / 2), int((by0 + by1 - fh_) / 2))
    rr = src.resize((fw, fh_), Image.LANCZOS if sc < 1 else Image.BICUBIC)

    # sombra suave alrededor del territorio
    if T:                                                                              # sombra larga hacia el noroeste
        som = Image.new("L", (CW, CH), 0); som.paste(rr.getchannel("A").point(lambda v: int(v * 0.9)), (ox - int(0.02 * CW), oy - int(0.05 * CH)))
        som = som.filter(ImageFilter.GaussianBlur(0.016 * CW)); col_som = (96, 96, 108); op = 0.45
    else:
        som = Image.new("L", (CW, CH), 0); som.paste(rr.getchannel("A").point(lambda v: int(v * 0.8)), (ox + int(10 * u), oy + int(26 * u)))
        som = som.filter(ImageFilter.GaussianBlur(26 * u)); col_som = (70, 58, 50); op = 0.55
    img.paste(Image.new("RGB", (CW, CH), col_som), (0, 0), som.point(lambda v: int(v * op)))
    img.paste(rr.convert("RGB"), (ox, oy), rr.getchannel("A"))

    # ---------- dibujar ríos (sobre una capa con supersampleo) ----------
    SS = 2 if fw * fh_ * 4 < 90e6 else 1
    capa = Image.new("L", (fw * SS, fh_ * SS), 0); dl = ImageDraw.Draw(capa); k = sc * SS
    if seg is not None:
        r0, c0, r1, c1, acc, T = seg
        orden = np.argsort(acc); r0, c0, r1, c1, acc = r0[orden], c0[orden], r1[orden], c1[orden], acc[orden]
        amax = float(acc.max()); tt = np.log(acc / T) / max(math.log(amax / T), 1e-6)
        anchos = ((1.6 + 10.5 * np.clip(tt, 0, 1) ** 1.5) if T else (2.4 + 15.0 * np.clip(tt, 0, 1) ** 1.6)) * u * grosor_rios * SS
        for a, b, c_, d_, wd in zip(r0, c0, r1, c1, anchos):
            x0_, y0_, x1_, y1_ = (b + 0.5) * k, (a + 0.5) * k, (d_ + 0.5) * k, (c_ + 0.5) * k
            dl.line([x0_, y0_, x1_, y1_], fill=255, width=max(1, int(round(wd))))
            if wd > 6 * SS: dl.ellipse([x0_ - wd / 2, y0_ - wd / 2, x0_ + wd / 2, y0_ + wd / 2], fill=255)
    else:
        omax = max([o for _, _, o in lineas] + [2.0]); omin = min([o for _, _, o in lineas] + [1.0])
        for xs_, ys_, o in sorted(lineas, key=lambda t: t[2]):                         # primero los de menor orden: los principales quedan encima
            tt = (o - omin) / max(omax - omin, 1.0)
            wd = ((1.6 + 10.5 * tt ** 1.5) if T else (2.4 + 15.0 * tt ** 1.6)) * u * grosor_rios * SS
            pts = [(x * k, y * k) for x, y in zip(xs_, ys_)]
            if len(pts) > 1: dl.line(pts, fill=255, width=max(1, int(round(wd))), joint="curve")
    capa = capa.resize((fw, fh_), Image.LANCZOS) if SS > 1 else capa
    dentro = rr.getchannel("A").point(lambda v: 255 if v > 8 else 0)
    rb = recorte_borde_m if recorte_borde_m is not None else (120.0 if rios else 0.0)    # redes extraídas de un DEM recortado traen un falso "río" pegado al límite
    if rb > 0:
        kpx = max(1, int(round(rb / P["cs"] * sc))) * 2 + 1; dentro = dentro.filter(ImageFilter.MinFilter(kpx))
    from PIL import ImageChops
    capa = ImageChops.multiply(capa, dentro)
    if T:                                                                              # borde oscuro fino alrededor de los ríos
        k_h = max(3, int(round(2.2 * u)) // 2 * 2 + 1); halo = capa.filter(ImageFilter.MaxFilter(k_h))
        img.paste(Image.new("RGB", (fw, fh_), (8, 10, 64)), (ox, oy), halo)
    img.paste(Image.new("RGB", (fw, fh_), color_rio), (ox, oy), capa)

    # ---------- textos ----------
    dr = ImageDraw.Draw(img)
    if T:
        dr.text((xr, y1), linea1, font=f1, fill=(10, 10, 10), anchor="ra"); dr.text((xr, y2), tit, font=f2, fill=(0, 0, 0), anchor="ra")
        for i, t in enumerate(cred): dr.text((xl, cy0 + i * 62 * u), t, font=fc, fill=(20, 20, 20), anchor="la")
    else:
        dr.text((xr, y1), linea1, font=f1, fill=NEGRO, anchor="ra"); dr.text((xr, y2), tit, font=f2, fill=NEGRO, anchor="ra")
        for i, t in enumerate(cred): dr.text((CW / 2, cy0 + i * 58 * u), t, font=fc, fill=NEGRO, anchor="ma")
    img.save(salida, quality=94, dpi=(200, 200)); print("listo:", salida, img.size)
    if mostrar:
        try:
            from IPython.display import display; v = img.copy(); v.thumbnail((1100, 1100)); display(v)
        except Exception: pass
    return salida


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("provincia"); ap.add_argument("-o", "--salida"); ap.add_argument("--ign", action="store_true")
    ap.add_argument("--blender"); ap.add_argument("--umbral", type=float, default=0.3); ap.add_argument("--diseno", default="cobre", choices=["cobre", "terreno"])
    a = ap.parse_args(); lim = dict(archivo="provincias.gpkg", campo="TOPONIMIA") if a.ign else None
    generar_mapa_rios(a.provincia, a.salida, limites=lim, blender=a.blender, umbral_km2=a.umbral, diseno=a.diseno, mostrar=False)
