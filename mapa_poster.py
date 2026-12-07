"""Mapa-póster de uso y cobertura del suelo por provincia (RD): relieve sombreado + cobertura Esri sobre fondo crema,
título a la izquierda, leyenda con % del territorio, barra de escala y créditos.  Usa los datos de mapa_cobertura.py.

    from mapa_poster import generar_poster
    generar_poster("La Vega", limites=dict(archivo="provincias.gpkg", campo="TOPONIMIA"))
"""
import math, os
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi
import mapa_cobertura as mc

CREMA = (245, 240, 228)
TINTA = (38, 34, 30)
GRIS = (120, 113, 103)
# paleta apagada, para que combine con el relieve (código Esri -> color)
PAL_POSTER = {1: (62, 120, 178), 2: (60, 112, 70), 4: (150, 200, 200), 5: (232, 166, 45), 7: (190, 85, 70),
              8: (170, 150, 105), 9: (226, 233, 236), 11: (200, 170, 108)}
AQUI = os.path.dirname(os.path.abspath(__file__))


def _fuente(peso, tam):
    arch = {"Light": "FiraSans-Light.ttf", "Regular": "FiraSans-Regular.ttf", "Medium": "FiraSans-Medium.ttf",
            "SerifRegular": "LiberationSerif-Regular.ttf", "SerifBold": "LiberationSerif-Bold.ttf"}[peso]
    for c in (os.path.join(AQUI, "fuentes", arch), f"/usr/share/fonts/truetype/google-fonts/ofl/firasans/{arch}", f"/usr/share/fonts/truetype/liberation/{arch}",
              "DejaVuSerif-Bold.ttf" if peso == "SerifBold" else "DejaVuSerif.ttf" if peso.startswith("Serif") else "DejaVuSans.ttf"):
        try: return ImageFont.truetype(c, max(8, int(tam)))
        except Exception: pass
    return ImageFont.load_default()


def _texto(dr, xy, t, fo, fill, tracking=0.0, anchor_right=False):
    """Texto con espaciado entre letras (tracking en fracción del tamaño). Devuelve el ancho."""
    tr = tracking * fo.size; w = sum(dr.textlength(ch, font=fo) + tr for ch in t) - tr
    x, y = xy
    if anchor_right: x -= w
    for ch in t:
        dr.text((x, y), ch, font=fo, fill=fill); x += dr.textlength(ch, font=fo) + tr
    return w


def _pct_txt(p): return "<0.1%" if p < 0.1 else (f"{p:.1f}%")


def _escala_nice(m_por_px, ancho_obj_px):
    """Longitud 'redonda' en km cercana a ancho_obj_px."""
    km = m_por_px * ancho_obj_px / 1000.0
    for v in (1, 2, 5, 10, 15, 20, 25, 30, 40, 50, 100):
        if v >= km * 0.8: return v
    return 100


def generar_poster(provincia, salida=None, trabajo="trabajo_cobertura", anio=2024, dem=None, tinte_relieve=1.35, exageracion=2.0,
                   quitar_clases=(), limites=None, titulo=None, subtitulo="Uso y Cobertura", fuente_limites=None, orientacion="auto",
                   lado_largo=6000, elaboracion=None, mostrar=True,
                   blender=None, muestras=40, gpu=False, ancho_render=3600, azimut=315, elevacion=26, exageracion_bl=None, sol=4.2, ambiente=0.75,
                   forge3d=False, reutilizar_render=False, exageracion_f3d=2.0, sol_f3d=8.0, ambiente_f3d=3.5, elevacion_f3d=40, gamma_f3d=2.2):
    """blender: ruta al ejecutable (p. ej. el que devuelve mapa_blender.instalar_blender()) -> el relieve se renderiza con Blender/Cycles en vista cenital;
    sin él se usa un sombreado de relieve en Python. muestras/ancho_render/gpu/azimut/elevacion/exageracion_bl solo afectan al render Blender.
    forge3d=True: el relieve se renderiza con la biblioteca forge3d (pip install forge3d; path tracing en GPU vía wgpu, o por CPU si no hay GPU);
    ancho_render controla los píxeles del render. Los parámetros *_f3d ajustan exageración, sol, luz ambiente, elevación del sol y gamma del color.
    orientacion: 'auto' (según la forma de la provincia), 'horizontal' o 'vertical'. lado_largo: px del lado mayor (6000 = 3:2 a 200 dpi, 30 cm)."""
    mc.FUENTE_LIMITES = limites
    elaboracion = elaboracion or ("Blender+Claude" if blender else ("forge3d+Claude" if forge3d else "Claude"))
    fuente_lim = fuente_limites or ("IGN (División Político-Administrativa 2023)" if limites else "OpenStreetMap")
    slug = mc._slug(provincia); salida = salida or f"poster_{slug}_cobertura.jpg"
    D = mc.cargar_datos(provincia, trabajo, anio, dem, quitar_clases)
    lc, z, X0, Y1, W, H, RES, K, polys, tr = (D[k] for k in ("lc", "z", "X0", "Y1", "W", "H", "RES", "K", "polys", "tr"))
    pal = {c: PAL_POSTER[c] for c in D["pal"]}
    h2, w2 = H // K, W // K
    best = np.zeros((h2, w2), np.float32); cls = np.full((h2, w2), 11, np.uint8)
    for c, wt in mc.PESOS.items():
        cnt = (lc == c).reshape(h2, K, w2, K).sum((1, 3)).astype(np.float32) * wt
        m = cnt > best; best[m] = cnt[m]; cls[m] = c
    lcs = lc[::K, ::K].copy(); del lc
    z = z.reshape(h2, K, w2, K).mean((1, 3)); cs = float(RES * K)
    z0 = ndi.gaussian_filter(z, 1.0); z = ndi.gaussian_filter(z, 1.0 if K > 1 else 2.0)
    # máscara de la provincia (a la resolución de la rejilla)
    SS = 2; mk = Image.new("L", (w2 * SS, h2 * SS), 0); d = ImageDraw.Draw(mk)
    px = lambda ring: [((x - X0) / cs * SS, (Y1 - y) / cs * SS) for x, y in (tr.transform(p[0], p[1]) for p in ring)]
    for pl in polys:
        d.polygon(px(pl[0]), fill=255)
        for hole in pl[1:]: d.polygon(px(hole), fill=0)
    cnt = {c: int(((lcs == c) & (np.asarray(mk.resize((w2, h2), Image.NEAREST)) > 127)).sum()) for c in pal}
    tot = max(1, sum(cnt.values()))
    pct = sorted([(c, 100.0 * n / tot) for c, n in cnt.items() if n > 0], key=lambda q: -q[1]); del lcs
    pal = {c: v for c, v in pal.items() if c in dict(pct)}
    src_rgba = None
    if blender:
        import json, subprocess, mapa_blender as mb
        carp = os.path.abspath(f"{trabajo}/{slug}_poster_bl"); os.makedirs(carp, exist_ok=True)
        alfa = np.asarray(mk.resize((w2, h2), Image.LANCZOS))
        rgb = np.zeros((h2, w2, 3), np.uint8)
        for c, col in pal.items(): rgb[cls == c] = col
        Image.fromarray(np.dstack([rgb, alfa]), "RGBA").save(f"{carp}/color.png"); del rgb
        dentro = z0[alfa > 127]
        p99 = float(np.percentile(dentro, 99) - np.percentile(dentro, 1)) if dentro.size else 300.0
        zmin = float(np.percentile(dentro, 0.5)) if dentro.size else 0.0
        np.save(f"{carp}/height.npy", z0.astype(np.float32)); json.dump({"w": w2, "h": h2, "cs": cs}, open(f"{carp}/meta.json", "w"))
        ex = exageracion_bl if exageracion_bl else float(np.clip(3.0 * (1500 / max(p99, 100)) ** 0.6, 3.0, 9.0))
        paso = max(1, math.ceil(math.sqrt(w2 * h2 / 3.5e6)))
        print(f"relieve útil {p99:.0f} m -> exageración ×{ex:.1f}; malla cada {cs*paso:.0f} m; render {ancho_render} px, {muestras} muestras")
        out_png = f"{carp}/render.png"
        json.dump(dict(carpeta=carp, salida=out_png, ancho=ancho_render, muestras=muestras, paso=paso, azimut=azimut, elevacion=elevacion,
                       exageracion=ex, sol=sol, ambiente=ambiente, gpu=gpu, zmin=zmin, suelo=False, marco=[1.0, 1.0], desplaza=0.0), open(f"{carp}/params.json", "w"))
        if os.path.exists(out_png) and not reutilizar_render: os.remove(out_png)
        r = subprocess.CompletedProcess([], 0, "", "") if (reutilizar_render and os.path.exists(out_png)) else subprocess.run(mb._comando_blender(f"{carp}/params.json", blender), capture_output=True, text=True)
        if r.returncode or not os.path.exists(out_png):
            print(r.stdout[-1500:], r.stderr[-2500:]); raise SystemExit("falló el render de Blender")
        print("render listo"); src_rgba = Image.open(out_png).convert("RGBA")
    elif forge3d:
        import time, tempfile
        os.environ.setdefault("XDG_RUNTIME_DIR", tempfile.gettempdir())
        import forge3d as f3d
        try: print("adaptador:", f3d.device_probe().get("name"), "| por software" if f3d.device_probe().get("software_fallback") else "| GPU")
        except Exception as e: print("adaptador: no se pudo consultar", e)
        f_ = 2 if max(w2, h2) > 2500 else 1
        zz = z0[::f_, ::f_].astype(np.float32); cl = cls[::f_, ::f_]
        mf = np.asarray(mk.resize((w2, h2), Image.LANCZOS))[::f_, ::f_] > 127
        zz = np.where(mf, zz, float(zz[mf].min()) if mf.any() else 0.0).astype(np.float32)
        col = np.zeros(zz.shape + (3,), np.float32)
        for c, cc in pal.items(): col[cl == c] = cc
        col = np.power(col / 255.0, gamma_f3d)
        alb = np.dstack([col, np.ones(zz.shape, np.float32)]).astype(np.float32); del col
        Hh, Ww = zz.shape; csf = cs * f_; RW = int(min(ancho_render, Ww)); RH = int(round(RW * Hh / Ww)); ps = csf * Ww / RW
        cam = dict(origin=(0.0, float(zz.max()) * exageracion_f3d + max(Ww, Hh) * csf, 0.0), look_at=(0.0, 0.0, 0.0), up=(0.0, 0.0, -1.0),
                   model="orthographic", half_height=RH * ps * 0.5)
        print(f"forge3d: malla {Ww}x{Hh} a {csf:.0f} m, render {RW}x{RH} px")
        t0 = time.time(); r = None
        tile_ = 512
        for umbral in (0.08, 0.08, 0.08, 0.2, 0.5):
            try:
                r = f3d.render_terrain_poster(zz, RW, RH, cam, albedo_map=alb, spacing=(csf, csf), exaggeration=exageracion_f3d,
                                              sun_azimuth_deg=azimut, sun_elevation_deg=elevacion_f3d, sun_intensity=sol_f3d, env_intensity=ambiente_f3d,
                                              spp=2, max_frames=128, min_frames=32, variance_threshold=umbral, tile=tile_)
                break
            except RuntimeError as e:
                if "memory budget" in str(e) and tile_ > 128: tile_ //= 2; print(f"  límite de memoria de forge3d: tile {tile_}"); continue
                if "converge" not in str(e): raise
                print(f"  sin convergencia con umbral {umbral}; se relaja")
        if r is None: raise SystemExit("forge3d no convergió")
        print(f"render forge3d listo en {time.time() - t0:.0f} s")
        src_rgba = Image.fromarray(np.asarray(r["rgba"])[..., :3].copy()).convert("RGBA"); src_rgba.putalpha(mk.resize((RW, RH), Image.LANCZOS)); del alb
    else:
        # color + relieve
        rgb = np.zeros((h2, w2, 3), np.float32)
        for c, col in pal.items(): rgb[cls == c] = col
        gy, gx = np.gradient(z * exageracion, cs); slope = np.arctan(np.hypot(gx, gy)); asp = np.arctan2(-gx, gy)
        hs = lambda az, alt: np.sin(np.radians(alt)) * np.cos(slope) + np.cos(np.radians(alt)) * np.sin(slope) * np.cos(np.radians(az) - asp)
        sh = 0.5 * hs(315, 38) + 0.25 * hs(270, 38) + 0.25 * hs(20, 45)
        flat = 0.5 * math.sin(math.radians(38)) + 0.25 * math.sin(math.radians(38)) + 0.25 * math.sin(math.radians(45))
        f = np.clip(1 + tinte_relieve * (sh - flat), 0.42, 1.38)
        f = f * (1 + 0.35 * np.clip((ndi.gaussian_filter(z, 12 / K * 2) - z) / 120.0, -0.5, 0.5))
        out = np.clip(rgb * f[..., None], 0, 255).astype(np.uint8); del rgb, f, slope, asp, sh

    # ---------- lienzo ----------
    horiz = (orientacion == "horizontal") or (orientacion == "auto" and w2 / h2 >= 1.0)
    CW, CH = (lado_largo, int(lado_largo * 2 / 3)) if horiz else (int(lado_largo * 2 / 3), lado_largo)
    u = min(CW, CH) / 4000.0
    img = Image.new("RGB", (CW, CH), CREMA); dr = ImageDraw.Draw(img)
    m = int(230 * u)
    # título
    ft = _fuente("Light", 330 * u); wt_ = _texto(dr, (m, 150 * u), (titulo or provincia).upper(), ft, TINTA, tracking=0.06)
    while m + wt_ > CW - m and ft.size > 120 * u:                                        # nombres largos: reducir
        ft = _fuente("Light", ft.size - 10); wt_ = sum(dr.textlength(ch, font=ft) + 0.06 * ft.size for ch in (titulo or provincia).upper())
    dr.rectangle([0, 0, CW, int(560 * u)], fill=CREMA)
    _texto(dr, (m, 150 * u), (titulo or provincia).upper(), ft, TINTA, tracking=0.06)
    fs = _fuente("Regular", 84 * u); y_sub = 150 * u + ft.size * 1.22
    ws_ = _texto(dr, (m + 8 * u, y_sub), f"{subtitulo} {anio}".upper(), fs, GRIS, tracking=0.16)
    top = int(y_sub + 84 * u * 1.4 + 90 * u)

    # bloques inferiores (leyenda a la derecha; escala y créditos a la izquierda)
    n = len(pal); fl = _fuente("Regular", 70 * u); fh = _fuente("Regular", 58 * u); fc = _fuente("Regular", 52 * u)
    fila = 118 * u; lw = 1150 * u; lh = 130 * u + n * fila
    rect_leg = (CW - m - lw, CH - m - lh, CW - m, CH - m); pad = 90 * u
    nl_extra = elaboracion.count("\n")
    cw_, ch_ = 1900 * u, (520 + 66 * nl_extra) * u
    rect_cred = (m, CH - m - ch_, m + cw_, CH - m)

    # colocar el mapa evitando esos bloques
    mm_ = int(110 * u); bx0, by0, bx1, by1 = mm_, mm_, CW - mm_, CH - mm_
    rect_tit = (0, 0, m + max(wt_, ws_) + 120 * u, top)
    base = min((bx1 - bx0) / w2, (by1 - by0) / h2)
    mask_small = np.asarray((src_rgba.getchannel("A") if src_rgba else mk).resize((w2, h2), Image.LANCZOS), np.float32) / 255
    sc_ok = None; zonas = ((rect_leg[0] - pad, rect_leg[1] - pad, rect_leg[2], rect_leg[3]), (rect_cred[0], rect_cred[1] - pad, rect_cred[2] + pad, rect_cred[3]), rect_tit)
    for s_ in np.arange(1.0, 0.45, -0.02):
        sc = base * s_; fw, fh_ = int(w2 * sc), int(h2 * sc)
        cand = [(ox, oy) for oy in np.linspace(by0, by1 - fh_, 9) for ox in np.linspace(bx0, bx1 - fw, 9)]
        cx0, cy0 = (bx0 + bx1 - fw) / 2, (by0 + by1 - fh_) / 2
        cand.sort(key=lambda p: (p[0] - cx0) ** 2 + (p[1] - cy0) ** 2)                      # prefiere lo más centrado
        for ox, oy in cand:
            ox, oy = int(ox), int(oy); hit = False
            for (a, b, c, d_) in zonas:
                i0, i1 = int(max(0, (a - ox) / sc)), int(min(w2, (c - ox) / sc)); j0, j1 = int(max(0, (b - oy) / sc)), int(min(h2, (d_ - oy) / sc))
                if i1 > i0 and j1 > j0 and (mask_small[j0:j1, i0:i1] > 0.5).any(): hit = True; break
            if not hit: sc_ok = sc; pos = (ox, oy); break
        if sc_ok: break
    sc = sc_ok or base * 0.55
    fw, fh_ = int(w2 * sc), int(h2 * sc)
    ox, oy = pos if sc_ok else (int((bx0 + bx1 - fw) / 2), int((by0 + by1 - fh_) / 2))
    res = Image.LANCZOS if sc < 1 else Image.BICUBIC
    if src_rgba:
        rr = src_rgba.resize((fw, fh_), res); img.paste(rr.convert("RGB"), (ox, oy), rr.getchannel("A"))
    else:
        img.paste(Image.fromarray(out).resize((fw, fh_), res), (ox, oy), mk.resize((fw, fh_), Image.LANCZOS))
    dr = ImageDraw.Draw(img)

    # leyenda
    x0 = rect_leg[0]; y0 = rect_leg[1]
    _texto(dr, (x0, y0), "PORCENTAJE DEL TERRITORIO", fh, GRIS, tracking=0.14)
    for k, (c, p) in enumerate(pct):
        y = y0 + 130 * u + k * fila; r = 36 * u
        dr.ellipse([x0, y + 8 * u, x0 + 2 * r, y + 8 * u + 2 * r], fill=pal[c], outline=(210, 204, 190) if c == 9 else None)
        nom = mc.NOMBRES[c]; wn = dr.textlength(nom, font=fl)
        dr.text((x0 + 2 * r + 30 * u, y), nom, font=fl, fill=TINTA); dr.text((x0 + 2 * r + 30 * u + wn + 22 * u, y), _pct_txt(p), font=fl, fill=GRIS)

    # barra de escala (4 tramos) + créditos
    m_px = cs / sc                                                    # metros por píxel del lienzo
    km = _escala_nice(m_px, 0.20 * (fw if horiz else fw) if fw > 0 else 800 * u)
    ancho = km * 1000 / m_px; xs0 = m; ys0 = rect_cred[1]; hb = 20 * u
    for i in range(4):
        dr.rectangle([xs0 + i * ancho / 4, ys0, xs0 + (i + 1) * ancho / 4, ys0 + hb], fill=TINTA if i % 2 == 0 else CREMA, outline=TINTA, width=max(1, int(3 * u)))
    for i, t in ((0, "0"), (2, f"{km / 2:g}"), (4, f"{km:g} km")):
        dr.text((xs0 + i * ancho / 4 - (0 if i == 0 else dr.textlength(t, font=fc) / 2 if i < 4 else dr.textlength("0", font=fc) / 2), ys0 + hb + 14 * u), t, font=fc, fill=TINTA)
    filas = [("COBERTURA", f"Esri | Impact Observatory, Sentinel-2 10 m, {anio}"), ("RELIEVE", "Copernicus GLO-30 (DEM 30 m)"),
             ("LÍMITES", fuente_lim), ("ELABORACIÓN", elaboracion)]
    yy = ys0 + hb + 120 * u; fcc = _fuente("Regular", 44 * u)
    for a, b in filas:
        _texto(dr, (m, yy), a, fcc, GRIS, tracking=0.10)
        for ln in str(b).split("\n"): dr.text((m + 400 * u, yy), ln, font=fcc, fill=TINTA); yy += 66 * u
    img.save(salida, quality=94, dpi=(200, 200))
    print("listo:", salida, img.size)
    if mostrar:
        try:
            from IPython.display import display; display(img.resize((img.width // 4, img.height // 4)))
        except Exception: pass
    return salida


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("provincia"); ap.add_argument("-o", "--salida"); ap.add_argument("--anio", type=int, default=2024)
    ap.add_argument("--trabajo", default="trabajo_cobertura"); ap.add_argument("--ign", action="store_true", help="usar provincias.gpkg (IGN)"); ap.add_argument("--blender"); ap.add_argument("--forge3d", action="store_true"); ap.add_argument("--muestras", type=int, default=40); ap.add_argument("--ancho-render", type=int, default=3600)
    a = ap.parse_args()
    generar_poster(a.provincia, a.salida, a.trabajo, a.anio, limites=dict(archivo="provincias.gpkg", campo="TOPONIMIA") if a.ign else None, mostrar=False, blender=a.blender, muestras=a.muestras, ancho_render=a.ancho_render, forge3d=a.forge3d)
