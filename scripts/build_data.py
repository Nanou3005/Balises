#!/usr/bin/env python3
"""Construit la base de randonnées de Balises à partir d'un extrait OpenStreetMap.

Usage : python build_data.py routes.osm.pbf surfaces.osm.pbf dossier_sortie

Le fichier d'entrée est un extrait filtré (voir .github/workflows/data.yml) contenant :
- les relations route=hiking|foot|walking|bicycle|mtb|horse et leurs chemins,
- les forêts, plans d'eau, parcs nationaux et réserves naturelles (surfaces),
- les rivières et le trait de côte (lignes), les villages et sommets (points).

Sortie (servie par GitHub Pages) :
- c/{ix}_{iy}.json : randos par case de 0,25° (morceaux de tracé dans la case + infos)
- r/{id}.json      : fiche complète d'une rando (tous les morceaux de tracé + étiquettes)
- meta.json        : date de construction et nombre de randos
"""
import json, math, os, sys, time
from array import array
from collections import defaultdict

import numpy as np
import osmium
import shapely
from shapely import wkb as swkb

MODES = {"hiking": "pied", "foot": "pied", "walking": "pied",
         "bicycle": "velo", "mtb": "vtt", "horse": "cheval"}
CELL = 0.25          # taille des cases en degrés
SIMPLIFY = 0.00012   # environ 10 m
SAMPLE_M = 250       # un point d'échantillon tous les 250 m
KEEP_TAGS = ["name", "name:fr", "ref", "network", "operator", "from", "to", "description",
             "description:fr", "website", "osmc:symbol", "dog", "distance", "roundtrip", "colour"]
ENV_BITS = {"foret": 1, "lac": 2, "riviere": 4, "montagne": 8, "mer": 16, "village": 32}
Q = 100000  # coordonnées entières au 1e-5 degré


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def hav(lon1, lat1, lon2, lat2):
    lon1, lat1, lon2, lat2 = map(np.radians, (lon1, lat1, lon2, lat2))
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371000 * np.arcsin(np.sqrt(h))


def line_len(c):
    if len(c) < 2:
        return 0.0
    return float(hav(c[:-1, 0], c[:-1, 1], c[1:, 0], c[1:, 1]).sum())


def enc(c):
    """[[lon,lat],...] -> liste plate d'entiers en différences (compacte)."""
    q = np.round(np.asarray(c) * Q).astype(np.int64)
    d = np.vstack([q[:1], np.diff(q, axis=0)])
    return d.ravel().tolist()


# ---------- passe 1 : relations de randonnée ----------
class RelPass(osmium.SimpleHandler):
    def __init__(self):
        super().__init__()
        self.routes = {}
        self.need = set()

    def relation(self, r):
        t = r.tags
        if t.get("type") != "route" or t.get("route") not in MODES:
            return
        ways = [m.ref for m in r.members if m.type == "w"]
        if not ways:
            return
        tags = {k: t.get(k) for k in KEEP_TAGS if t.get(k)}
        self.routes[r.id] = {"mode": MODES[t.get("route")], "tags": tags, "ways": ways}
        self.need.update(ways)


# ---------- passe 2 : géométrie des chemins + lignes et points de contexte ----------
class WayPass(osmium.SimpleHandler):
    def __init__(self, need):
        super().__init__()
        self.need = need
        self.coords = {}
        self.rivers = []
        self.coast = []
        self.places = array("d")
        self.peaks = array("d")

    def node(self, n):
        t = n.tags
        if not n.location.valid():
            return
        if t.get("place") in ("village", "hamlet", "town"):
            self.places.extend((n.location.lon, n.location.lat))
        elif t.get("natural") == "peak":
            self.peaks.extend((n.location.lon, n.location.lat))

    def way(self, w):
        t = w.tags
        is_route = w.id in self.need
        is_river = t.get("waterway") == "river"
        is_coast = t.get("natural") == "coastline"
        if not (is_route or is_river or is_coast):
            return
        try:
            c = np.array([(n.location.lon, n.location.lat) for n in w.nodes if n.location.valid()], dtype=np.float64)
        except osmium.InvalidLocationError:
            return
        if len(c) < 2:
            return
        if is_route:
            self.coords[w.id] = c
        if is_river:
            self.rivers.append(c[::4] if len(c) > 8 else c)
        if is_coast:
            self.coast.append(c[::4] if len(c) > 8 else c)


def chain(ways):
    """Remet les morceaux bout à bout (approximatif) pour trouver départ et boucle."""
    if not ways:
        return None
    left = [w for w in ways]
    out = [left.pop(0)]
    start, end = out[0][0], out[0][-1]
    while left:
        best, bd, how = 0, 1e18, 0
        for i, w in enumerate(left):
            for d, m in ((np.sum((end - w[0]) ** 2), 0), (np.sum((end - w[-1]) ** 2), 1),
                         (np.sum((start - w[-1]) ** 2), 2), (np.sum((start - w[0]) ** 2), 3)):
                if d < bd:
                    bd, best, how = d, i, m
        w = left.pop(best)
        if how == 0:
            end = w[-1]
        elif how == 1:
            end = w[0]
        elif how == 2:
            start = w[0]
        else:
            start = w[-1]
    return start, end


def samples(ways):
    pts = []
    for c in ways:
        seg = hav(c[:-1, 0], c[:-1, 1], c[1:, 0], c[1:, 1])
        acc = 0.0
        pts.append(c[0])
        for i, s in enumerate(seg):
            acc += s
            if acc >= SAMPLE_M:
                pts.append(c[i + 1])
                acc = 0.0
    pts = np.array(pts)
    if len(pts) > 400:
        pts = pts[np.linspace(0, len(pts) - 1, 400).astype(int)]
    return pts


# ---------- passe 3 : surfaces (forêts, lacs, parcs) en flux ----------
class AreaPass(osmium.SimpleHandler):
    def __init__(self, tree, owner, nroutes):
        super().__init__()
        self.tree, self.owner = tree, owner
        self.forest_hits = np.zeros(len(owner), dtype=bool)
        self.lake = np.zeros(nroutes, dtype=bool)
        self.park = np.zeros(nroutes, dtype=bool)
        self.reserve = np.zeros(nroutes, dtype=bool)
        self.fab = osmium.geom.WKBFactory()
        self.n = 0

    def area(self, a):
        t = a.tags
        kind = None
        if t.get("landuse") == "forest" or t.get("natural") == "wood":
            kind = "foret"
        elif t.get("natural") == "water" and t.get("water") in (None, "lake", "reservoir", "lagoon", "pond", "basin") and t.get("water") != "river":
            kind = "lac"
        elif t.get("boundary") == "national_park" or (t.get("boundary") == "protected_area" and t.get("protect_class") == "2"):
            kind = "parc"
        elif t.get("leisure") == "nature_reserve":
            kind = "reserve"
        if not kind:
            return
        try:
            g = swkb.loads(self.fab.create_multipolygon(a), hex=True)
        except Exception:
            return
        self.n += 1
        if self.n % 200000 == 0:
            log("  surfaces traitées :", self.n)
        if kind == "lac":
            idx = self.tree.query(g, predicate="dwithin", distance=0.003)
            self.lake[self.owner[idx]] = True
            return
        idx = self.tree.query(g, predicate="intersects")
        if kind == "foret":
            self.forest_hits[idx] = True
        elif kind == "parc":
            self.park[self.owner[idx]] = True
        else:
            self.reserve[self.owner[idx]] = True


def main(src, areas, outdir):
    log("passe 1 : relations")
    rp = RelPass()
    rp.apply_file(src)
    log("  randos :", len(rp.routes))

    log("passe 2 : chemins")
    wp = WayPass(rp.need)
    wp.apply_file(src, locations=True, idx="sparse_mem_array")
    log("  chemins :", len(wp.coords), "rivières :", len(wp.rivers), "côtes :", len(wp.coast))

    ids, R = [], []
    pts_all, owner = [], []
    for rid, r in rp.routes.items():
        ways = [(wid, wp.coords[wid]) for wid in r["ways"] if wid in wp.coords]
        if not ways:
            continue
        km = sum(line_len(c) for _, c in ways) / 1000
        if km < 0.3:
            continue
        cs = [c for _, c in ways]
        if len(cs) <= 300:
            s, e = chain(cs)
        else:
            s, e = cs[0][0], cs[-1][-1]
        t = r["tags"]
        loop = t.get("roundtrip") == "yes" or (t.get("roundtrip") != "no" and hav(s[0], s[1], e[0], e[1]) < 400)
        sp = samples(cs)
        i = len(R)
        pts_all.append(sp)
        owner.extend([i] * len(sp))
        allc = np.vstack(cs)
        R.append({"id": rid, "mode": r["mode"], "tags": t, "km": round(km, 2), "loop": bool(loop),
                  "start": [round(float(s[0]), 5), round(float(s[1]), 5)],
                  "bbox": [round(float(v), 5) for v in (allc[:, 0].min(), allc[:, 1].min(), allc[:, 0].max(), allc[:, 1].max())],
                  "ways": ways, "nsamp": len(sp), "env": 0, "dog": None})
    log("  randos retenues :", len(R))

    P = np.vstack(pts_all)
    owner = np.array(owner)
    points = shapely.points(P)
    tree = shapely.STRtree(points)
    nR = len(R)

    def near_lines(lines, dist):
        hit = np.zeros(nR, dtype=bool)
        if not lines:
            return hit
        geoms = shapely.linestrings(lines) if False else [shapely.LineString(l) for l in lines]
        a, b = tree.query(geoms, predicate="dwithin", distance=dist)
        hit[owner[b]] = True
        return hit

    def near_points(flat, dist):
        hit = np.zeros(nR, dtype=bool)
        if len(flat) < 2:
            return hit
        xy = np.frombuffer(flat, dtype=np.float64).reshape(-1, 2)
        a, b = tree.query(shapely.points(xy), predicate="dwithin", distance=dist)
        hit[owner[b]] = True
        return hit

    log("contexte : rivières, côtes, villages, sommets")
    river = near_lines(wp.rivers, 0.0015)
    coast = near_lines(wp.coast, 0.006)
    village = near_points(wp.places, 0.003)
    peak = near_points(wp.peaks, 0.004)

    log("passe 3 : forêts, lacs, parcs, réserves")
    ap = AreaPass(tree, owner, nR)
    ap.apply_file(areas, locations=True, idx="sparse_mem_array")
    forest_frac = np.bincount(owner, weights=ap.forest_hits.astype(float), minlength=nR) / np.maximum(1, np.bincount(owner, minlength=nR))

    for i, r in enumerate(R):
        e = 0
        if forest_frac[i] >= 0.2: e |= ENV_BITS["foret"]
        if ap.lake[i]: e |= ENV_BITS["lac"]
        if river[i]: e |= ENV_BITS["riviere"]
        if peak[i]: e |= ENV_BITS["montagne"]
        if coast[i]: e |= ENV_BITS["mer"]
        if village[i]: e |= ENV_BITS["village"]
        r["env"] = e
        d = r["tags"].get("dog")
        r["dog"] = "non" if d == "no" else "laisse" if d == "leashed" else "ok" if d in ("yes", "unleashed") else \
            "parc" if ap.park[i] else "reserve" if ap.reserve[i] else "inconnu"

    log("écriture des fichiers")
    os.makedirs(os.path.join(outdir, "c"), exist_ok=True)
    os.makedirs(os.path.join(outdir, "r"), exist_ok=True)
    cells = defaultdict(dict)
    for r in R:
        simp = []
        for wid, c in r["ways"]:
            ls = shapely.simplify(shapely.LineString(c), SIMPLIFY)
            sc = np.asarray(ls.coords)
            if len(sc) < 2:
                sc = c[[0, -1]]
            simp.append((wid, sc))
        t = r["tags"]
        meta = {"i": r["id"], "m": r["mode"], "n": t.get("name") or t.get("name:fr") or t.get("ref") or "",
                "k": r["km"], "l": 1 if r["loop"] else 0, "d": r["dog"], "e": r["env"], "s": r["start"], "b": r["bbox"]}
        for key in ("ref", "network"):
            if t.get(key): meta[key[0:3]] = t[key]
        with open(os.path.join(outdir, "r", f"{r['id']}.json"), "w") as f:
            json.dump(dict(meta, t=t, w=[[wid, enc(sc)] for wid, sc in simp]), f, separators=(",", ":"), ensure_ascii=False)
        for wid, sc in simp:
            ix0, iy0 = int(math.floor((sc[:, 0].min() + 180) / CELL)), int(math.floor((sc[:, 1].min() + 90) / CELL))
            ix1, iy1 = int(math.floor((sc[:, 0].max() + 180) / CELL)), int(math.floor((sc[:, 1].max() + 90) / CELL))
            for ix in range(ix0, ix1 + 1):
                for iy in range(iy0, iy1 + 1):
                    ent = cells[(ix, iy)].setdefault(r["id"], dict(meta, w=[]))
                    ent["w"].append([wid, enc(sc)])
    for (ix, iy), d in cells.items():
        with open(os.path.join(outdir, "c", f"{ix}_{iy}.json"), "w") as f:
            json.dump(list(d.values()), f, separators=(",", ":"), ensure_ascii=False)
    with open(os.path.join(outdir, "meta.json"), "w") as f:
        json.dump({"built": time.strftime("%Y-%m-%d"), "routes": len(R), "cells": len(cells), "cell": CELL, "q": Q}, f)
    log("terminé :", len(R), "randos,", len(cells), "cases")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
