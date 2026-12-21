/* AIUQ Monitor — outputs & maps module: shaded field + contours, time player, point time series.
   Loaded before app.js; uses its helpers ($, css, esc, api, baseLayout, PCFG, onClick, fmtDate, …) at runtime. */
"use strict";

const VAR_INFO = {
  // AIUQ-st short names (conf/AIUQ-st/v100: variables.yml and outputs.yml)
  t: { name: "Temperature", tr: "k2c", cmap: "Azure–Coral", zero: true },
  z: { name: "Geopotential", tr: "z2dam", cmap: "Sky" },
  u: { name: "Zonal wind", cmap: "Azure–Coral", sym: true },
  v: { name: "Meridional wind", cmap: "Azure–Coral", sym: true },
  w: { name: "Vertical velocity", cmap: "Azure–Coral", sym: true },
  q: { name: "Specific humidity", tr: "kg2g", cmap: "Sky" },
  r: { name: "Relative humidity", cmap: "Sky" },
  clwc: { name: "Cloud liquid water", tr: "kg2g", cmap: "Sky" },
  ciwc: { name: "Cloud ice water", tr: "kg2g", cmap: "Sky" },
  t2m: { name: "2 m temperature", tr: "k2c", cmap: "Azure–Coral", zero: true },
  d2m: { name: "2 m dew point", tr: "k2c", cmap: "Azure–Coral", zero: true },
  skt: { name: "Skin temperature", tr: "k2c", cmap: "Azure–Coral", zero: true },
  sst: { name: "Sea surface temperature", tr: "k2c", cmap: "Azure–Coral", zero: true },
  stl1: { name: "Soil temperature (layer 1)", tr: "k2c", cmap: "Azure–Coral", zero: true },
  stl2: { name: "Soil temperature (layer 2)", tr: "k2c", cmap: "Azure–Coral", zero: true },
  sot: { name: "Soil temperature", tr: "k2c", cmap: "Azure–Coral", zero: true },
  u10: { name: "10 m zonal wind", cmap: "Azure–Coral", sym: true },
  v10: { name: "10 m meridional wind", cmap: "Azure–Coral", sym: true },
  u100: { name: "100 m zonal wind", cmap: "Azure–Coral", sym: true },
  v100: { name: "100 m meridional wind", cmap: "Azure–Coral", sym: true },
  i10fg: { name: "10 m wind gust", cmap: "Sky" },
  msl: { name: "Sea-level pressure", tr: "pa2hpa", cmap: "Sky" },
  sp: { name: "Surface pressure", tr: "pa2hpa", cmap: "Sky" },
  tcw: { name: "Total column water", cmap: "Sky" },
  tcwv: { name: "Water vapour", cmap: "Sky" },
  tcc: { name: "Total cloud cover", tr: "frac2pct", cmap: "Sky" },
  lcc: { name: "Low cloud cover", tr: "frac2pct", cmap: "Sky" },
  mcc: { name: "Medium cloud cover", tr: "frac2pct", cmap: "Sky" },
  hcc: { name: "High cloud cover", tr: "frac2pct", cmap: "Sky" },
  blh: { name: "Boundary layer height", cmap: "Sky" },
  tp: { name: "Precipitation", tr: "m2mm", cmap: "Sky" },
  cp: { name: "Convective precipitation", tr: "m2mm", cmap: "Sky" },
  sf: { name: "Snowfall (water equivalent)", tr: "m2mm", cmap: "Sky" },
  ro: { name: "Runoff", tr: "m2mm", cmap: "Sky" },
  avg_tprate: { name: "Precipitation rate", tr: "rate2mmh", cmap: "Sky" },
  avg_tsrwe: { name: "Snowfall rate (water equivalent)", tr: "rate2mmh", cmap: "Sky" },
  avg_ie: { name: "Evaporation rate (negative upwards)", tr: "rate2mmh", cmap: "Azure–Coral", sym: true },
  ssrd: { name: "Surface solar radiation (downwards)", cmap: "Sky" },
  strd: { name: "Surface thermal radiation (downwards)", cmap: "Sky" },
  avg_sdswrf: { name: "Surface solar radiation flux (downwards)", cmap: "Sky" },
  avg_sduvrf: { name: "Surface UV radiation flux (downwards)", cmap: "Sky" },
  avg_tnlwrf: { name: "Top net thermal radiation flux", cmap: "Sky" },
  swvl1: { name: "Soil moisture (layer 1)", cmap: "Sky" },
  swvl2: { name: "Soil moisture (layer 2)", cmap: "Sky" },
  sd: { name: "Snow depth (water equivalent)", tr: "m2mm", cmap: "Sky" },
  fscov: { name: "Snow cover", tr: "frac2pct", cmap: "Sky" },
  ci: { name: "Sea-ice cover", tr: "frac2pct", cmap: "Sky" },
  swh: { name: "Significant wave height", cmap: "Sky" },
  mwp: { name: "Mean wave period", cmap: "Sky" },
  mwd: { name: "Mean wave direction", cmap: "Spectral" },
  cdww: { name: "Wave drag coefficient", cmap: "Sky" },
  h1012: { name: "Wave height, periods 10-12 s", cmap: "Sky" },
  h1214: { name: "Wave height, periods 12-14 s", cmap: "Sky" },
  h1417: { name: "Wave height, periods 14-17 s", cmap: "Sky" },
  h1721: { name: "Wave height, periods 17-21 s", cmap: "Sky" },
  h2125: { name: "Wave height, periods 21-25 s", cmap: "Sky" },
  h2530: { name: "Wave height, periods 25-30 s", cmap: "Sky" },
  // model names found in older outputs
  "2t": { name: "2 m temperature", tr: "k2c", cmap: "Azure–Coral", zero: true },
  "10u": { name: "10 m zonal wind", cmap: "Azure–Coral", sym: true },
  "10v": { name: "10 m meridional wind", cmap: "Azure–Coral", sym: true },
};
const varName = (v) => VAR_INFO[v]?.name || v;

const TRANSFORMS = {
  none: { label: "As stored", f: (x) => x, units: (u) => u },
  k2c: { label: "°C (from K)", f: (x) => x - 273.15, units: () => "°C" },
  z2dam: { label: "dam (height, from m²/s²)", f: (x) => x / 98.0665, units: () => "dam" },
  z2m: { label: "m (height, from m²/s²)", f: (x) => x / 9.80665, units: () => "m" },
  pa2hpa: { label: "hPa (from Pa)", f: (x) => x / 100, units: () => "hPa" },
  m2mm: { label: "mm (from m)", f: (x) => x * 1000, units: () => "mm" },
  kg2g: { label: "g/kg (from kg/kg)", f: (x) => x * 1000, units: () => "g/kg" },
  frac2pct: { label: "% (from 0-1)", f: (x) => x * 100, units: () => "%" },
  rate2mmh: { label: "mm/h (from kg m⁻² s⁻¹)", f: (x) => x * 3600, units: () => "mm/h" },
};

const CMAPS = {
  // AIUQ brand scales (docs/brand/README.md): azure to coral for signed quantities, sky for magnitudes
  "Azure–Coral": ["#1668e3", "#1e9bff", "#a9d9ff", "#ffffff", "#ffc2b8", "#ff6b57", "#c23a28"],
  Sky: ["#f2f9ff", "#c5e6ff", "#8fcfff", "#4fb2ff", "#1e9bff", "#1668e3", "#14213d"],
  Temperature: ["#313695", "#4575b4", "#74add1", "#abd9e9", "#e0f3f8", "#ffffbf", "#fee090", "#fdae61", "#f46d43", "#d73027", "#a50026"],
  "Blue–Red": ["#053061", "#2166ac", "#4393c3", "#92c5de", "#d1e5f0", "#f7f7f7", "#fddbc7", "#f4a582", "#d6604d", "#b2182b", "#67001f"],
  Viridis: ["#440154", "#482878", "#3e4989", "#31688e", "#26828e", "#1f9e89", "#35b779", "#6ece58", "#b5de2b", "#fde725"],
  Plasma: ["#0d0887", "#46039f", "#7201a8", "#9c179e", "#bd3786", "#d8576b", "#ed7953", "#fb9f3a", "#fdca26", "#f0f921"],
  Turbo: ["#30123b", "#4662d7", "#36aaf9", "#1ae4b6", "#72fe5e", "#c8ef34", "#faba39", "#f66b19", "#ca2a04", "#7a0403"],
  Cividis: ["#00224e", "#123570", "#3b496c", "#575d6d", "#707173", "#8a8779", "#a69d75", "#c4b56c", "#e4cf5b", "#fee838"],
  Ocean: ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"],
  Sunset: ["#ffffcc", "#ffeda0", "#fed976", "#feb24c", "#fd8d3c", "#fc4e2a", "#e31a1c", "#bd0026", "#800026"],
  Rain: ["#ffffd9", "#edf8b1", "#c7e9b4", "#7fcdbb", "#41b6c4", "#1d91c0", "#225ea8", "#253494", "#081d58"],
  Spectral: ["#5e4fa2", "#3288bd", "#66c2a5", "#abdda4", "#e6f598", "#ffffbf", "#fee08b", "#fdae61", "#f46d43", "#d53e4f", "#9e0142"],
  Greys: ["#ffffff", "#d9d9d9", "#bdbdbd", "#969696", "#737373", "#525252", "#252525", "#000000"],
};
const cscale = (name, rev) => {
  let st = CMAPS[name] || CMAPS.Sky;
  if (rev) st = [...st].reverse();
  return st.map((c, i) => [i / (st.length - 1), c]);
};
// Maps are drawn as bands (docs/brand/README.md): 11 for the scales with a neutral middle, 9 for the others.
const DIVERGING = new Set(["Azure–Coral", "Temperature", "Blue–Red", "Spectral"]);
const INK = "#14213d";  // coastlines, contours and marks on a map: the fills do not change with the theme
const nBands = (name) => (DIVERGING.has(name) ? 11 : 9);
const hex2rgb = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
function colorAt(st, u) {  // colour of a list of stops at u in 0..1
  const x = Math.max(0, Math.min(1, u)) * (st.length - 1), i = Math.min(st.length - 2, Math.floor(x)), f = x - i;
  const a = hex2rgb(st[i]), b = hex2rgb(st[i + 1]);
  return `rgb(${a.map((q, k) => Math.round(q + (b[k] - q) * f)).join(",")})`;
}
// Colours of the bands between lo and hi. With `zero`, a diverging scale keeps its middle colour on 0:
// the cold half covers the values below zero and the warm half those above, whatever the range.
function bandColors(name, rev, lo, hi, zero) {
  let st = CMAPS[name] || CMAPS.Sky;
  if (rev) st = [...st].reverse();
  const n = nBands(name), step = (hi - lo) / n;
  const pin = zero && DIVERGING.has(name) && isFinite(step) && step > 0;
  const L = Math.min(lo + step / 2, -1e-12), H = Math.max(hi - step / 2, 1e-12);
  return Array.from({ length: n }, (_, k) => {
    if (!pin) return colorAt(st, k / (n - 1));
    const v = lo + (k + 0.5) * step;
    return colorAt(st, Math.abs(v) < step * 1e-6 ? 0.5 : v < 0 ? 0.5 * (1 - v / L) : 0.5 * (1 + v / H));
  });
}
const grad = (name, rev) => {
  const c = bandColors(name, rev, 0, 1, false), n = c.length;
  return `linear-gradient(90deg, ${c.map((q, i) => `${q} ${((i / n) * 100).toFixed(2)}% ${(((i + 1) / n) * 100).toFixed(2)}%`).join(", ")})`;
};

// The base map under the field, in both themes: the field is drawn over it with some transparency.
const BASE = { land: "#f7f8fa", sea: "#d3dfee", mid: [229, 236, 244] };
const rgbOf = (c) => (c[0] === "#" ? hex2rgb(c) : c.match(/[\d.]+/g).map(Number));
// How a field colour looks over the base map (a = opacity): used for the colour bar, so it matches the map.
function soft(c, a) {
  const v = rgbOf(c), q = a * (v[3] ?? 1);
  return `rgb(${v.slice(0, 3).map((x, i) => Math.round(BASE.mid[i] + (x - BASE.mid[i]) * q)).join(",")})`;
}
// Fields that are mostly "nothing": where they are zero the base map shows through, as on a radar map.
const CLEAR = new Set(["tp", "cp", "sf", "ro", "avg_tprate", "avg_tsrwe", "clwc", "ciwc", "sd", "fscov", "ci"]);
// Continuous colour scale between lo and hi; `zero` keeps the middle colour of a diverging scale on 0.
function smoothScale(name, rev, lo, hi, zero, clear) {
  let st = CMAPS[name] || CMAPS.Sky;
  if (rev) st = [...st].reverse();
  const n = 40, pin = zero && DIVERGING.has(name) && hi > lo;
  return Array.from({ length: n + 1 }, (_, k) => {
    const f = k / n, v = lo + f * (hi - lo);
    if (clear) {  // square root: light rain stays visible next to a few extreme cells
      const u = Math.sqrt(f), c = rgbOf(colorAt(st, 0.3 + 0.7 * u));
      return [f, `rgba(${c.join(",")},${Math.min(1, u / 0.22).toFixed(3)})`];
    }
    return [f, colorAt(st, !pin ? f : v < 0 ? 0.5 * (1 - v / Math.min(lo, -1e-12)) : 0.5 * (1 + v / Math.max(hi, 1e-12)))];
  });
}

// Places that carry the value of the field on the map, most important first: the ones that would overlap are left out.
const CITIES = [["London", 51.5, -0.1], ["New York", 40.7, -74], ["Tokyo", 35.7, 139.7], ["São Paulo", -23.5, -46.6], ["Cairo", 30, 31.2], ["Delhi", 28.6, 77.2],
  ["Sydney", -33.9, 151.2], ["Cape Town", -33.9, 18.4], ["Los Angeles", 34.1, -118.2], ["Moscow", 55.8, 37.6], ["Rome", 41.9, 12.5], ["Nairobi", -1.3, 36.8], ["Lagos", 6.5, 3.4],
  ["Mexico City", 19.4, -99.1], ["Singapore", 1.35, 103.8], ["Lima", -12, -77], ["Anchorage", 61.2, -149.9], ["Reykjavik", 64.1, -21.9], ["Yakutsk", 62, 129.7], ["Perth", -31.9, 115.9],
  ["Madrid", 40.4, -3.7], ["Paris", 48.9, 2.35], ["Berlin", 52.5, 13.4], ["Athens", 38, 23.7], ["Stockholm", 59.3, 18.1], ["Warsaw", 52.2, 21], ["Istanbul", 41, 29], ["Lisbon", 38.7, -9.1],
  ["Kyiv", 50.5, 30.5], ["Oslo", 59.9, 10.8], ["Helsinki", 60.2, 24.9], ["Dublin", 53.3, -6.3], ["Vienna", 48.2, 16.4], ["Bucharest", 44.4, 26.1], ["Algiers", 36.8, 3.1], ["Tunis", 36.8, 10.2], ["Tripoli", 32.9, 13.2],
  ["Turin", 45.07, 7.69], ["Milan", 45.5, 9.2], ["Naples", 40.85, 14.3], ["Palermo", 38.1, 13.4], ["Cagliari", 39.2, 9.1], ["Bari", 41.1, 16.9], ["Venice", 45.4, 12.3], ["Florence", 43.8, 11.3], ["Bologna", 44.5, 11.3], ["Genoa", 44.4, 8.9],
  ["Ancona", 43.6, 13.5], ["Reggio Calabria", 38.1, 15.7], ["Marseille", 43.3, 5.4], ["Barcelona", 41.4, 2.2], ["Zagreb", 45.8, 16], ["Belgrade", 44.8, 20.5]];
function gridPick(lon, lat) {  // nearest grid point of a place, or null outside the grid
  const dx = lon[1] - lon[0], dy = lat[1] - lat[0], n = lon.length, wrap = Math.abs(n * dx) >= 359.5;
  return (lo, la) => {
    let j = Math.round((lo - lon[0]) / dx); const i = Math.round((la - lat[0]) / dy);
    if (wrap) j = ((j % n) + n) % n;
    return i < 0 || j < 0 || i >= lat.length || j >= n ? null : [i, j];
  };
}
// Highs and lows of a pressure or height field: extremes within about `r` degrees that stand out from the surroundings.
function highsLows(z, lon, lat, r) {
  const dx = Math.abs(lon[1] - lon[0]), dy = Math.abs(lat[1] - lat[0]), n = lon.length, wrap = n * dx >= 359.5, out = [];
  const ri = Math.max(1, Math.round(r / dy)), step = Math.max(1, Math.floor(ri / 6));
  for (let i = ri; i < lat.length - ri; i++) {
    const cosl = Math.cos((lat[i] * Math.PI) / 180);
    if (Math.abs(lat[i]) > 78) continue;
    const rj = Math.max(1, Math.round(r / dx / Math.max(0.3, cosl)));
    for (let j = 0; j < n; j++) {
      const v = z[i][j];
      if (v == null) continue;
      let hi = true, lo = true, sum = 0, cnt = 0;
      const at = (a, b) => { let q = b; if (wrap) q = ((b % n) + n) % n; else if (b < 0 || b >= n) return null; return z[a][q]; };
      for (const [a, b] of [[1, 0], [-1, 0], [0, 1], [0, -1], [1, 1], [-1, -1], [1, -1], [-1, 1]]) { const q = at(i + a, j + b); if (q != null) { if (q > v) hi = false; if (q < v) lo = false; } }
      if (hi === lo) continue;  // a slope, or flat
      for (let a = -ri; a <= ri && (hi || lo); a += step) for (let b = -rj; b <= rj; b += step) {
        const q = at(i + a, j + b); if (q == null || (!a && !b)) continue;
        if (q > v) hi = false; if (q < v) lo = false; sum += q; cnt++;
      }
      if ((hi || lo) && cnt) out.push({ kind: hi ? "H" : "L", lon: lon[j], lat: lat[i], v, depth: Math.abs(v - sum / cnt) });
    }
  }
  return out.sort((a, b) => b.depth - a.depth);
}

// ---- projections. Robinson in "degrees": x = X(lat)·lon, y = 91.29·Y(lat), from the table every 5° of latitude.
const ROB_X = [1, 0.9986, 0.9954, 0.99, 0.9822, 0.973, 0.96, 0.9427, 0.9216, 0.8962, 0.8679, 0.835, 0.7986, 0.7597, 0.7186, 0.6732, 0.6213, 0.5722, 0.5322];
const ROB_Y = [0, 0.062, 0.124, 0.186, 0.248, 0.31, 0.372, 0.434, 0.4958, 0.5571, 0.6176, 0.6769, 0.7346, 0.7903, 0.8435, 0.8936, 0.9394, 0.9761, 1];
const ROB_RY = 91.29;
const robTab = (tab, alat) => { const q = Math.min(89.999999, alat) / 5, i = Math.floor(q); return tab[i] + (tab[i + 1] - tab[i]) * (q - i); };
const robLat = (y) => {  // latitude (absolute value) of a projected y, clamped to the pole
  const t = Math.min(1, Math.abs(y) / ROB_RY);
  let i = 0; while (i < 17 && ROB_Y[i + 1] < t) i++;
  return 5 * (i + (t - ROB_Y[i]) / (ROB_Y[i + 1] - ROB_Y[i]));
};
const PROJ = {
  plate: { fwd: (lon, lat) => [lon, lat], inv: (x, y) => [x, y], inside: () => true },
  robinson: {
    fwd: (lon, lat) => { const a = Math.abs(lat); return [robTab(ROB_X, a) * lon, Math.sign(lat) * ROB_RY * robTab(ROB_Y, a)]; },
    inv: (x, y) => { const a = robLat(y); return [Math.max(-180, Math.min(180, x / robTab(ROB_X, a))), Math.sign(y) * a]; },
    inside: (x, y) => Math.abs(y) <= ROB_RY && Math.abs(x) <= 180 * robTab(ROB_X, robLat(y)),
  },
};
const projOf = () => PROJ[S.preview.st.map.proj] || PROJ.plate;
// a lon/lat box as a closed line in projected coordinates, and its bounding box there
function projRing(pr, [a0, a1, b0, b1]) {
  const xs = [], ys = [], add = (lon, lat) => { const [x, y] = pr.fwd(lon, lat); xs.push(x); ys.push(y); };
  const n = 48;
  for (let i = 0; i <= n; i++) add(a0 + ((a1 - a0) * i) / n, b0);
  for (let i = 0; i <= n; i++) add(a1, b0 + ((b1 - b0) * i) / n);
  for (let i = 0; i <= n; i++) add(a1 - ((a1 - a0) * i) / n, b1);
  for (let i = 0; i <= n; i++) add(a0, b1 - ((b1 - b0) * i) / n);
  return { x: xs, y: ys };
}
function projBox(pr, box) { const r = projRing(pr, box); return [Math.min(...r.x), Math.max(...r.x), Math.min(...r.y), Math.max(...r.y)]; }
// the lon/lat box that covers a rectangle of the projected map
function lonLatBox(pr, x0, x1, y0, y1) {
  let a0 = 180, a1 = -180, b0 = 90, b1 = -90;
  for (let i = 0; i <= 8; i++) for (let j = 0; j <= 8; j++) {
    const [lon, lat] = pr.inv(x0 + ((x1 - x0) * i) / 8, y0 + ((y1 - y0) * j) / 8);
    a0 = Math.min(a0, lon); a1 = Math.max(a1, lon); b0 = Math.min(b0, lat); b1 = Math.max(b1, lat);
  }
  const cl = (q, lim) => Math.round(Math.max(-lim, Math.min(lim, q)) * 10) / 10;
  return [cl(a0, 180), cl(a1, 180), cl(b0, 90), cl(b1, 90)];
}
// A regular grid in projected coordinates over a region, with what is needed to bring a lon/lat field onto it.
// Plotly draws bands and contours only on straight grids, so the field is resampled and the projection is ours.
const PGRIDS = {};
function projGrid(name, region, lon, lat, fine) {
  const key = [fine ? "px" : "", name, region, lon.length, lat.length, lon[0], lat[0], lon[1], lat[1]].join("|");
  if (PGRIDS[key]) return PGRIDS[key];
  const pr = PROJ[name];
  let [X0, X1, Y0, Y1] = projBox(pr, REGIONS[region] || REGIONS.Global);
  const px = (X1 - X0) * 0.25, py = (Y1 - Y0) * 0.25;  // some room to pan around the region
  X0 = Math.max(-180, X0 - px); X1 = Math.min(180, X1 + px); Y0 = Math.max(-ROB_RY, Y0 - py); Y1 = Math.min(ROB_RY, Y1 + py);
  const nx = fine ? 960 : 480, ny = Math.max(2, Math.min(nx, Math.round((nx * (Y1 - Y0)) / (X1 - X0))));
  const x = Array.from({ length: nx }, (_, j) => X0 + ((X1 - X0) * j) / (nx - 1));
  const y = Array.from({ length: ny }, (_, i) => Y0 + ((Y1 - Y0) * i) / (ny - 1));
  const nlon = lon.length, nlat = lat.length, dlon = lon[1] - lon[0], dlat = lat[1] - lat[0];
  const wrap = Math.abs(nlon * dlon) >= 359.5;
  const n = nx * ny, I = new Int32Array(n).fill(-1), J = new Int32Array(n), wi = new Float32Array(n), wj = new Float32Array(n);
  const text = [], tol = (3 * (X1 - X0)) / (nx - 1);
  for (let i = 0; i < ny; i++) {
    const row = new Array(nx).fill("");
    for (let j = 0; j < nx; j++) {
      if (Math.abs(x[j]) - tol > 180 * robTab(ROB_X, robLat(y[i]))) continue;  // a little beyond the edge: the mask cuts it clean
      const [lo, la] = pr.inv(x[j], y[i]);
      let fi = (la - lat[0]) / dlat, fj = (lo - lon[0]) / dlon;
      if (wrap) fj = ((fj % nlon) + nlon) % nlon;
      else if (fj < -0.5 || fj > nlon - 0.5) continue; else fj = Math.max(0, Math.min(nlon - 1, fj));
      if (fi < -0.5 || fi > nlat - 0.5) continue;
      fi = Math.max(0, Math.min(nlat - 1, fi));
      const k = i * nx + j, i0 = Math.min(nlat - 1, Math.floor(fi)), j0 = Math.min(nlon - 1, Math.floor(fj));
      I[k] = i0; J[k] = j0; wi[k] = fi - i0; wj[k] = fj - j0;
      if (pr.inside(x[j], y[i])) row[j] = `${fmtLat(la)}, ${fmtLon(lo)}`;
    }
    text.push(row);
  }
  const resample = (z) => {
    const out = [];
    for (let i = 0; i < ny; i++) {
      const row = new Array(nx);
      for (let j = 0; j < nx; j++) {
        const k = i * nx + j, i0 = I[k];
        if (i0 < 0) { row[j] = null; continue; }
        if (fine) { row[j] = z[wi[k] < 0.5 ? i0 : Math.min(nlat - 1, i0 + 1)][wj[k] < 0.5 ? J[k] : wrap ? (J[k] + 1) % nlon : Math.min(nlon - 1, J[k] + 1)]; continue; }  // the grid cells as they are
        const j0 = J[k], i1 = Math.min(nlat - 1, i0 + 1), j1 = wrap ? (j0 + 1) % nlon : Math.min(nlon - 1, j0 + 1);
        const a = z[i0][j0], b = z[i0][j1], c = z[i1][j0], e = z[i1][j1];
        if (a == null || b == null || c == null || e == null) { row[j] = null; continue; }
        const u = wj[k], v = wi[k];
        row[j] = (a * (1 - u) + b * u) * (1 - v) + (c * (1 - u) + e * u) * v;
      }
      out.push(row);
    }
    return out;
  };
  const keys = Object.keys(PGRIDS); if (keys.length > 6) delete PGRIDS[keys[0]];
  return (PGRIDS[key] = { x, y, text, resample });
}

const REGIONS = {
  Global: [-180, 180, -90, 90], Europe: [-25, 45, 33, 72], "North Atlantic": [-80, 20, 20, 75],
  Mediterranean: [-10, 40, 29, 48], Italy: [5, 20, 36, 48], "Northern Hemisphere": [-180, 180, 0, 90],
  Tropics: [-180, 180, -30, 30], "Southern Hemisphere": [-180, 180, -90, 0],
};
const LINE_COLORS = [["auto", "Ink"], ["#ffffff", "White"], ["#1668e3", "Blue"], ["#ff6b57", "Coral"], ["#ffc233", "Sunflower"]];
const COAST_COLORS = [["auto", "Ink"], ["#ffffff", "White"], ["#8793a8", "Grey"]];

const STYLE_KEY = "aiuq-mapstyle-v5";  // v5: weather-bulletin look (base map, smooth field, borders, city values)
const STYLE_DEFAULT = {
  vars: {},  // per variable: { cmap, rev, zmin, zmax, tr, sym }
  cont: { mode: "count", n: 12, step: "", from: "", to: "", color: "auto", width: 1.1, labels: true, dashNeg: true, smooth: true, tr: {} },
  map: { region: "Global", coast: true, coastColor: "auto", borders: true, cities: true, centres: true, grid: false, shade: "smooth", lock: true, proj: "robinson", alpha: 0.8 },
  seriesMode: "members",
};
function loadStyle() {
  const st = JSON.parse(JSON.stringify(STYLE_DEFAULT));
  try {
    const saved = JSON.parse(localStorage.getItem(STYLE_KEY) || "{}");
    Object.assign(st.vars, saved.vars || {}); Object.assign(st.cont, saved.cont || {}); Object.assign(st.map, saved.map || {});
    if (saved.seriesMode) st.seriesMode = saved.seriesMode;
  } catch { /* ignore */ }
  return st;
}
function saveStyle() { try { localStorage.setItem(STYLE_KEY, JSON.stringify(S.preview.st)); } catch { /* ignore */ } }
function vstyle(v) {  // v is a variable, or "var:spread" / "var:anom" for the ensemble views
  const [base, mode] = String(v).split(":");
  const d = VAR_INFO[base] || {};
  const st = S.preview.st;
  const def = mode === "spread" ? { cmap: "Sky", sym: false } : mode === "anom" ? { cmap: "Azure–Coral", sym: true } : { cmap: d.cmap || "Sky", sym: !!d.sym, rev: !!d.rev, zero: !!d.zero };
  st.vars[v] = Object.assign({ rev: false, zmin: "", zmax: "", tr: d.tr || "none", ...def }, st.vars[v] || {});
  return st.vars[v];
}
const FIELDS = { member: "One member", mean: "Ensemble mean", spread: "Spread", anom: "Member − mean" };
const fkey = () => { const P = S.preview; return P.field === "spread" || P.field === "anom" ? `${P.fill.var}:${P.field}` : P.fill.var; };
const scaleOnly = () => ["spread", "anom"].includes(S.preview.field);
// Spread and departures are differences: apply only the scale of a unit conversion, not its offset (K -> °C).
const fieldTf = (ft) => (scaleOnly() ? (x) => ft.f(x) - ft.f(0) : ft.f);
function fieldData() {
  const P = S.preview, d = P.dFill, E = P.dEns;
  if (!d) return null;
  if (P.field === "member" || !E) return { z: d.z, lo: d.min, hi: d.max };
  if (P.field === "mean") return { z: E.mean, lo: E.mean_range[0], hi: E.mean_range[1] };
  if (P.field === "spread") return { z: E.std, lo: E.std_range[0], hi: E.std_range[1] };
  let lo = Infinity, hi = -Infinity;
  const z = d.z.map((row, i) => row.map((x, j) => {
    const m = E.mean[i]?.[j];
    if (x == null || m == null) return null;
    const a = x - m; if (a < lo) lo = a; if (a > hi) hi = a; return a;
  }));
  return { z, lo, hi };
}
const ctr = (v) => S.preview.st.cont.tr[v] || VAR_INFO[v]?.tr || "none";

function newPreview() {
  return { member: null, start: null, time: -1, field: "member", dEns: null, dContEns: null, fill: { var: null, level: null }, cont: { var: "", level: null },
    tab: "data", playing: false, dFill: null, dCont: null, loading: false, error: null, autoTried: false,
    sel: null, seriesKind: "point", lastSel: { point: null, area: null }, drawing: false, viewRev: 0, geo: null,
    series: null, seriesErr: null, seriesLoading: false, drawn: false, built: false, sig: null, psig: null,
    locked: {}, st: loadStyle() };
}

function parseOut(fn) {
  const p = fn.startsWith("out-") && fn.endsWith(".nc") ? fn.slice(4, -3).split("-") : [];
  if (p.length < 8) return null;
  return { start: p.slice(0, 3).join("-"), end: p.slice(3, 6).join("-"), member: p.slice(6, -1).join("-"), var: p[p.length - 1] };
}
function fileFor(o, v, member, start) {
  const f = o.files.find((x) => x[0] === v && x[1] === member && parseOut(x[2])?.start === start && parseOut(x[2])?.var === v);
  return f ? f[2] : null;
}
const sortMem = (a, b) => (+a) - (+b) || String(a).localeCompare(String(b));
function niceStep(x) {
  if (!(x > 0)) return 1;
  const p = 10 ** Math.floor(Math.log10(x)), f = x / p;
  return (f < 1.5 ? 1 : f < 3 ? 2 : f < 7 ? 5 : 10) * p;
}
// round step whose number of lines is closest to the requested count
function stepForCount(a, b, n) {
  const raw = (b - a) / Math.max(2, n), p = 10 ** Math.floor(Math.log10(raw));
  let best = niceStep(raw), bestErr = Infinity;
  for (const k of [p / 10, p, p * 10]) for (const m of [1, 1.5, 2, 2.5, 3, 4, 5, 6, 8]) {
    const st = k * m, cnt = Math.floor(b / st) - Math.ceil(a / st) + 1, err = Math.abs(cnt - n);
    if (err < bestErr) { best = st; bestErr = err; }
  }
  return best;
}
const decimalsOf = (step) => Math.min(3, Math.max(0, -Math.floor(Math.log10(step) + 1e-9) + (Math.abs(step / 10 ** Math.floor(Math.log10(step)) % 1) > 1e-6 ? 1 : 0)));
const fmtLevel = (x, step) => (x == null || !isFinite(x) ? "—" : (+x.toFixed(decimalsOf(step))).toString());
const fmtNum = (x) => (x == null || !isFinite(x) ? "—" : Math.abs(x) >= 100 ? x.toFixed(0) : Math.abs(x) >= 10 ? x.toFixed(1) : x.toPrecision(3));
const fmtLat = (y) => `${Math.abs(y).toFixed(1)}° ${y >= 0 ? "N" : "S"}`;
const fmtLon = (x) => `${Math.abs(x).toFixed(1)}° ${x >= 0 ? "E" : "W"}`;
function fmtValid(t) {  // '1989-01-26 00:00' -> '26 Jan 1989, 00:00'
  const m = String(t || "").match(/^(\d{4})-(\d{2})-(\d{2})(?:[ T](\d{2}:\d{2}))?/);
  return m ? `${+m[3]} ${MONTHS[+m[2] - 1]} ${m[1]}${m[4] ? `, ${m[4]}` : ""}` : (t || "");
}
function leadDay(start, t) {
  const a = Date.parse(start), b = Date.parse(String(t).replace(" ", "T"));
  return isFinite(a) && isFinite(b) ? Math.round((b - a) / 86400000) : null;
}

const SVG = {
  first: '<svg viewBox="0 0 24 24"><path d="M6 5h2v14H6zM20 5v14L9 12z"/></svg>',
  prev: '<svg viewBox="0 0 24 24"><path d="M18 5v14L7 12z"/></svg>',
  play: '<svg viewBox="0 0 24 24"><path d="M8 5v14l11-7z"/></svg>',
  pause: '<svg viewBox="0 0 24 24"><path d="M7 5h4v14H7zM13 5h4v14h-4z"/></svg>',
  next: '<svg viewBox="0 0 24 24"><path d="M6 5v14l11-7z"/></svg>',
  last: '<svg viewBox="0 0 24 24"><path d="M16 5h2v14h-2zM4 5v14l11-7z"/></svg>',
  dl: '<svg class="ico" viewBox="0 0 24 24"><path d="M12 3v12M7 10l5 5 5-5M5 21h14"/></svg>',
  pin: '<svg viewBox="0 0 24 24"><path d="M12 21s-7-6.2-7-11a7 7 0 0 1 14 0c0 4.8-7 11-7 11z"/><circle cx="12" cy="10" r="2.5"/></svg>',
};

// ------------------------------------------------------------------ section render
const COMPRESSION_TEXT = {
  none: "as the model wrote them, not compressed", lossless: "float32, compressed, nothing rounded",
  integer: "whole °C, m/s, hPa, metres, millimetres and percent; the other variables rounded to significant bits",
  mixed: "integers (1 °C, 1 m/s, 1 hPa, 1 m, 0.1 mm, 1 %); the other variables rounded to significant bits",
  custom: "a rule per variable",
};
function compressionText(cmp) {   // one line on how the outputs are stored
  if (cmp.preset === "bits") return `float32 rounded to ${cmp.keepbits || 12} significant bits, compressed`;
  const rules = Object.entries(cmp.variables || {}).map(([name, r]) => `${name}: ${r.mode === "integer" ? `step ${r.step}` : r.mode === "bits" ? `${r.keepbits} bits` : r.mode}`);
  return (COMPRESSION_TEXT[cmp.preset] || cmp.preset) + (rules.length && rules.length <= 3 ? ` (${rules.join(", ")})` : "");
}
function renderOutputs(v) {
  const P = S.preview, o = v.outputs;
  const body = $("#o-body");
  const vars = Object.keys(o.by_var_member).sort();
  $("#o-note").textContent = o.fetched ? `${o.n} files · ${fmtBytes(o.size)}` : "";
  if (!vars.length) {
    body.innerHTML = `<div class="empty">No outputs yet${o.fetched ? "" : " (not listed yet)"}. Files will appear here once the simulations write them to ${esc(o.dir || (v.remote.root || "?") + "/outputs")}.</div>`;
    P.built = false;
    return;
  }
  if (!P.built || !$("#m-panel")) buildOutputs(body);

  // summary + files table
  const mems = [...new Set(vars.flatMap((x) => Object.keys(o.by_var_member[x])))].sort(sortMem);
  const expected = (v.conf.dates || []).length * (v.conf.num_chunks || 1);
  const latest = Math.max(...vars.flatMap((x) => Object.values(o.by_var_member[x]).map((b) => b.latest)));
  const cmp = o.compression, how = cmp ? compressionText(cmp) : "";
  $("#o-sum").innerHTML = `<span class="stat-chip"><b>${o.n}</b> NetCDF files</span><span class="stat-chip"><b>${fmtBytes(o.size)}</b></span>
    ${cmp ? `<span class="stat-chip" title="${esc(how)}${cmp.source === "files" ? " (read from the files)" : " (from the experiment configuration)"}">compression <b>${esc(cmp.preset)}</b></span>` : ""}
    <span class="stat-chip">variables <b>${vars.map((x) => esc(varName(x))).join(", ")}</b></span>
    ${o.archive ? `<span class="stat-chip" title="Moved by the ARCHIVE job${o.archive.updated_at ? " on " + esc(o.archive.updated_at) : ""} from ${esc(o.archive.source || "the HPC")}">in output store <b>${esc(o.archive.dir || o.dir)}</b></span>`
                : `<span class="stat-chip" title="${esc(o.dir || "")}">on <b>${esc(v.remote.host)}</b></span>`}
    <span class="stat-chip"><b>${mems.length}</b> member${mems.length === 1 ? "" : "s"}</span>
    <span class="stat-chip">newest file <b>${fmtAgo(latest)}</b></span>`;
  $("#x-out-table").innerHTML = `<div class="tbl-wrap"><table><thead><tr><th>Variable</th>${mems.map((m) => `<th class="num">m${esc(m)}</th>`).join("")}<th class="num">Size</th></tr></thead><tbody>
    ${vars.map((x) => { const r = o.by_var_member[x]; const sz = Object.values(r).reduce((a, b) => a + b.size, 0);
      return `<tr><td>${esc(varName(x))} <span class="note mono">${esc(x)}</span></td>${mems.map((m) => `<td class="num">${r[m] ? r[m].n : 0}${expected ? `<span class="note"> / ${expected}</span>` : ""}</td>`).join("")}<td class="num">${fmtBytes(sz)}</td></tr>`; }).join("")}
    </tbody></table></div>`;

  // defaults
  if (!P.fill.var || !vars.includes(P.fill.var)) P.fill.var = (v.conf.out_vars || []).find((x) => vars.includes(x)) || vars[0];
  if (P.cont.var && !vars.includes(P.cont.var)) P.cont.var = "";
  const vm = Object.keys(o.by_var_member[P.fill.var]).sort(sortMem);
  if (!P.member || !vm.includes(P.member)) P.member = vm[0];
  const starts = [...new Set(o.files.filter((f) => f[0] === P.fill.var && f[1] === P.member).map((f) => parseOut(f[2])?.start).filter(Boolean))].sort();
  if (!P.start || !starts.includes(P.start)) P.start = starts[starts.length - 1];
  const levels = P.dFill?.levels?.length ? P.dFill.levels : (Array.isArray(v.conf.out_levs) ? v.conf.out_levs : []);
  if (P.fill.level == null && levels.length) P.fill.level = levels.includes(850) ? 850 : levels[0];
  if (P.cont.level == null && levels.length) P.cont.level = levels.includes(500) ? 500 : levels[levels.length - 1];
  P.opts = { vars, vm, starts, levels };

  renderPanel();
  renderPlayer();
  if (!P.dFill && !P.loading && !P.error && !P.autoTried && P.start) { P.autoTried = true; loadMap(); return; }
  if (!P.drawn) drawMap();
}

function buildOutputs(body) {
  const P = S.preview;
  body.innerHTML = `
    <div class="out-summary" id="o-sum"></div>
    <div class="viz">
      <div class="viz-stage">
        <div class="viz-head">
          <div><div class="viz-title" id="m-title">Map</div><div class="viz-sub" id="m-sub"></div></div>
          <div class="viz-tools">
            <div class="search" id="m-searchbox">
              <svg class="ico" viewBox="0 0 24 24" aria-hidden="true"><circle cx="11" cy="11" r="7"/><path d="M20 20l-3.5-3.5"/></svg>
              <input type="text" id="m-search" placeholder="Find a place or type lat, lon" autocomplete="off" aria-label="Find a place for the time series">
              <div class="search-results" id="m-results" role="listbox"></div>
            </div>
            <select id="m-region" aria-label="Region">${Object.keys(REGIONS).map((r) => `<option ${r === P.st.map.region ? "selected" : ""}>${r}</option>`).join("")}</select>
            <button class="icon" id="m-dl" title="Download as PNG" aria-label="Download map as PNG">${SVG.dl}</button>
          </div>
        </div>
        <div class="map-frame" id="m-frame">
          <div id="p-map"></div>
          <div class="map-date" id="m-date"></div>
          <div class="map-hint" id="m-hint">Click anywhere for the time series</div>
          <div class="map-loading"><div class="spinner"></div><span id="m-loadtxt">Loading…</span></div>
        </div>
        <div class="player" id="m-player"></div>
        <div class="series-card" id="m-series"></div>
      </div>
      <aside class="viz-panel" aria-label="Map settings">
        <div class="tabs" role="tablist">
          ${[["data", "Data"], ["colours", "Colours"], ["contours", "Contours"], ["map", "Map"]].map(([k, t]) => `<button role="tab" data-tab="${k}" aria-selected="${P.tab === k}">${t}</button>`).join("")}
        </div>
        <div class="tab-body" id="m-panel"></div>
      </aside>
    </div>
    ${detailsBlock("files", "Files per member", `<div id="x-out-table"></div>`).replace("<details", '<details class="files"')}`;
  bindDetails(body);
  P.built = true; P.psig = null; P.drawn = false;
  body.querySelector(".tabs").addEventListener("click", (e) => {
    const b = e.target.closest("button[data-tab]"); if (!b) return;
    P.tab = b.dataset.tab; P.psig = null;
    body.querySelectorAll(".tabs button").forEach((x) => x.setAttribute("aria-selected", String(x === b)));
    renderPanel();
  });
  $("#m-region").onchange = (e) => { P.st.map.region = e.target.value; saveStyle(); drawMap(); };
  $("#m-dl").onclick = downloadMap;
  const panel = $("#m-panel");
  panel.addEventListener("click", onPanelClick);
  panel.addEventListener("change", onPanelChange);
  panel.addEventListener("input", onPanelInput);
  $("#m-player").addEventListener("click", onPlayerClick);
  $("#m-player").addEventListener("input", (e) => {
    if (e.target.id === "m-time" && P.dFill) { const i = +e.target.value; $("#m-when").innerHTML = whenHtml(P.dFill.times[i]); }
  });
  $("#m-player").addEventListener("change", (e) => { if (e.target.id === "m-time") { P.time = +e.target.value; loadMap(); } });
  $("#m-series").addEventListener("click", onSeriesClick);
  const inp = $("#m-search");
  inp.addEventListener("input", onSearchInput);
  inp.addEventListener("keydown", (e) => {
    if (e.key === "Enter") { e.preventDefault(); const r = P.geo?.[0]; if (r) pickPlace(r); }
    if (e.key === "Escape") hideResults();
  });
  inp.addEventListener("focus", () => { if (P.geo?.length) $("#m-results").classList.add("open"); });
  document.addEventListener("click", (e) => { if (!e.target.closest("#m-searchbox")) hideResults(); });
  $("#m-results").addEventListener("click", (e) => { const b = e.target.closest("button[data-i]"); if (b) pickPlace(S.preview.geo[+b.dataset.i]); });
}

// ------------------------------------------------------------------ settings panel
const chips = (k, items, cur) => `<div class="chips-sel" data-k="${k}">${items.map(([v, t, sub]) =>
  `<button type="button" data-v="${esc(v)}" aria-pressed="${String(v) === String(cur)}">${esc(t)}${sub ? `<span class="sub">${esc(sub)}</span>` : ""}</button>`).join("")}</div>`;
const seg = (k, items, cur) => `<div class="seg" data-k="${k}">${items.map(([v, t]) => `<button type="button" data-v="${esc(v)}" aria-pressed="${v === cur}">${esc(t)}</button>`).join("")}</div>`;
const sw = (k, on, text, hint) => `<label class="switch"><input type="checkbox" data-k="${k}" ${on ? "checked" : ""}><span class="track"></span><span>${esc(text)}${hint ? `<span class="hint">${esc(hint)}</span>` : ""}</span></label>`;
const field = (lbl, inner, val) => `<div class="field"><div class="f-lbl"><span>${lbl}</span>${val != null ? `<span class="val">${val}</span>` : ""}</div>${inner}</div>`;
const sel = (k, items, cur) => `<select data-k="${k}">${items.map(([v, t]) => `<option value="${esc(v)}" ${String(v) === String(cur) ? "selected" : ""}>${esc(t)}</option>`).join("")}</select>`;
const colors = (k, items, cur) => `<div class="colors" data-k="${k}">${items.map(([v, t]) => `<button type="button" data-v="${v}" title="${t}" aria-label="${t}" aria-pressed="${v === cur}" style="background:${v === "auto" ? INK : v}"></button>`).join("")}</div>`;

function dataRangeOf(d, tf) { return d ? [tf(d.min), tf(d.max)] : [null, null]; }

function renderPanel() {
  const P = S.preview, panel = $("#m-panel");
  if (!panel || !P.opts) return;
  const { vars, vm, starts, levels } = P.opts;
  const fs = vstyle(fkey()), cs = P.st.cont, ms = P.st.map;
  const sig = JSON.stringify([P.tab, P.opts, P.fill, P.cont, P.member, P.start, P.st, !!P.dFill, !!P.dCont, P.dFill?.min, P.dCont?.min]);
  if (sig === P.psig || (document.activeElement && panel.contains(document.activeElement) && document.activeElement.matches("input[type=number], input[type=text]"))) return;
  P.psig = sig;
  const levChips = (k, cur) => (levels.length ? chips(k, levels.map((l) => [l, `${l}`, "hPa"]), cur) : `<div class="note">single level</div>`);
  const trOpts = Object.entries(TRANSFORMS).map(([k, t]) => [k, t.label]);
  let html = "";
  if (P.tab === "data") {
    html = (vm.length > 1 ? field("Show", seg("field", Object.entries(FIELDS).map(([k, t]) => [k, k === "member" ? "Member" : k === "mean" ? "Mean" : k === "spread" ? "Spread" : "Anomaly"]), P.field))
        + `<div class="data-range">${{ member: "A single ensemble member.", mean: `Average of the ${vm.length} members.`, spread: `Standard deviation across the ${vm.length} members: where they disagree.`, anom: "The selected member minus the ensemble mean." }[P.field]}</div>` : "")
      + field("Shaded variable", chips("fvar", vars.map((x) => [x, varName(x)]), P.fill.var))
      + field("Pressure level", levChips("flev", P.fill.level))
      + (P.field === "mean" || P.field === "spread" ? "" : field("Ensemble member", vm.length <= 16 ? chips("member", vm.map((m) => [m, m]), P.member) : sel("member", vm.map((m) => [m, `member ${m}`]), P.member)))
      + field("Start date", starts.length <= 6 ? chips("start", starts.map((s) => [s, fmtDate(s)]), P.start) : sel("start", starts.map((s) => [s, fmtDate(s)]), P.start), `${starts.length} available`)
      + `<p class="note">Use the player below the map to move through time.</p>`;
  } else if (P.tab === "colours") {
    const tf = fieldTf(TRANSFORMS[fs.tr] || TRANSFORMS.none);
    const fd = fieldData();
    const [lo, hi] = fd ? [tf(fd.lo), tf(fd.hi)] : [null, null];
    html = field("Units", sel("ftr", trOpts, fs.tr))
      + field("Colour scale", `<div class="swatches" data-k="cmap">${Object.keys(CMAPS).map((n) =>
          `<button type="button" class="swatch" data-v="${n}" aria-pressed="${n === fs.cmap}"><span class="grad" style="background:${grad(n, fs.rev)}"></span>${n}</button>`).join("")}</div>`)
      + sw("rev", fs.rev, "Reverse colours")
      + field("Colour range", `<div class="pair"><label>Min<input type="number" step="any" data-k="zmin" value="${esc(fs.zmin)}" placeholder="${fmtNum(lo)}"></label>
          <label>Max<input type="number" step="any" data-k="zmax" value="${esc(fs.zmax)}" placeholder="${fmtNum(hi)}"></label></div>`,
          `<button type="button" class="ghost" data-k="zauto" style="padding:1px 8px;font-size:11px">Auto</button>`)
      + `<div class="data-range">This field goes from ${fmtNum(lo)} to ${fmtNum(hi)}. Leave the boxes empty for automatic limits.</div>`
      + sw("sym", fs.sym, "Centre on zero", "Same distance below and above 0 — for anomalies and winds")
      + (DIVERGING.has(fs.cmap) && !fs.sym ? sw("zero", !!fs.zero, "Middle colour on zero", "Cold colours below 0, warm colours above — for temperatures in °C") : "")
      + sw("lock", ms.lock, "Keep the range while playing", "Colours stay comparable between time steps");
  } else if (P.tab === "contours") {
    const on = !!P.cont.var;
    html = field("Contour variable", chips("cvar", [["", "None"], ...vars.map((x) => [x, varName(x)])], P.cont.var));
    if (on) {
      const ct = TRANSFORMS[ctr(P.cont.var)] || TRANSFORMS.none;
      const [lo, hi] = dataRangeOf(P.dCont, ct.f);
      const cu = ct.units(P.dCont?.units && P.dCont.units !== "unknown" ? P.dCont.units : "");
      const lv = contourLevels(lo, hi);
      html += field("Pressure level", levChips("clev", P.cont.level))
        + field("Units", sel("ctr", trOpts, ctr(P.cont.var)))
        + field("Line spacing", seg("cmode", [["count", "Number of lines"], ["step", "Fixed interval"]], cs.mode))
        + (cs.mode === "count"
          ? field("How many lines", `<div class="range-row"><input type="range" min="3" max="40" step="1" data-k="cn" value="${cs.n}"><output id="cn-out">${cs.n}</output></div>`)
          : field(`Interval${cu ? ` (${esc(cu)})` : ""}`, `<input type="number" step="any" min="0" data-k="cstep" value="${esc(cs.step)}" placeholder="${lv ? fmtNum(lv.step) : ""}">`))
        + `<div class="data-range" id="c-info">${lv ? `A line every <b>${fmtLevel(lv.step, lv.step)}${cu ? " " + esc(cu) : ""}</b>, from ${fmtLevel(lv.start, lv.step)} to ${fmtLevel(lv.end, lv.step)} (${lv.count} lines).` : "Load the map to see the line values."}</div>`
        + field("Only draw between", `<div class="pair"><label>From<input type="number" step="any" data-k="cfrom" value="${esc(cs.from)}" placeholder="${fmtNum(lo)}"></label>
            <label>To<input type="number" step="any" data-k="cto" value="${esc(cs.to)}" placeholder="${fmtNum(hi)}"></label></div>`)
        + field("Line colour", colors("ccol", LINE_COLORS, cs.color))
        + field("Line thickness", `<div class="range-row"><input type="range" min="0.5" max="3" step="0.1" data-k="cw" value="${cs.width}"><output id="cw-out">${cs.width}</output></div>`)
        + sw("clab", cs.labels, "Show values on the lines")
        + sw("cneg", cs.dashNeg, "Dashed lines below zero")
        + sw("csmooth", cs.smooth, "Smooth lines");
    } else {
      html += `<p class="note">Overlay a second field as lines — for example geopotential over temperature.</p>`;
    }
  } else {
    html = field("Projection", seg("proj", [["robinson", "Robinson"], ["plate", "Plate carrée"]], ms.proj))
      + field("Shading", seg("shade", [["smooth", "Smooth"], ["bands", "Bands"], ["pixels", "Pixels"]], ms.shade))
      + `<div class="data-range">${{ smooth: "Colours blend between grid points, as in a weather bulletin.", bands: "Filled steps with thin white lines, as in AIUQ figures.", pixels: "One colour per grid cell, nothing interpolated (imshow)." }[ms.shade]}</div>`
      + field("Colour strength", `<div class="range-row"><input type="range" min="40" max="100" step="5" data-k="alpha" value="${Math.round(ms.alpha * 100)}"><output>${Math.round(ms.alpha * 100)}%</output></div>`)
      + sw("coast", ms.coast, "Coastlines")
      + (ms.coast ? field("Coastline colour", colors("coastc", COAST_COLORS, ms.coastColor)) : "")
      + sw("borders", ms.borders, "Country borders")
      + sw("cities", ms.cities, "Values on cities")
      + sw("centres", ms.centres, "Highs and lows", "H and L on sea-level pressure and geopotential")
      + sw("grid", ms.grid, "Latitude / longitude grid")
      + field("Region", chips("region", Object.keys(REGIONS).map((r) => [r, r]), ms.region))
      + `<p class="note">Drag on the map to zoom, double-click to go back to the region.</p>`
      + `<div class="panel-foot"><button type="button" data-k="reset">Reset all map settings</button></div>`;
  }
  panel.innerHTML = html;
}

function onPanelClick(e) {
  const P = S.preview;
  const b = e.target.closest("button[data-v], button[data-k]");
  if (!b) return;
  const k = b.dataset.k || b.closest("[data-k]")?.dataset.k, v = b.dataset.v;
  const fs = vstyle(fkey()), cs = P.st.cont, ms = P.st.map;
  const data = () => { P.psig = null; renderPanel(); loadMap(); };
  const style = () => { saveStyle(); P.psig = null; renderPanel(); drawMap(); };
  switch (k) {
    case "fvar": P.fill.var = v; P.series = null; P.dFill = null; P.start = null; renderOutputs(S.detail); loadMap().then(() => P.sel && loadSeries()); return;
    case "flev": P.fill.level = +v; data(); if (P.sel) loadSeries(); return;
    case "member": P.member = v; data(); drawSeries(); return;
    case "start": P.start = v; P.time = -1; P.series = null; data(); if (P.sel) loadSeries(); return;
    case "cmap": fs.cmap = v; style(); return;
    case "field": P.field = v; data(); return;
    case "zauto": fs.zmin = ""; fs.zmax = ""; delete P.locked[lockKey()]; style(); return;
    case "cvar": P.cont.var = v; P.dCont = null; if (v) data(); else { P.psig = null; renderPanel(); drawMap(); } return;
    case "clev": P.cont.level = +v; data(); return;
    case "cmode": cs.mode = v; style(); return;
    case "ccol": cs.color = v; style(); return;
    case "coastc": ms.coastColor = v; style(); return;
    case "shade": ms.shade = v; style(); return;
    case "proj": ms.proj = v; P.viewRev++; style(); return;
    case "region": ms.region = v; $("#m-region").value = v; style(); return;
    case "reset": P.st = JSON.parse(JSON.stringify(STYLE_DEFAULT)); P.locked = {}; $("#m-region").value = "Global"; style(); return;
    default:
  }
}
function onPanelChange(e) {
  const P = S.preview, t = e.target, k = t.dataset.k;
  if (!k) return;
  const fs = vstyle(fkey()), cs = P.st.cont, ms = P.st.map;
  const val = t.type === "checkbox" ? t.checked : t.value;
  const style = () => { saveStyle(); P.psig = null; renderPanel(); drawMap(); };
  switch (k) {
    case "member": P.member = val; P.psig = null; loadMap(); drawSeries(); return;
    case "start": P.start = val; P.time = -1; P.series = null; P.psig = null; loadMap(); if (P.sel) loadSeries(); return;
    case "ftr": fs.tr = val; fs.zmin = ""; fs.zmax = ""; style(); drawSeries(); return;
    case "rev": fs.rev = val; style(); return;
    case "zmin": fs.zmin = val; style(); return;
    case "zmax": fs.zmax = val; style(); return;
    case "sym": fs.sym = val; style(); return;
    case "zero": fs.zero = val; style(); return;
    case "lock": ms.lock = val; P.locked = {}; style(); return;
    case "ctr": cs.tr[P.cont.var] = val; cs.from = ""; cs.to = ""; cs.step = ""; style(); return;
    case "cn": cs.n = +val; style(); return;
    case "cstep": cs.step = val; style(); return;
    case "cfrom": cs.from = val; style(); return;
    case "cto": cs.to = val; style(); return;
    case "cw": cs.width = +val; style(); return;
    case "clab": cs.labels = val; style(); return;
    case "cneg": cs.dashNeg = val; style(); return;
    case "csmooth": cs.smooth = val; style(); return;
    case "coast": ms.coast = val; style(); return;
    case "grid": ms.grid = val; style(); return;
    case "borders": ms.borders = val; style(); return;
    case "cities": ms.cities = val; style(); return;
    case "centres": ms.centres = val; style(); return;
    case "alpha": ms.alpha = Math.max(0.4, Math.min(1, +val / 100)); style(); return;
    default:
  }
}
function onPanelInput(e) {  // live feedback while dragging sliders
  const k = e.target.dataset.k;
  if (k === "cn") $("#cn-out").textContent = e.target.value;
  if (k === "cw") $("#cw-out").textContent = e.target.value;
  if (k === "alpha") e.target.nextElementSibling.textContent = `${e.target.value}%`;
}

// ------------------------------------------------------------------ player
const whenHtml = (t) => `<b>${esc(fmtValid(t))}</b><span>${(() => { const d = leadDay(S.preview.start, t); return d != null ? `day ${d} of the forecast` : ""; })()}</span>`;
function curIdx() { const P = S.preview, n = P.dFill?.times?.length || 0; return P.time < 0 ? n + P.time : P.time; }
function renderPlayer(force) {
  const P = S.preview, el = $("#m-player");
  if (!el) return;
  const n = P.dFill?.times?.length || 0, i = n ? curIdx() : 0;
  const sig = `${n}|${i}|${P.playing}|${P.start}`;
  if (!force && sig === el.dataset.sig) return;
  el.dataset.sig = sig;
  el.innerHTML = `
    <button type="button" data-p="first" title="First time step" aria-label="First time step">${SVG.first}</button>
    <button type="button" data-p="prev" title="Previous time step" aria-label="Previous time step">${SVG.prev}</button>
    <button type="button" class="play" data-p="play" title="${P.playing ? "Pause" : "Play through time"}" aria-label="${P.playing ? "Pause" : "Play"}">${P.playing ? SVG.pause : SVG.play}</button>
    <button type="button" data-p="next" title="Next time step" aria-label="Next time step">${SVG.next}</button>
    <button type="button" data-p="last" title="Last time step" aria-label="Last time step">${SVG.last}</button>
    <input type="range" id="m-time" min="0" max="${Math.max(0, n - 1)}" value="${i}" ${n ? "" : "disabled"} aria-label="Time step">
    <div class="when" id="m-when">${n ? whenHtml(P.dFill.times[i]) : "<span>—</span>"}</div>`;
}
async function onPlayerClick(e) {
  const P = S.preview, b = e.target.closest("button[data-p]");
  if (!b || !P.dFill) return;
  const n = P.dFill.times.length, i = curIdx();
  const go = (j) => { P.time = Math.max(0, Math.min(n - 1, j)); loadMap(); };
  switch (b.dataset.p) {
    case "first": return go(0);
    case "prev": return go(i - 1);
    case "next": return go(i + 1);
    case "last": return go(n - 1);
    case "play":
      P.playing = !P.playing;
      renderPlayer(true);
      while (P.playing && S.preview === P) {
        const nn = P.dFill.times.length;
        P.time = (curIdx() + 1) % nn;
        await loadMap({ quiet: true });
        if (P.error) { P.playing = false; break; }
        await sleep(600);
      }
      renderPlayer(true);
      return;
    default:
  }
}

// ------------------------------------------------------------------ data
async function fetchSlice(v, varName_, level) {
  const P = S.preview;
  const file = fileFor(v.outputs, varName_, P.member, P.start);
  if (!file) throw new Error(`no ${varName_} file for member ${P.member} and start date ${P.start}`);
  const q = new URLSearchParams({ exp: v.expid, var: varName_, member: P.member, file, time: P.time });
  if (level != null) q.set("level", level);
  return api(`/api/preview?${q}`);
}
async function loadMap(opts = {}) {
  const P = S.preview, v = S.detail;
  if (!P.start || !v) return;
  if (P.loading) { P.again = true; return; }
  P.loading = true; P.error = null;
  const frame = $("#m-frame");
  if (!opts.quiet) { frame?.classList.add("loading"); const t = $("#m-loadtxt"); if (t) t.textContent = `Reading ${varName(P.fill.var)} on ${v.remote.host.split(".")[0]}…`; }
  try {
    const ensQ = (vr, lev) => { const q = new URLSearchParams({ exp: v.expid, var: vr, start: P.start, time: P.time }); if (lev != null) q.set("level", lev); return api(`/api/ens?${q}`); };
    const wantEns = P.field !== "member";
    const [f, c, e, ce] = await Promise.all([
      fetchSlice(v, P.fill.var, P.fill.level),
      P.cont.var ? fetchSlice(v, P.cont.var, P.cont.level) : Promise.resolve(null),
      wantEns ? ensQ(P.fill.var, P.fill.level) : Promise.resolve(null),
      wantEns && P.cont.var ? ensQ(P.cont.var, P.cont.level) : Promise.resolve(null)]);
    if (S.preview !== P) return;
    P.dFill = f; P.dCont = c; P.dEns = e; P.dContEns = ce;
  } catch (e) { P.error = e.message; }
  P.loading = false;
  frame?.classList.remove("loading");
  if (S.preview !== P) return;
  P.psig = null;
  renderPanel(); renderPlayer();
  await drawMap();
  if (S.tab === "data" && typeof renderData === "function") renderData(S.detail);
  if (P.again) { P.again = false; loadMap(); }
}

// ------------------------------------------------------------------ drawing
const lockKey = () => { const P = S.preview; return `${fkey()}|${P.fill.level}|${vstyle(fkey()).tr}`; };
function contourLevels(lo, hi) {
  const cs = S.preview.st.cont;
  if (lo == null || hi == null || !isFinite(lo) || !isFinite(hi) || hi <= lo) return null;
  const a = cs.from !== "" && isFinite(+cs.from) ? +cs.from : lo;
  const b = cs.to !== "" && isFinite(+cs.to) ? +cs.to : hi;
  if (b <= a) return null;
  const step = cs.mode === "step" && +cs.step > 0 ? +cs.step : stepForCount(a, b, cs.n);
  const start = Math.ceil(a / step) * step, end = Math.floor(b / step) * step;
  const count = Math.max(0, Math.round((end - start) / step) + 1);
  if (count > 400) return null;
  return { step, start, end, count };
}

async function drawMap() {
  const P = S.preview, el = $("#p-map");
  if (!el) return;
  const fs = vstyle(fkey()), cs = P.st.cont, ms = P.st.map;
  if (P.error) {
    Plotly.purge(el);
    el.innerHTML = `<div class="map-error">Could not read the data: ${esc(P.error)}</div>`;
    return;
  }
  if (!P.dFill) return;
  if (el.querySelector(".map-error")) el.innerHTML = "";
  const d = P.dFill, c = P.dCont;
  const ft = TRANSFORMS[fs.tr] || TRANSFORMS.none, ct = TRANSFORMS[ctr(P.cont.var)] || TRANSFORMS.none;
  const unitOf = (dd, t) => t.units(dd.units && dd.units !== "unknown" ? dd.units : "");
  const tz = (z, f) => z.map((row) => row.map((x) => (x == null ? null : f(x))));
  const fd = fieldData(), ff = fieldTf(ft);
  const zf = tz(fd.z, ff), fu = unitOf(d, ft);
  const cz = c ? (P.field !== "member" && P.dContEns ? P.dContEns.mean : c.z) : null;
  const zc = c ? tz(cz, ct.f) : null, cu = c ? unitOf(c, ct) : "";

  // colour range: manual > locked > this frame; optionally symmetric around zero
  let [lo, hi] = [ff(fd.lo), ff(fd.hi)];
  if (fs.zmin === "" && fs.zmax === "" && ms.lock) {
    const k = lockKey();
    if (P.locked[k]) [lo, hi] = P.locked[k]; else P.locked[k] = [lo, hi];
  }
  if (fs.sym) { const a = Math.max(Math.abs(lo), Math.abs(hi)); lo = -a; hi = a; }
  if (fs.zmin !== "" && isFinite(+fs.zmin)) lo = +fs.zmin;
  if (fs.zmax !== "" && isFinite(+fs.zmax)) hi = +fs.zmax;

  // titles
  const t = d.times[d.time_index];
  const day = leadDay(P.start, t);
  const n = P.dEns?.n;
  const what = { member: "", mean: " · ensemble mean", spread: " · ensemble spread", anom: " · departure from the mean" }[P.dEns ? P.field : "member"];
  $("#m-title").textContent = `${varName(d.var)}${d.level != null ? ` · ${d.level} hPa` : ""}${what}`;
  const model = S.detail?.conf?.model;
  $("#m-sub").innerHTML = [model ? `${mdot(model)}${esc(MODEL_NAMES[model] || model)}` : "", `${esc(fmtValid(t))}`, day != null ? `day ${day}` : "",
    P.field === "mean" || P.field === "spread" ? `${n} members` : P.field === "anom" ? `member ${esc(d.member)} − mean of ${n}` : `member ${esc(d.member)}`,
    c ? `lines: ${esc(varName(c.var))}${c.level != null ? ` ${c.level} hPa` : ""}${P.field !== "member" && P.dContEns ? " (ensemble mean)" : ""}${cu ? ` (${esc(cu)})` : ""}` : ""]
    .filter(Boolean).map((x) => `<span class="nw">${x}</span>`).join('<span class="dot-sep">·</span>');

  // projection: plate carrée uses the data grid as it is, the others a resampled grid in projected coordinates
  const pr = projOf(), rob = pr !== PROJ.plate, box = REGIONS[ms.region] || REGIONS.Global;
  const G = rob ? projGrid(ms.proj, ms.region, d.lon, d.lat, ms.shade === "pixels") : null;
  const gx = G ? G.x : d.lon, gy = G ? G.y : d.lat, zfP = G ? G.resample(zf) : zf;
  const Gc = c && rob ? projGrid(ms.proj, ms.region, c.lon, c.lat) : null;  // lines are always drawn on the smooth grid
  const zcP = Gc ? Gc.resample(zc) : zc;
  const pline = (xs, ys) => { if (!rob) return { x: xs, y: ys }; const x = [], y = []; xs.forEach((q, i) => { if (q == null) { x.push(null); y.push(null); } else { const [a, b] = pr.fwd(q, ys[i]); x.push(a); y.push(b); } }); return { x, y }; };
  const labels = ms.grid && !rob;  // degrees on the axes make sense only on the straight grid
  const tone = (q) => soft(q, ms.alpha ?? 1);
  const sameGrid = c && (rob ? ms.shade !== "pixels" : (c.lat.length === d.lat.length && c.lon.length === d.lon.length));
  // one horizontal colour bar under the map, labelled with the quantity and its unit
  const barLabel = `${varName(d.var)}${d.level != null ? ` · ${d.level} hPa` : ""}${what}${fu ? ` (${fu})` : ""}`;
  const banded = ms.shade === "bands" && isFinite(lo) && isFinite(hi) && hi > lo;
  const nb = nBands(fs.cmap), bstep = (hi - lo) / nb;
  const ts = hi > lo ? stepForCount(lo, hi, 7) : 1, tv = [];  // round numbers on the bar, whatever the band edges
  for (let q = Math.ceil(lo / ts - 1e-9) * ts; hi > lo && q <= hi + ts * 1e-9 && tv.length < 40; q += ts) tv.push(+q.toPrecision(12));
  const clear = CLEAR.has(d.var) && !scaleOnly() && fs.cmap === "Sky" && !fs.rev && lo >= 0;
  const scale = banded ? bandColors(fs.cmap, fs.rev, lo, hi, fs.zero && !fs.sym).map((q, k) => [k / (nb - 1), q]) : smoothScale(fs.cmap, fs.rev, lo, hi, fs.zero && !fs.sym, clear);
  // the bar is drawn by an empty trace, with the colours as they look over the base map
  const barScale = banded ? scale.flatMap(([, q], k) => [[k / nb, tone(q)], [(k + 1) / nb, tone(q)]]) : scale.map(([k, q]) => [k, tone(q)]);
  const traces = [{
    ...(banded
      ? { type: "contour", autocontour: false, contours: { start: lo + bstep, end: hi - bstep, size: bstep, coloring: "fill", showlines: true },
          line: { color: "#ffffff", width: 0.65, smoothing: 0 },
        }
      : { type: "heatmap", zsmooth: ms.shade === "pixels" ? false : "best" }),
    colorscale: scale, opacity: ms.alpha ?? 1, showscale: false, meta: "fill", x: gx, y: gy, z: zfP, text: G ? G.text : undefined, zauto: false, zmin: lo, zmax: hi,
    customdata: sameGrid ? zcP : undefined,
    hovertemplate: `<b>%{z:.1f}${fu ? " " + esc(fu) : ""}</b> ${esc(varName(d.var))}${sameGrid ? `<br>%{customdata:.1f}${cu ? " " + esc(cu) : ""} ${esc(varName(c.var))}` : ""}<br>${rob ? "%{text}" : "%{y:.1f}°, %{x:.1f}°"}<extra></extra>`,
  }, { type: "scatter", mode: "markers", x: [null], y: [null], hoverinfo: "skip", showlegend: false,
    marker: { color: [lo], cmin: lo, cmax: hi, colorscale: barScale, showscale: true,
      colorbar: { orientation: "h", x: 0.5, xanchor: "center", y: 0, yanchor: "top", ypad: labels ? 26 : 12, len: 0.64, thickness: 10,
      outlinewidth: 0, ticks: "", tickmode: "array", tickvals: tv, ticktext: tv.map((q) => fmtLevel(q, ts)), tickfont: { color: css("--text-secondary"), size: 11 },
      title: { text: esc(barLabel), side: "bottom", font: { size: 12, color: css("--text-secondary") } } } } }];
  if (c) {
    const crng = P.field !== "member" && P.dContEns ? P.dContEns.mean_range : [c.min, c.max];
    const lv = contourLevels(ct.f(crng[0]), ct.f(crng[1]));
    if (lv) {
      const color = cs.color === "auto" ? INK : cs.color;
      const mk = (start, end, dash) => ({
        type: "contour", x: Gc ? Gc.x : c.lon, y: Gc ? Gc.y : c.lat, z: zcP, showscale: false, hoverinfo: "skip", autocontour: false,
        contours: { start, end, size: lv.step, coloring: "none", showlabels: !!cs.labels,
          labelfont: { size: 10, color }, labelformat: `.${decimalsOf(lv.step)}f` },
        line: { color, width: cs.width, dash, smoothing: cs.smooth ? 1.1 : 0 },
      });
      if (cs.dashNeg && lv.start < 0 && lv.end > 0) {
        traces.push(mk(lv.start, -lv.step, "dash"));  // levels are multiples of step, so -step is the last negative one
        traces.push(mk(0, lv.end, "solid"));
      } else traces.push(mk(lv.start, lv.end, cs.dashNeg && lv.end < 0 ? "dash" : "solid"));
    }
    const ci = $("#c-info");
    if (ci && lv) ci.innerHTML = `A line every <b>${fmtLevel(lv.step, lv.step)}${cu ? " " + esc(cu) : ""}</b>, from ${fmtLevel(lv.start, lv.step)} to ${fmtLevel(lv.end, lv.step)} (${lv.count} lines).`;
  }
  const geo = await coastlines(Math.max(box[1] - box[0], box[3] - box[2]) > 200 ? "110m" : "50m");
  const line = (g, color, width) => traces.push({ type: "scatter", mode: "lines", ...pline(g.x, g.y), hoverinfo: "skip", showlegend: false, line: { color, width } });
  if (geo && ms.borders && geo.borders) line(geo.borders, c ? "rgba(20,33,61,.3)" : "rgba(20,33,61,.5)", 0.6);
  if (geo && ms.coast) line(geo, ms.coastColor !== "auto" ? ms.coastColor : c ? "rgba(20,33,61,.6)" : INK, c ? 0.7 : 1);  // lighter under contours
  if (rob) {
    const gl = { x: [], y: [] }, seg = (pts) => { pts.forEach(([a, b]) => { const [x, y] = pr.fwd(a, b); gl.x.push(x); gl.y.push(y); }); gl.x.push(null); gl.y.push(null); };
    const lats = Array.from({ length: 73 }, (_, i) => -90 + i * 2.5), lons = Array.from({ length: 73 }, (_, i) => -180 + i * 5);
    if (ms.grid) {
      const sp = Math.max(box[1] - box[0], box[3] - box[2]), dg = sp > 200 ? 30 : sp > 60 ? 10 : 5;
      for (let a = -180 + dg; a < 180; a += dg) seg(lats.map((b) => [a, b]));
      for (let b = -90 + dg; b < 90; b += dg) seg(lons.map((a) => [a, b]));
      traces.push({ type: "scatter", mode: "lines", x: gl.x.slice(), y: gl.y.slice(), hoverinfo: "skip", showlegend: false, line: { color: "rgba(20,33,61,.35)", width: 0.5, dash: "dot" } });
      gl.x.length = 0; gl.y.length = 0;
    }
  }
  const sel = P.sel, shapes = [];
  if (geo?.land) {  // land over sea, below the field
    const key = `${ms.proj}|${geo.res}`;
    LANDPATH[key] ??= geo.land.flatMap(unwrapRing).map((ring) => `M${ring.map(([a, b]) => { const [x, y] = pr.fwd(a, b); return `${x.toFixed(2)},${y.toFixed(2)}`; }).join("L")}Z`).join("");
    shapes.push({ type: "path", xref: "x", yref: "y", layer: "below", path: LANDPATH[key], fillcolor: BASE.land, line: { width: 0 } });
  }
  if (rob) {  // everything outside the globe is covered in the card colour, and the globe gets a thin edge
    const up = Array.from({ length: 73 }, (_, i) => -90 + i * 2.5);
    const edge = [...up.map((b) => pr.fwd(-180, b)), ...up.map((b) => pr.fwd(180, -b))].map(([a, b]) => `${a.toFixed(3)},${b.toFixed(3)}`).join("L");
    shapes.push({ type: "path", xref: "x", yref: "y", layer: "above", path: `M-999,-999L999,-999L999,999L-999,999ZM${edge}Z`, fillcolor: css("--surface-1"), line: { width: 0 } },
      { type: "path", xref: "x", yref: "y", layer: "above", path: `M${edge}Z`, fillcolor: "rgba(0,0,0,0)", line: { color: css("--border-strong"), width: 1 } });
  }
  const selXY = sel?.kind === "point" ? pr.fwd(sel.lon, sel.lat) : null;
  if (selXY) traces.push({ type: "scatter", mode: "markers", x: [selXY[0]], y: [selXY[1]], hoverinfo: "skip", showlegend: false,
    marker: { symbol: "circle", size: 13, color: "rgba(0,0,0,0)", line: { width: 3, color: "#ffffff" } } },
    { type: "scatter", mode: "markers", x: [selXY[0]], y: [selXY[1]], hoverinfo: "skip", showlegend: false,
      marker: { symbol: "circle", size: 7, color: css("--st-failed") } });
  if (sel?.kind === "area") {
    const [a0, a1, b0, b1] = sel.box;
    const rect = (x0r, x1r) => ({ xref: "x", yref: "y",
      ...(rob ? { type: "path", path: (() => { const r = projRing(pr, [x0r, x1r, b0, b1]); return `M${r.x.map((q, i) => `${q.toFixed(3)},${r.y[i].toFixed(3)}`).join("L")}Z`; })() }
        : { type: "rect", x0: x0r, x1: x1r, y0: b0, y1: b1 }),
      line: { color: "#ffffff", width: 2.5 }, fillcolor: "rgba(255,255,255,0.12)" });
    if (a0 <= a1) shapes.push(rect(a0, a1)); else shapes.push(rect(a0, 180), rect(-180, a1));  // across the dateline
    shapes.filter((r) => r.fillcolor === "rgba(255,255,255,0.12)").forEach((r) => shapes.push({ ...r, line: { color: INK, width: 1, dash: "dot" }, fillcolor: "rgba(0,0,0,0)" }));
  }

  const [x0, x1, y0, y1] = rob ? projBox(pr, box) : box;
  // no ticks or frame around the map (the card gives the thin border); degrees only with the grid
  const m = labels ? { l: 44, r: 14, t: 10, b: 86 } : rob ? { l: 8, r: 8, t: 8, b: 66 } : { l: 0, r: 0, t: 0, b: 66 };
  const w = el.clientWidth || 900;
  const h = Math.round(Math.min(720, Math.max(260, (w - m.l - m.r) * ((y1 - y0) / (x1 - x0)) + m.t + m.b)));
  // values on cities, highs and lows: text with a white halo (style.css), placed from the most important, without overlaps
  const kx = (w - m.l - m.r) / (x1 - x0), taken = [];
  const free = (x, y, dx, dy) => {
    if (x < x0 + 22 / kx || x > x1 - 22 / kx || y < y0 + 16 / kx || y > y1 - 16 / kx) return false;
    if (taken.some(([a, b, p, q]) => Math.abs(a - x) * kx < (p + dx) / 2 && Math.abs(b - y) * kx < (q + dy) / 2)) return false;
    taken.push([x, y, dx, dy]); return true;
  };
  const text = (pts, font, pos, mode = "text", marker) => pts.length && traces.push({ type: "scatter", mode, x: pts.map((q) => q.x), y: pts.map((q) => q.y), text: pts.map((q) => q.t),
    textposition: pos, textfont: { family: css("--display"), ...font }, ...(marker ? { marker } : {}), cliponaxis: true, hoverinfo: "skip", showlegend: false });
  if (ms.centres) {
    const isP = (v) => v === "msl" || v === "z";
    const src = c && isP(c.var) ? [zc, c.lon, c.lat] : isP(d.var) && !scaleOnly() ? [zf, d.lon, d.lat] : null;
    if (src) {
      const wide = x1 - x0 > 200, pts = [];
      for (const e of highsLows(...src, wide ? 12 : 7)) {
        const [x, y] = pr.fwd(e.lon, e.lat);
        if (pts.length < (wide ? 12 : 10) && free(x, y, 44, 44)) pts.push({ x, y, t: `<b>${e.kind}</b>`, k: e.kind, v: Math.round(e.v) });
      }
      for (const [k, col] of [["H", "#0d4aa8"], ["L", "#c23a28"]]) {
        const q = pts.filter((e) => e.k === k);
        text(q, { size: 22, color: col }, "middle center");
        text(q.map((e) => ({ ...e, t: `<br><br>${e.v}` })), { size: 10.5, color: col }, "middle center");
      }
    }
  }
  if (ms.cities) {
    const pick = gridPick(d.lon, d.lat), pts = [], cs_ = stepForCount(lo, hi, 20);
    for (const [name, la, lo_] of CITIES) {
      const g = pick(lo_, la), v = g && zf[g[0]][g[1]];
      if (v == null) continue;
      const [x, y] = pr.fwd(lo_, la);
      if (free(x, y, 64, 42)) pts.push({ x, y, t: `<b>${fmtLevel(v, cs_).replace("-", "−")}</b>`, name });
    }
    text(pts, { size: 14, color: INK }, "middle center");
    text(pts.map((q) => ({ ...q, t: `<br><br>${esc(q.name)}` })), { family: css("--sans"), size: 10, color: INK }, "middle center");
  }
  const span = Math.max(x1 - x0, y1 - y0), dt = span > 200 ? 30 : span > 60 ? 10 : 5;
  const axis = (range, suffix) => ({ range, showgrid: labels, gridcolor: "rgba(127,127,127,.45)", griddash: "dot", dtick: dt,
    layer: "above traces", ticksuffix: suffix, zeroline: false, showline: false, showticklabels: labels, ticks: "", tickfont: { size: 11 } });
  // while playing, the old picture fades into the new one
  const old = P.playing && !matchMedia("(prefers-reduced-motion: reduce)").matches ? el.querySelector(".heatmaplayer image")?.cloneNode(true) : null;
  Plotly.react(el, traces, baseLayout({
    height: h, showlegend: false, margin: m, uirevision: `${ms.region}|${ms.proj}|${P.viewRev}`, dragmode: "zoom", shapes,
    paper_bgcolor: css("--surface-1"), plot_bgcolor: BASE.sea,
    xaxis: axis([x0, x1], "°"), yaxis: { ...axis([y0, y1], "°"), scaleanchor: "x" },
  }), { ...PCFG, displayModeBar: "hover", modeBarButtonsToRemove: [...PCFG.modeBarButtonsToRemove, "toImage"] });
  P.drawn = true;
  const img = old && el.querySelector(".heatmaplayer image");
  if (img && img.getAttribute("width") === old.getAttribute("width")) {
    img.parentNode.appendChild(old);
    old.animate([{ opacity: 1 }, { opacity: 0 }], { duration: 450, easing: "ease-in-out", fill: "forwards" }).onfinish = () => old.remove();
  }
  const when = $("#m-date");
  if (when) when.innerHTML = (([a, b]) => `<b>${esc(a)}</b><span>${[b, day != null ? `day ${day}` : ""].filter(Boolean).map(esc).join(" · ")}</span>`)(fmtValid(t).split(", "));
  onClick(el, (ev) => {
    if (P.drawing) return;
    const pt = ev.points.find((p) => p.data.meta === "fill") || ev.points[0];
    if (!pt || !isFinite(+pt.x) || !isFinite(+pt.y) || !pr.inside(+pt.x, +pt.y)) return;
    const [plon, plat] = pr.inv(+pt.x, +pt.y);
    setPoint(Math.round(plat * 100) / 100, Math.round(plon * 100) / 100, null);
  });
  el.removeAllListeners?.("plotly_relayout");
  el.on("plotly_relayout", (ev) => {  // in "draw a box" mode the zoom rectangle becomes the averaging area
    if (!P.drawing) return;
    const xr = [ev["xaxis.range[0]"], ev["xaxis.range[1]"]], yr = [ev["yaxis.range[0]"], ev["yaxis.range[1]"]];
    if ([...xr, ...yr].some((q) => q == null)) return;
    P.drawing = false; P.viewRev++;
    setArea(lonLatBox(pr, Math.min(...xr), Math.max(...xr), Math.min(...yr), Math.max(...yr)), "your box");
  });
  $("#m-hint").textContent = P.drawing ? "Drag a box over the area to average" : "Click anywhere for the time series";
  $("#m-frame").classList.toggle("drawing", P.drawing);
  drawSeries();
}

const LANDPATH = {}, GEO = {};
// A ring that crosses the dateline becomes two rings, one per side of the map; one that goes round the pole is closed along it.
function unwrapRing(ring) {
  let off = 0, crossed = false;
  const u = ring.map(([a, b], i) => {
    const d = i ? a - ring[i - 1][0] : 0;
    if (d > 180) { off -= 360; crossed = true; } else if (d < -180) { off += 360; crossed = true; }
    return [a + off, b];
  });
  if (!crossed) return [ring];
  if (off) {
    const out = [], pole = ring[0][1] < 0 ? -90 : 90;
    ring.forEach((q, i) => { const p0 = ring[i - 1]; if (p0 && Math.abs(q[0] - p0[0]) > 180) { const e = p0[0] > 0 ? 180 : -180; out.push([e, p0[1]], [e, pole], [-e, pole], [-e, q[1]]); } out.push(q); });
    return [out];
  }
  const part = (sh) => u.map(([a, b]) => [Math.max(-180, Math.min(180, a + sh)), b]);
  return [0, 360, -360].map(part).filter((r) => r.some(([a]) => Math.abs(a) < 180));
}
// Coastlines, land polygons and country borders at one resolution ("110m" for the globe, "50m" closer in).
async function coastlines(res) {
  if (GEO[res]) return GEO[res];
  let topo = null;
  for (const u of [`/static/vendor/countries-${res}.json`, `https://cdn.jsdelivr.net/npm/world-atlas@2.0.2/countries-${res}.json`, "/static/vendor/land-110m.json"]) {
    try { const r = await fetch(u); if (r.ok) { topo = await r.json(); break; } } catch { /* next source */ }
  }
  if (!topo) return null;
  const flat = (mesh) => {
    const x = [], y = [];
    for (const line of mesh.coordinates) {
      for (let i = 0; i < line.length; i++) {
        if (i && Math.abs(line[i][0] - line[i - 1][0]) > 180) { x.push(null); y.push(null); }
        x.push(line[i][0]); y.push(line[i][1]);
      }
      x.push(null); y.push(null);
    }
    return { x, y };
  };
  const land = [];
  const add = (g) => { if (!g) return; if (g.type === "Polygon") land.push(...g.coordinates); else if (g.type === "MultiPolygon") g.coordinates.forEach((q) => land.push(...q)); };
  const ft = topojson.feature(topo, topo.objects.land);
  (ft.features || [ft]).forEach((f) => add(f.geometry));
  GEO[res] = { res, land, ...flat(topojson.mesh(topo, topo.objects.land)),
    borders: topo.objects.countries ? flat(topojson.mesh(topo, topo.objects.countries, (a, b) => a !== b)) : null };
  return GEO[res];
}

function downloadMap() {
  const P = S.preview, el = $("#p-map");
  if (!P.dFill || !el.data) return;
  const t = (P.dFill.times[P.dFill.time_index] || "").slice(0, 10);
  Plotly.downloadImage(el, { format: "png", width: 1800, height: Math.round(1800 * (el.clientHeight / el.clientWidth)),
    filename: `${S.detail.expid}_${P.fill.var}${P.fill.level ?? ""}_${t}_m${P.member}${P.cont.var ? `_${P.cont.var}${P.cont.level ?? ""}` : ""}` });
}

// ------------------------------------------------------------------ time series: a point or an area average
const AREAS = { ...REGIONS, Arctic: [-180, 180, 66.5, 90] };
const fmtBox = ([a0, a1, b0, b1]) => `${fmtLat(b0)} – ${fmtLat(b1)}, ${fmtLon(a0)} – ${fmtLon(a1)}`;

function setPoint(lat, lon, name) {
  const P = S.preview;
  P.seriesKind = "point";
  P.sel = P.lastSel.point = { kind: "point", lat, lon, name };
  loadSeries();
}
function setArea(box, name) {
  const P = S.preview;
  P.seriesKind = "area";
  P.sel = P.lastSel.area = { kind: "area", box, name };
  loadSeries();
}

// Place search: Open-Meteo geocoding, called from the browser; only the typed text is sent.
let geoTimer = null, geoCtl = null;
function hideResults() { $("#m-results")?.classList.remove("open"); }
function showResults(list, msg) {
  const P = S.preview, box = $("#m-results");
  P.geo = list || [];
  box.innerHTML = msg ? `<div class="sr-msg">${esc(msg)}</div>` : P.geo.length
    ? P.geo.map((r, i) => `<button type="button" data-i="${i}" role="option"><b>${esc(r.name)}</b><span>${esc([r.admin1, r.country].filter(Boolean).join(", "))}${r.coords ? "" : ` · ${fmtLat(r.latitude)}, ${fmtLon(r.longitude)}`}</span></button>`).join("")
    : `<div class="sr-msg">No place found.</div>`;
  box.classList.add("open");
}
function onSearchInput(e) {
  const q = e.target.value.trim();
  clearTimeout(geoTimer);
  const m = q.match(/^(-?\d+(?:\.\d+)?)\s*[,;\s]\s*(-?\d+(?:\.\d+)?)$/);
  if (m && Math.abs(+m[1]) <= 90 && Math.abs(+m[2]) <= 180) {
    showResults([{ name: `${fmtLat(+m[1])}, ${fmtLon(+m[2])}`, latitude: +m[1], longitude: +m[2], coords: true, country: "coordinates" }]);
    return;
  }
  if (q.length < 2) { hideResults(); return; }
  geoTimer = setTimeout(async () => {
    geoCtl?.abort(); geoCtl = new AbortController();
    try {
      const r = await fetch(`https://geocoding-api.open-meteo.com/v1/search?name=${encodeURIComponent(q)}&count=6&language=en&format=json`, { signal: geoCtl.signal });
      if (!r.ok) throw new Error(String(r.status));
      showResults((await r.json()).results || []);
    } catch (err) {
      if (err.name !== "AbortError") showResults(null, "Place search is unavailable. Type coordinates (e.g. 45.07, 7.69) or click the map.");
    }
  }, 300);
}
function pickPlace(r) {
  hideResults();
  const name = r.coords ? null : [r.name, r.country].filter(Boolean).join(", ");
  if (!r.coords) $("#m-search").value = r.name;
  setPoint(r.latitude, r.longitude, name);
}

async function loadSeries() {
  const P = S.preview, v = S.detail, sel = P.sel;
  if (!sel || !P.start) return;
  P.seriesLoading = true; P.seriesErr = null;
  drawMap(); drawSeries();
  const q = new URLSearchParams({ exp: v.expid, var: P.fill.var, start: P.start });
  if (P.fill.level != null) q.set("level", P.fill.level);
  if (sel.kind === "point") { q.set("lat", sel.lat); q.set("lon", sel.lon); }
  else { const [a0, a1, b0, b1] = sel.box; q.set("lon0", a0); q.set("lon1", a1); q.set("lat0", b0); q.set("lat1", b1); }
  const key = q.toString(); P.seriesKey = key;
  let res = null, err = null;
  try { res = await api(`/api/series?${q}`); } catch (e) { err = e.message; }
  if (S.preview !== P || P.seriesKey !== key) return;  // a newer request superseded this one
  P.series = res; P.seriesErr = err; P.seriesLoading = false;
  if (res) { res.level = P.fill.level; res.sel = sel; res.var = P.fill.var; }
  drawSeries();
  $("#m-series")?.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

function onSeriesClick(e) {
  const P = S.preview;
  const b = e.target.closest("button");
  if (!b) return;
  if (b.dataset.smode) { P.st.seriesMode = b.dataset.smode; saveStyle(); drawSeries(); return; }
  if (b.dataset.kind) {
    P.seriesKind = b.dataset.kind; P.drawing = false;
    P.sel = P.lastSel[P.seriesKind];
    P.series = null;
    if (P.sel) loadSeries(); else drawMap();
    return;
  }
  if (b.dataset.area) { setArea(AREAS[b.dataset.area], b.dataset.area); return; }
  if (b.dataset.act === "draw") { P.drawing = !P.drawing; drawMap(); return; }
  if (b.dataset.act === "view") {
    const fl = $("#p-map")._fullLayout;
    if (!fl) return;
    const [x0, x1] = fl.xaxis.range, [y0, y1] = fl.yaxis.range;
    setArea(lonLatBox(projOf(), Math.min(x0, x1), Math.max(x0, x1), Math.min(y0, y1), Math.max(y0, y1)), "the visible map");
    return;
  }
  if (b.id === "s-close") { P.sel = null; P.lastSel[P.seriesKind] = null; P.series = null; drawMap(); }
}

function seriesTop() {
  const P = S.preview;
  const kinds = seg("kind", [["point", "At a point"], ["area", "Area average"]], P.seriesKind).replace(/data-v=/g, "data-kind=");
  let tools;
  if (P.seriesKind === "point") tools = `<span class="s">Click the map, or use “Find a place” above it.</span>`;
  else {
    const curName = P.sel?.kind === "area" ? P.sel.name : null;
    tools = `<div class="chips-sel">${Object.keys(AREAS).map((a) => `<button type="button" data-area="${esc(a)}" aria-pressed="${a === curName}">${esc(a)}</button>`).join("")}</div>
      <button type="button" data-act="draw" class="${P.drawing ? "primary" : ""}">${P.drawing ? "Drag on the map… (click to cancel)" : "Draw a box"}</button>
      <button type="button" data-act="view">Use the visible map</button>`;
  }
  return `<div class="series-top"><span class="t">Time series</span>${kinds}${tools}</div>`;
}

function drawSeries() {
  const P = S.preview, box = $("#m-series");
  if (!box) return;
  const topSig = JSON.stringify([P.seriesKind, P.drawing, P.sel?.name, P.sel?.box]);
  if (box.dataset.top !== topSig || !$("#s-top")) {
    box.innerHTML = `<div id="s-top"></div><div id="s-body"></div>`;
    box.dataset.top = topSig;
    $("#s-top").innerHTML = seriesTop();
  }
  const body = $("#s-body");
  const sel = P.sel;
  if (!sel) {
    body.dataset.for = "";
    body.innerHTML = `<div class="series-empty">${SVG.pin}<span>${P.seriesKind === "point"
      ? "Pick a point to see how it evolves in every ensemble member."
      : "Pick a region, draw a box on the map or use the visible map area: you get the area-weighted mean of every member."}</span></div>`;
    return;
  }
  const where = sel.kind === "point"
    ? (sel.name ? `in ${esc(sel.name)}` : `at ${fmtLat(P.series?.lat ?? sel.lat)}, ${fmtLon(P.series?.lon ?? sel.lon)}`)
    : `averaged over ${esc(sel.name || "the area")}`;
  const head = (sub) => `<div class="series-head"><span class="t">${esc(varName(P.fill.var))} ${where}</span>
      <span class="s">${sub}</span><span class="spacer"></span>
      ${seg("smode-wrap", [["members", "Members"], ["spread", "Range"], ["boxes", "Boxes"]], P.st.seriesMode).replace(/data-v=/g, "data-smode=")}
      <button type="button" class="ghost" id="s-close" aria-label="Clear the selection">✕</button></div>`;
  if (P.seriesLoading) { body.dataset.for = ""; body.innerHTML = head("loading…") + `<div class="series-empty"><div class="spinner"></div>Reading every member on the HPC…</div>`; return; }
  if (P.seriesErr) { body.dataset.for = ""; body.innerHTML = head("") + `<div class="map-error" style="padding:12px">Could not read the time series: ${esc(P.seriesErr)}</div>`; return; }
  if (!P.series) { body.innerHTML = ""; return; }
  const s = P.series, t = TRANSFORMS[vstyle(s.var).tr] || TRANSFORMS.none;
  const mems = Object.keys(s.members).filter((m) => Array.isArray(s.members[m])).sort(sortMem);
  const vals = mems.map((m) => s.members[m].map((x) => (x == null ? null : t.f(x))));
  const col = (i) => vals.map((r) => r[i]).filter((x) => x != null);
  const mean = s.times.map((_, i) => { const xs = col(i); return xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : null; });
  const u = t.units(s.units && s.units !== "unknown" ? s.units : "");
  const x = s.times.map((tt) => tt.replace(" ", "T"));
  const key = `${JSON.stringify(sel)}|${s.var}|${s.level}|${P.st.seriesMode}|${u}`;
  if (body.dataset.for !== key || !$("#p-series")) {
    const sub = [s.level != null ? `${s.level} hPa` : "", sel.kind === "area" ? `${fmtBox(s.box || sel.box)} · ${s.npoints} grid points, weighted by cos(latitude)` : "",
      `start ${fmtDate(P.start)}`, `${mems.length} member${mems.length === 1 ? "" : "s"}`, u].filter(Boolean).join(" · ");
    body.innerHTML = head(esc(sub)) + `<div class="plot" id="p-series"></div><div class="note">Click a day on the chart to show it on the map.</div>`;
    body.dataset.for = key;
  }
  const muted = css("--text-muted"), accent = css("--st-running");
  const traces = [];
  if (P.st.seriesMode === "spread" && mems.length > 1) {
    const lo = s.times.map((_, i) => Math.min(...col(i))), hi = s.times.map((_, i) => Math.max(...col(i)));
    traces.push({ type: "scatter", mode: "lines", x, y: hi, line: { width: 0 }, hoverinfo: "skip", showlegend: false },
      { type: "scatter", mode: "lines", x, y: lo, line: { width: 0 }, fill: "tonexty", fillcolor: css("--accent-soft"), name: "range of the members", hovertemplate: "range %{y:.1f}<extra></extra>" });
  } else if (P.st.seriesMode === "boxes" && mems.length > 1) {
    const bx = [], by = [];
    x.forEach((xx, i) => vals.forEach((r) => { if (r[i] != null) { bx.push(xx); by.push(r[i]); } }));
    traces.push({ type: "box", x: bx, y: by, name: "members", boxpoints: false, whiskerwidth: 0.6,
      marker: { color: accent }, line: { color: accent, width: 1.2 }, fillcolor: css("--accent-soft"), hoverinfo: "skip" });
  } else {
    mems.forEach((m, k) => { if (m !== P.member) traces.push({ type: "scatter", mode: "lines", x, y: vals[k], name: !traces.length ? "other members" : `m${m}`,
      legendgroup: "others", showlegend: !traces.length, line: { color: muted, width: 1 }, opacity: 0.65, hovertemplate: `m${m}: %{y:.1f}<extra></extra>` }); });
  }
  if (mems.length > 1) traces.push({ type: "scatter", mode: "lines", x, y: mean, name: "ensemble mean", line: { color: css("--text-primary"), width: 2.5 }, hovertemplate: "mean: %{y:.1f}<extra></extra>" });
  if (mems.includes(P.member) && P.st.seriesMode !== "boxes") traces.push({ type: "scatter", mode: "lines+markers", x, y: vals[mems.indexOf(P.member)], name: `member ${P.member} (on the map)`,
    line: { color: accent, width: 2.5 }, marker: { size: 5, color: accent }, hovertemplate: `m${P.member}: %{y:.1f}<extra></extra>` });
  const cur = P.dFill?.times?.[P.dFill.time_index]?.replace(" ", "T");
  Plotly.react($("#p-series"), traces, baseLayout({
    height: 280, margin: { l: 52, r: 16, t: 6, b: 36 }, hovermode: "x unified",
    legend: { orientation: "h", y: 1.04, yanchor: "bottom", x: 0 },
    xaxis: { type: "date", gridcolor: css("--grid"), linecolor: css("--axis") },
    yaxis: { gridcolor: css("--grid"), title: { text: u } },
    shapes: cur ? [{ type: "line", xref: "x", yref: "paper", x0: cur, x1: cur, y0: 0, y1: 1, line: { color: css("--axis"), width: 2, dash: "dot" } }] : [],
  }), { ...PCFG, displayModeBar: false });
  onClick($("#p-series"), (ev) => {
    const i = ev.points[0]?.pointIndex;
    if (i != null && S.preview.dFill) { S.preview.time = i; loadMap(); }
  });
}
