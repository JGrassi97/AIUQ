# AIUQ visual identity

Direction **Overlap**, chosen on 2026-12-10. This file is the reference for anything with the AIUQ name on it:
the dashboard, the documentation, Compare, Weather, scorecards, figures, slides and the README.

Colours and fonts are in [`tokens.css`](tokens.css); draft logo files are in [`logo/`](logo).

## The idea

AIUQ brings AI models from different developers to the same table and runs them side by side.

- **Message:** *Many models, one picture.*
- **Keywords:** open, plural, friendly.
- **Look:** bright colours on white, round shapes, generous white space.
- **Voice:** welcoming and plain. Explain a term the first time it appears. Say "10 members, 10 days", not
  "the forecast says".

## Logo

Four translucent discs overlapping around a dark core. Where the discs overlap the colour is densest: that is
where the models agree.

The discs stand for "several models", not for four specific families. Do not add a disc when a model is added,
and do not use a disc colour to mean a model (the model colours are a separate set, below).

| File | Use |
|---|---|
| `logo/aiuq-mark.svg` | the mark on white or light backgrounds |
| `logo/aiuq-mark-on-dark.svg` | the mark on ink or dark backgrounds (white core) |
| `logo/aiuq-icon.svg` | favicon and app icon (ink rounded square) |

- **Wordmark:** `aiuq`, lower case, Outfit Bold, letter-spacing −0.01 em, in ink (white on dark). It sits to the
  right of the mark, at a cap height of about 60 % of the mark's height.
- **Product lockups:** mark + **AIUQ** (Outfit Bold) + product name in Figtree, action blue:
  AIUQ Monitor, AIUQ Launcher, AIUQ Compare, AIUQ Weather, AIUQ Store.
- **Clear space:** half the mark's width on every side.
- **Minimum size:** 16 px for the mark alone, 24 px high with the wordmark.
- **Do not:** recolour the discs, reorder them, put the mark on a photo or a map, add a shadow or an outline,
  stretch it.

Status: the three SVG files are the approved draft. Still to do: a wordmark converted to outlines (so the logo
does not depend on an installed font), and PNG exports.

## Colour

### Brand

| Name | Hex | Use |
|---|---|---|
| Ink | `#14213d` | text, dark backgrounds, logo core |
| Azure | `#1e9bff` | logo disc, large fills, illustrations |
| Coral | `#ff6b57` | logo disc, highlights |
| Green | `#36c98e` | logo disc |
| Sunflower | `#ffc233` | logo disc; a fill only, never text on white |
| Action blue | `#1668e3` | buttons, links, focus ring (white text on it) |
| White | `#ffffff` | page background |
| Mist | `#f5f8fc` | page behind white cards in apps; panels inside a card |
| Line | `#e3e8f0` | borders, grid lines |
| Muted text | `#55627a` | captions, axis labels |

Dark theme: page `#14213d`, panels `#1c2c4f`, lines `#2c3d63`, text `#f5f8ff`, muted text `#a9b8d4`, action
`#6fc3ff`.

### One colour per model

Models are told apart **by colour only**. Every model is drawn with a solid line of the same width, so that no
model looks lighter or less important than another. No dashes, no dots, no different markers per model.

| Model | On light | On dark |
|---|---|---|
| AIFS | `#1479f1` | `#4fb2ff` |
| Aurora | `#d5523d` | `#ff8674` |
| NeuralGCM | `#2e9e84` | `#4fd6a8` |
| WeatherNext | `#fc45c7` | `#ff7fd8` |
| ACE | `#c7840d` | `#ffc233` |

- The colour belongs to the model family in every figure, table, chip and legend. Checkpoints of one family
  share its colour; tell them apart with labels or separate panels.
- The five light-background colours have a similar contrast against white (3.1:1 to 4.2:1), which is what gives
  the lines equal visual weight. Do not swap one for a paler or darker shade.
- **Always label lines directly**, at the end of each line, in the line's colour. The set was chosen to stay as
  far apart as possible for colour-blind readers, but with colour as the only difference some pairs come close
  (Aurora and WeatherNext, AIFS and WeatherNext for red-green colour blindness). The label is what makes the
  figure readable for everyone; a legend far from the lines is not enough.
- Keep a fixed order in legends and panels: AIFS, Aurora, NeuralGCM, WeatherNext, ACE.
- The dark-background shades are the same hues, lightened. They have not been checked numerically for
  colour-blind separation.
- A sixth model needs a new colour chosen against these five, and added here first.

### Job states

| State | Text | Background |
|---|---|---|
| Completed | `#0f5a3c` | `#d8f5e8` |
| Running | `#0d4aa8` | `#d9edff` |
| Queued | `#5a3fc4` | `#ebe5fe` |
| Failed | `#a32a1a` | `#ffe1dc` |

State colours are for states only. Always show the state as a word as well.

### Map scales

Two scales cover almost everything. Use them as discrete bands (11 for the diverging one, 9 for the
sequential one).

| Scale | Stops, low to high | Use |
|---|---|---|
| Diverging, azure to coral | `#1668e3` `#1e9bff` `#a9d9ff` `#ffffff` `#ffc2b8` `#ff6b57` `#c23a28` | signed quantities: temperature in °C, anomalies, biases, differences. White sits on zero. |
| Sequential, sky | `#f2f9ff` `#c5e6ff` `#8fcfff` `#4fb2ff` `#1e9bff` `#1668e3` `#14213d` | magnitudes: ensemble spread, wind speed, precipitation, probabilities |

A quantity that fits neither scale gets a new scale defined here before it is used in a figure.

## Typography

| Role | Typeface | Weights |
|---|---|---|
| Titles, wordmark, big numbers | Outfit | 600, 700 |
| Text, labels, tables, figure text | Figtree | 400, 600 |
| Code, job names, config keys | DM Mono | 400, 500 |

All three are open fonts on Google Fonts and can be installed for Matplotlib. Fallback: the system sans-serif.
Sentence case for titles. Numbers in tables and axes use tabular figures.

## Figures

### Lines

- White background, grid lines in Line `#e3e8f0`, axis text in muted text, no top or right frame.
- Comparing models: one solid line per model, **all 2 px wide**, in the model colour, labelled at the end.
- An ensemble of one model: members 1 px in the model colour at 60–70 % opacity, each ending in a small dot;
  the ensemble mean 2.5 px in ink.
- Ensembles of several models in one panel: members 1 px at 35 % opacity, the mean 2 px, all in the model
  colour. Members and means have the same widths for every model.
- A range is shown as a band in the model colour at 15 % opacity, never as an outline.

### Maps

- Filled bands separated by thin white lines (0.5 px). White separators replace black contours of the same
  field.
- A second field over the first (for example geopotential height over temperature) is drawn as ink contours,
  0.6 px, with inline labels.
- Coastlines in ink, 0.4 px. No ticks or frame; a thin Line-coloured border.
- One horizontal colour bar per figure, with the quantity and the unit in the label.
- Panel titles name the model in ink, with a small disc of the model colour before the name.
- Interactive maps (Monitor) may use the weather-bulletin look: a smooth field at 80 % opacity over a light land and
  sea base map, country borders, values on the main cities, H and L centres. Same two scales; bands and plain grid
  cells stay available as options.

### Matplotlib starting point

```python
from matplotlib.colors import LinearSegmentedColormap

MODEL = {"aifs": "#1479f1", "ms-aurora": "#d5523d", "neuralgcm": "#2e9e84",
         "weathernext": "#fc45c7", "ace": "#c7840d"}
INK, LINE, MUTED = "#14213d", "#e3e8f0", "#55627a"
DIVERGING = LinearSegmentedColormap.from_list(
    "aiuq_div", ["#1668e3", "#1e9bff", "#a9d9ff", "#ffffff", "#ffc2b8", "#ff6b57", "#c23a28"], N=11)
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "aiuq_seq", ["#f2f9ff", "#c5e6ff", "#8fcfff", "#4fb2ff", "#1e9bff", "#1668e3", "#14213d"], N=9)
```

## Interface

- Buttons and chips are pills (fully rounded); cards have a 14 px radius.
- One primary button per view, in action blue with white text.
- Light theme is the default; the dark theme uses the dark values above.

## Where to apply it

| Place | File |
|---|---|
| Documentation theme and favicon | `docs/source/_static/aiuq.css`, `docs/source/_static/favicon.svg` |
| Dashboard (Monitor, Launcher) | `tools/dashboard/aiuq_dash/static/style.css` |
| Report and scorecard figures | `tools/report/figstyle.py`, `tools/report/aiuq_report.css` |
| README and documentation figures | `docs/images/extract_readme_data.py` (on the HPC) and `docs/images/readme_figures.py` (draws them) |
| README | badge colours, header |
| Compare | `compare/` (its own repository) |
| Weather | the AIUQ-weather repository |
| Slides | the deck's stylesheet |
