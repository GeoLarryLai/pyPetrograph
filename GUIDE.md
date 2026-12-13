# pyPetrograph

See the [root README](README.md) for what the package does, the under-development warning, and the SegmentEveryGrain / SAM 2.1 note.

v0.0.7: hand-label RGB features → LightGBM area %; mineral-map grain counts; multi-image overlay grain segmentation (PPL + XPL; optional SEG U-Net; shipped N-channel U-Net `grain_unet_ppl-xpl.keras`).

```python
from pyPetrograph import Session, launch_app, check_and_install_packages, build_channel_stack
```

---

## Notebooks

| Notebook | What it does |
|----------|----------------|
| `pyPetrograph_1_rgb_porosity.ipynb` | Wand/polygon pore + grain labels → LightGBM → porosity % with uncertainty |
| `pyPetrograph_2_mineralmap_count.ipynb` | Flat-color mineral maps (legend TIFF) → snap colors → absorb specks → split touching grains → per-class counts with uncertainty |
| `pyPetrograph_3_multimodal_grains.ipynb` | PPL + XPL → physics channels → watershed, optional SEG, optional N-channel U-Net (SAM off) → object table → names → stats |
| `pyPetrograph_4_AMICSworkflow.ipynb` | AMICS legend (OCR names + swatch colors) → BSE threshold clicks + scale line → SEG on BSE (subprocess, optional SAM 2.1 + GrainPlot) → grain sizes a, b, D, ECD → mineral vote from the map → counts, composition figure (grains by mineral + percent bar), per-mineral CSVs, size figures (all grains and per mineral), knolling |

Each multimodal stage starts with `LOAD_SAVED_* = True`. Kernel **never imports TensorFlow**. GrainPlot, the N-channel U-Net, and the montage run in subprocesses of conda `work`.

v0.0.3 (multilayer embed notebook + fake-RGB / 16-ch student) lives in `_archive/old codes/pyPetrograph_v0.0.3/`.

---

## Quick start (RGB)

Typical cell order in `pyPetrograph_1_rgb_porosity.ipynb`:

1. **deps** — `check_and_install_packages()`
2. **imports** — `%matplotlib qt`
3. **Settings** — classes, `image_dir`, method, `n_jobs`
4. **select_images** / **launch_app** — Qt file picker then Label window (both subprocesses)
5. **print_label_summary**
6. **run_feature_preview**
7. **run_train_cell** — `load` | `retrain` (`per_image` | `universal`)
8. **print_train_metrics**
9. **run_predict_cell**

`session.image_dir = Path(".")` → file picker starts in the notebook folder.

---

## Quick start (multimodal)

Edit only the Settings cell in `pyPetrograph_3_multimodal_grains.ipynb` (default: `example_data` AV03 PPL + XPL).

1. Align (auto + tweak window; Axioscan 2% stack is already on one grid — skip auto)
2. Physics channels (`build_channel_stack` → `channels/{stem}_channels.npz`)
3. Outlines: watershed (no training), optional SEG **U-Net** (~26 MB), optional N-channel U-Net (~25 MB, `outputs/models/grain_unet_ppl-xpl.keras`). Leave `USE_SAM2 = False`. SAM refine (~860 MB) is only for finer grain shapes.
4. Object table (grains + leftover pores/cement)
5. k-means + SEG montage labeler
6. LightGBM + overlay + stats

`INIT_UNET` / `TRAIN_UNET` stay False. The notebook loads the shipped N-channel weights when `.trained.json` is present.

---

## Quick start (mineral map)

Edit only the Settings cell in `pyPetrograph_2_mineralmap_count.ipynb` (`IMAGE_DIR`, `LEGEND` name → RGB in legend order, `COLOR_TOL`, `SPECK_PX`, `UNKNOWN_SPECK_PX`, `MIN_GRAIN_PX`, `SPLIT`, `BRIDGE_PX`, `H_MIN`, `NOTCH_SOLIDITY`, `NOTCH_HALVES`, `UNKNOWN_FRAC`, `DISPLAY_RGB`, `N_JOBS`). Call `set_output_dir("outputs")` so files land under `outputs/mineralmap/`.

Workflow figure (repo only, not in the PyPI package): [`image/workflow.png`](image/workflow.png). Far-from-legend colors group into Unknown. A grain is named by its largest known color; Unknown only if Unknown pixels ≥ `unknown_frac` (default 0.95).

1. Legend check (`read_legend_swatches` + `check_legend` against the legend TIFF)
2. Run all images (`process_folder`, one loky worker per image, `LOAD_SAVED` reuses `mineralmap/{stem}_counts.csv`)
3. Preview one overlay + colors grouped into Unknown
4. Stacked share chart

Counts table cells read `n ± √n [n_lo–n_hi]`: Poisson counting error, then the method range (no-split count, min grain size halved / doubled).

---

## Quick start (AMICS)

Edit the Settings cell in `pyPetrograph_4_AMICSworkflow.ipynb`. Leave `LEGEND_PATH`, `BSE_PATH`, `MINERAL_PATH` as `None` for one file window with three labeled rows. The paths you picked last time are filled in (`LOAD_SAVED_FILES`, saved as `outputs/amics/last_files.json`). The threshold window (`BSE_THRESHOLD`) and scale window (`UM_PER_PX`) always open unless you set a number; they start from your saved points / line. With no screen, set those values in Settings. Grains on blank map are Unmapped (`UNMAPPED_FRAC`): dropped from counts, CSVs, and knolling, kept in `minerals.geojson`. Files go to `outputs/amics/{sample}/{sample}_*`.

1. Legend: OCR names + swatch colors; fix misreads in `LEGEND_EDIT`
2. BSE: click epoxy / holes (threshold), draw the scale line, SEG outlines (`USE_SAM2`, `EDIT_GRAINS`), size metrics (a, b, D = √(a·b), ECD = √(4A/π)) and size figures
3. Minerals: name unlisted map colors in `EXTRA_LEGEND` (then `AUTO_MATCH_COLORS` keeps exact colors, pairs the rest with unused legend names over the whole set within `MATCH_MAX_DIST`, gives any colored leftover its nearest mineral name, and prints the list), overlay, majority vote per grain (skip `SKIP_NAMES`), Unmapped grains outlined in cyan and dropped, mixed grains circled, counts, composition figure (`{sample}_composition.png`: grains painted by mineral, stacked percent-of-grains bar)
4. Outputs: counts CSV, one CSV per mineral, knolling image

---

## Package structure

```
pyPetrograph/
  __init__.py
  common/          # constants, paths, Session, Label UI, notebook runners
  image_processing/ # Y-norm, feature stack, fractions, colors
  labeling_ml/     # polygons, LightGBM train/predict, joblib
  align/           # Scene, register, lineup window; embed.py is an optional extra
  fuse/            # extinction sine fit, channel stack, tiles, Axioscan helpers
  objects/         # watershed, N-ch U-Net worker, GrainPlot, table, cluster, classify, stats
  mineral_map/     # legend snap, speck absorb, colour regions + bridge / h-maxima / notch split, grain table, counts with uncertainty, parallel driver
  amics/           # legend OCR, BSE threshold / scale pop-ups, SEG-on-BSE worker, axes, mineral vote, CSV / GeoJSON, knolling
```

---

## File layout

Original images stay put. Default: beside each image `labels/` + `predictions/` + `align/` + `channels/` + `objects/` + `mineralmap/`; models at the project `models/`. `set_output_dir("outputs")` moves all of those under `outputs/` (demo notebooks).

```
{notebook_dir}/
  models/{stem}_model.joblib
  models/universal_model.joblib
  models/seg_model_smooth_labels.keras   # shipped SEG RGB U-Net
  models/sam2.1_hiera_large.pt
  models/grain_unet_{channel_set}.keras
  models/grain_unet_{channel_set}.keras.norm.json
  models/grain_unet_{channel_set}.keras.trained.json  # skip retrain when present
  models/object_model_{channel_set}.joblib

{image_folder}/
  labels/{stem}_polygons.geojson
  labels/{stem}_session.json
  labels/{stem}_labels.png              # figure export only
  labels/{stem}_grains.geojson         # GrainPlot (do not overwrite mineral polygons)
  labels/{stem}_grains_mask.png
  align/{stem}_align.json
  channels/{stem}_channels.npz
  channels/{stem}_channels.json
  channels/{stem}_channels_preview.png
  objects/{stem}_objects.csv
  objects/{stem}_objects_mask.png
  objects/{stem}_object_labels.json
  objects/{stem}_classes.csv
  objects/{stem}_classes_rgb.png
  objects/{stem}_stats.csv
  predictions/{stem}_pred.png
  predictions/{stem}_pred_rgb.png
  predictions/{stem}_confidence.npy
  predictions/{stem}_fractions.csv
  mineralmap/{stem}_grains.csv          # one row per grain: class, area, shape, frac_{class}
  mineralmap/{stem}_grains.geojson      # polygons, property "class" = legend name
  mineralmap/{stem}_class_rgb.png       # overlay preview
  mineralmap/{stem}_counts.csv          # per-class counts with uncertainty
  mineralmap/{stem}_unlisted.csv        # colors grouped into Unknown (audit)
  mineralmap/all_counts.csv             # all images stacked
```

No `cache/` folder. RGB cache = RAM only until kernel restart.

---

## Channel recipe (stage 2)

Adapts to the layers present; a missing layer is skipped, never faked. `channel_set_id` (e.g. `ppl-xplfit-bse`) names the U-Net so a model is only applied to a matching stack.

- primary photo (`ppl`, else `bright`): Y-normalized RGB
- XPL: ≥3 angles → `xpl_max`, `xpl_amp`, `xpl_phi_cos`, `xpl_phi_sin` + mean RGB; one photo → raw `xpl_r/g/b`
- `bse` gray when present
- extras off by default: texture maps, autoencoder field (`align/embed.py`)

---

## Outlines (stage 3)

- **Watershed** — no training; edge map = z-scored Sobel per channel.
- **N-channel U-Net** — copy SEG RGB weights; first conv gets primary RGB kernels; other channels start small-random. Train on a SEG / GrainPlot mask. Demo ships `outputs/models/grain_unet_ppl-xpl.keras` (~25 MB); skip train when `.trained.json` exists. Subprocess; pyarrow blocked (TF 2.21 SIGSEGV).
- **GrainPlot** — click add / D delete / M merge. Same files as the PPL tutorial: `labels/{stem}_grains.geojson` + `_grains_mask.png`.

---

## Objects (stages 4–6)

One table row per GrainPlot grain, plus leftover blobs (`kind=leftover`). k-means → montage (click a crop; Shift-click names the group) → LightGBM on named rows → every object named. Stats: area % per class, porosity / cement / matrix, IGV, QFL when those names exist, Folk & Ward if `PX_PER_UM` is set.

---

## Label UI (RGB notebook)

**Important (Cursor / VS Code Jupyter):** a Matplotlib GUI *inside* the kernel often **kills the kernel**. `launch_app(session)` starts a **separate Python process** (QtAgg; `pip install PySide6-Essentials`).

Save writes `{stem}_polygons.geojson` + `{stem}_session.json`. Train/reload rasterizes from polygons. Settings cell is the source of truth for `y_target`, DPI, method, feature toggles — never read/written from `session.json`.

---

## Features (RGB train / predict)

Per-pixel toggles. Training uses full working resolution. RGB train toggles stay **default-off** in constants. If every toggle is off, train/predict falls back to RGB. Lighting = Y-norm, not a channel. Skip whole-image GLCM heatmap and 2D-CWT.

Retrain: stratified k-fold CV (default 5), then fit on all labeled pixels. Predict uses `DEFAULT_SURE_PROBA = 0.8`.

---

## Main API (multimodal)

| Function | Role |
|----------|------|
| `Scene` / `launch_align` / `save_scene` / `load_scene` | Lineup |
| `add_axioscan_layers` / `axioscan_scale_folder` | Zeiss 02-scale / 25-scale folders |
| `build_channel_stack` / `save_channel_stack` / `load_channel_stack` | Physics channels |
| `run_channel_preview` | Inline channel grid |
| `run_watershed` / `init_grain_unet` / `train_grain_unet` / `predict_grain_unet` | Outlines |
| `launch_grain_qc` / `load_grain_qc` / `load_grain_mask` | GrainPlot (`interactive=False` writes grains without a window) |
| `ensure_seg_weights` | Download SEG U-Net (~26 MB). Pass `sam2=True` only if you want the ~860 MB SAM 2.1 weights |
| `compare_outlines` | Watershed \| SEG / QC \| N-channel U-Net (process order) |
| `build_object_table_from_stack` | One row per object |
| `cluster_objects` / `launch_montage_labeler` | Group and name |
| `train_object_classifier` / `predict_object_classes` / `save_classes` | LightGBM names |
| `compute_object_stats` | Area % / QFL / Folk & Ward |
| `launch_ppl_grain_qc` | Alias for the PPL tutorial |
| `embed_scene` | Optional extra channel source (not the spine) |

---

## Main API (mineral map)

| Function | Role |
|----------|------|
| `read_legend_swatches` / `legend_from_image` / `check_legend` | Swatches from image; build a legend dict (names given in order, or `swatch_1..N`); compare with a typed dict |
| `snap_to_legend` | Pixel colors → class codes (0 background, 1..K legend; far colors → Unknown) + remap audit table |
| `absorb_specks` / `absorb_class_specks` / `label_grains` | Specks under 30 px; Unknown/black under 50 px; grain = one connected blob of one legend colour (colour change = boundary; black is a gap, enclosed black filled, standalone black = Unknown grain); same-colour touching grains split at thin bridges (`bridge_px`), distance-map necks (`h_min`), and deep notches when both halves are compact (`notch_solidity`, `notch_halves`) |
| `grain_table` / `grains_to_geojson` / `class_rgb` | Class = largest known color; Unknown only if Unknown pixels ≥ `unknown_frac` (default 0.95); polygons; overlay (`display_rgb` optional overrides, default none) |
| `count_grains` / `format_counts` / `pivot_counts` | Counts with Poisson / Wilson / method range; class × image tables |
| `process_image` / `process_folder` | One image; many images in parallel (`load_saved`); forwards `bridge_px`, `h_min`, `notch_solidity`, `notch_halves`, `unknown_frac`, `display_rgb`, `output_dir` |
| `mineralmap_paths` | Output paths for the files above (`output_dir` optional) |
| `set_output_dir` / `get_output_dir` | Optional folder for labels / predictions / models / align / channels / objects / mineralmap. Default is beside each image (unchanged). |

---

## Align

Auto-align uses structure maps (`local_grad` + `local_std` + LBP), not color. Save/reload `{image_folder}/align/{stem}_align.json`. Missing or smaller-coverage BSE is **skipped** (mask), never filled. JSON v1 still loads; optional `angle_deg` for XPL series.

---

## Dependencies

Declared in [`pyproject.toml`](pyproject.toml) (`environment.yml` mirrors it as a conda dev convenience).

| Install | Packages | Used by |
|-------|----------|---------|
| *(core)* | numpy, pillow, matplotlib, scikit-learn, scipy, geopandas, shapely, rasterio, affine, joblib, pandas, lightgbm, scikit-image, rapidocr and onnxruntime (not on Intel Macs with Python 3.14), fastapi, uvicorn | notebooks, legend OCR, browser app (`pypetrograph-app`) |
| dev only: `pip install pytest httpx` | pytest, httpx | test suite |

Notebook pop-up windows: `pip install PySide6-Essentials` (optional, not installed by default).

From PyPI: `pip install pypetrograph`. SegmentEveryGrain (TensorFlow, PyTorch, SAM 2; multimodal U-Net / GrainPlot / montage, optional SAM shape refine — **do not** download the ~860 MB SAM weights unless `USE_SAM2 = True`) is not installed with pyPetrograph: install it into the same env with [its own instructions](https://github.com/zsylvester/segmenteverygrain).

---

## Design notes

- **Memory:** uint8 on disk for labels/preds; RGB working image RAM-only until kernel restart; float32 channels; tiled predict; mineral map: uint32-packed color snap, float32 distance transform, one image per worker, workers return only the counts table.
- **Layout (locked):** notebook-level `models/`; beside image `labels/` + `predictions/` + `align/` + `channels/` + `objects/`.
- **Do not re-derive live code from `_archive/old codes/`** except as a backup snapshot.

---

## License

**pyPetrograph** is licensed under the [GNU Affero General Public License 3.0 or later](LICENSE).
