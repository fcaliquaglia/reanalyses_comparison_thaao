# reanalysis_thaao

A Python framework for comparing in-situ measurements from THAAO (Thule High Arctic Atmospheric Observatory, Greenland) against gridded reanalysis products (CARRA1, CARRA2, ERA5) over the period 2016–2024.

---

## Overview

The pipeline reads raw NetCDF reanalysis files and THAAO observational data, converts and resamples them to common temporal grids, and generates three types of diagnostic plots per variable:

1. **Time series** — overlaid original and resampled data per year
2. **Residuals** — stem plots of (reanalysis − THAAO) differences
3. **Scatter / 2D histograms** — density plots with marginal distributions and linear fit statistics

---

## Repository Structure

```
reanalysis_thaao/
├── main.py                    # Entry point — orchestrates the full pipeline
├── inputs.py                  # All configuration: paths, variables, thresholds, seasons
├── paths.py                   # Cross-platform shared-drive path resolution
├── extract_reanalysis.py      # Standalone extraction tool (run once before main.py)
├── read_funcs.py              # Variable-specific readers and unit conversions
├── read_func_rean.py          # Loads reanalysis data from parquet cache (or builds from NetCDF)
├── read_func_thaao.py         # Loads THAAO observational data (AWS, HATPRO, ceilometer)
├── res_func.py                # Temporal resampling and CBH clear/cloudy flagging
├── plot_func.py               # Three plot types: time series, residuals, scatter
├── plot_tools.py              # Axis formatting, statistical annotations, fit drawing
├── tools.py                   # Shared utilities: YAML loading, derived variables, parquet I/O
└── config/                    # Per-variable YAML configuration files
    ├── temp.yaml
    ├── rh.yaml
    ├── iwv.yaml
    ├── sw_down.yaml   # (and all other variables)
    └── ...
```

---

## Variables

| Group | Variables |
|---|---|
| Meteorological | `temp`, `rh`, `spec_hum`, `iwv`, `windu`, `windv` |
| Shortwave radiation | `sw_down`, `sw_up`, `sw_net`, `alb` |
| Longwave radiation | `lw_down`, `lw_up`, `lw_net` |
| Cloud | `cbh` (cloud base height) |
| Support (not plotted) | `surf_pres`, `dewpt`, `winds`, `windd`, `orog` — loaded as dependencies for derived variables |

Several variables are **derived** rather than read directly:
- `alb` = SW_up / SW_down
- `sw_net` = SW_down − SW_up (for THAAO)
- `lw_net` = LW_down − LW_up (for THAAO)
- `rh` (ERA5) = computed from temperature + dew point via MetPy
- `spec_hum` = computed from dew point + surface pressure via MetPy

---

## Datasets

| Key | Label | Color | Description |
|---|---|---|---|
| `c1` | CARRA1 | red | Copernicus Arctic Regional Reanalysis v1 (3h, 2016–2024) |
| `c2` | CARRA2 | green | CARRA v2 (optional, 2023 only — set `carra2 = True` in `inputs.py`) |
| `e5` | ERA5 | blue | ECMWF ERA5 (1h) |
| `t` | THAAO | black | THAAO AWS VESPA (meteorology), pyranometers/pyrgeometers (radiation) |
| `t1` | HATPRO | orange | THAAO HATPRO microwave radiometer (IWV) |
| `t2` | THAAO-NW | purple | THAAO AWS ECAPAC (wind, surface pressure) |

---

## Data Requirements

### Publicly available datasets (Copernicus CDS)

CARRA1, CARRA2, and ERA5 are freely available from the
[Copernicus Climate Data Store](https://cds.climate.copernicus.eu/).
Download the required variables as NetCDF files and place them under the
corresponding `raw/` folder on your shared drive.

| Dataset | CDS entry | DOI |
|---|---|---|
| CARRA1 | Arctic Regional Reanalysis — `reanalysis-carra` | [10.24381/cds.713858f6](https://doi.org/10.24381/cds.713858f6) |
| CARRA2 | CARRA v2 — `reanalysis-carra2` (optional, 2023 only) | [10.24381/f5effe24](https://doi.org/10.24381/f5effe24) |
| ERA5 | ERA5 hourly data — `reanalysis-era5-single-levels` | [10.24381/cds.143582cf](https://doi.org/10.24381/cds.143582cf) |

### THAAO observational data (request from PI)

The following THAAO datasets are **not publicly archived** and must be requested directly from the observatory PI.

- **Website:** [www.thuleatmos-it.it](https://www.thuleatmos-it.it)
- **PI contact:** Giovanni Muscari — giovanni.muscari@ingv.it

| Instrument | Folder | Variables | Period |
|---|---|---|---|
| AWS VESPA | `Dati_THAAO/thaao_aws_vespa/` | Temperature, RH, surface pressure, dew point | 2017–2024 |
| Pyranometers / pyrgeometers | `Dati_THAAO/thaao_rad/` | SW↓, SW↑, LW↓, LW↑ (30 s) | 2016–2024 |
| HATPRO microwave radiometer | `Dati_THAAO/thaao_hatpro/` | IWV (15 min) | 2016–2024 |
| Vaisala CL51 ceilometer | `Dati_THAAO/thaao_ceilometer/` | Cloud base height (10 min) | 2019–2024 |
| AWS ECAPAC | `Dati_THAAO/thaao_ecapac_aws_snow/` | Wind speed and direction | 2023–2024 |
| VESPA radiometer | `Dati_THAAO/thaao_vespa/` | Integrated water vapour | 2016–2024 |

---

## Data Flow

```
Raw NetCDF (reanalysis)            THAAO observations (NetCDF / CSV / DAT)
        │                                        │
        ▼                                        ▼
  read_func_rean.py              read_func_thaao.py
  (cache to parquet)             (load + QC)
        │                                        │
        └────────────── read_funcs.py ───────────┘
                         (unit conversion,
                          derived variables)
                                │
                                ▼
                           res_func.py
                    (resample to 1h / 3h / 24h)
                                │
                                ▼
                           plot_func.py
                  (time series, residuals, scatter)
                                │
                                ▼
             Output PNGs  →  <shared_drive>/Dati_elab_docs/
                              thaao_reanalysis/THAAO/v{version}/{tres}/
```

Reanalysis data is cached as **Parquet files** (one per variable/dataset/year). On first run, missing parquet files are generated automatically from the raw NetCDF files. Subsequent runs load directly from the cache.

---

## Configuration

### `inputs.py`

All global settings live here:

- `version` — output version string (e.g. `"4.0_carra1"`; the suffix is appended automatically based on `carra2`)
- `carra2` — set `True` to compare against CARRA2 for 2023 only
- `years` — `np.arange(2016, 2025)` (or `[2023]` when `carra2=True`)
- `tres_list` — time resolutions to process: `["original", "24h"]` (overridden to `["original"]` when `carra2=True`)
- `basefol` — dictionary of paths to raw/parquet/output folders on the shared drive
- `min_frac` — minimum data fraction per interval for quality control (default `0.75`)
- `rad_thresh` — radiation threshold below which values are set to NaN (default `5.0 W/m²`)
- `cbh_low_thresh` / `cbh_high_thresh` — cloud base height validity range
- `surf_press_exclusions` — specific date ranges excluded from surface pressure
- `dateranges` — per-variable date ranges matching THAAO instrument availability

### `config/<var>.yaml`

Each variable has a YAML file that specifies:

```yaml
name: temp
label_name: "T"
ref_x_thaao: t        # reference THAAO source
min: -40              # plot axis minimum
max: 20               # plot axis maximum
res_min: -15          # residuals axis minimum
res_max: 15           # residuals axis maximum
uom: "[°C]"
bin_size: 0.5         # 2D histogram bin width
plot_comps:           # components shown in plots
  - c1
  - e5
c1:
  fn: "thaao_c1_2m_temperature_"   # parquet filename prefix
  var_name: "t2m"                   # NetCDF variable name
```

---

## Getting Started

### 1. Install dependencies

```bash
conda env create -f environment.yml
conda activate reanalysis_thaao
```

### 2. Set the shared drive path

Set the `THAAO_SHARED_DRIVE` environment variable to the root of the shared drive
(the directory that contains `Reanalysis/` and `Dati_THAAO/`):

```bash
# macOS / Linux
export THAAO_SHARED_DRIVE="/path/to/shared/drive"

# Windows — set a persistent user variable, then open a new terminal
setx THAAO_SHARED_DRIVE "C:\path\to\shared\drive"
```

### 3. Extract parquet cache (first time only)

Run the extraction tool to pre-build the parquet cache for your target location.
The tool prompts for coordinates interactively, or accepts command-line arguments:

```bash
# Interactive
python extract_reanalysis.py

# Non-interactive (THAAO example)
python extract_reanalysis.py --lat 76.5149 --lon -68.7477 --name THAAO

# Specific datasets only
python extract_reanalysis.py --lat 76.5149 --lon -68.7477 --name THAAO --datasets c1,e5
```

For each dataset the script scans the `raw/` folder, finds the nearest grid point, and
writes one parquet file per variable per year to the `parquets/` folder.
On subsequent runs these files are loaded directly without reprocessing.

### 4. Run the pipeline

```bash
python main.py
```

The script will:
1. Create output directories for each time resolution
2. Iterate over all variables in `list_var`
3. For each variable: read → resample → plot (time series, residuals, scatter)
4. Save all figures as 300 dpi PNGs under the versioned output folder

To process only CARRA2 for 2023, set `carra2 = True` in `inputs.py`.

---

## Output

Figures are saved to:
```
<THAAO_SHARED_DRIVE>/Dati_elab_docs/thaao_reanalysis/THAAO/v{version}/{tres}/
```

Filename conventions:
- `{tres}_{period}_ts_{var}_{year_start}-{year_end}.png`
- `{tres}_{period}_residuals_{var}_{year_start}-{year_end}.png`
- `{tres}_{period}_scatter_{var}_vs_{ref}_{year_start}-{year_end}.png`

---

## Citation

If you use this code, please cite the associated article (submitted):

> Calì Quaglia F., Muscari G., Meloni D., Ciardini V., Di Bernardino A., Di Iorio T.,
> Focardi A., Pace G., Tosco M., di Sarra A. —
> *Multi-variable evaluation of CARRA and ERA5 reanalyses against observations at the
> Thule High Arctic Atmospheric Observatory (THAAO) in Pituffik, Greenland* (submitted).

## Authors

**Filippo Cali' Quaglia** — filippo.caliquaglia@ingv.it

## Collaborators

Angelica Focardi, Monica Tosco

## License

See `LICENSE` for details.

---

## TODO (post-publication)

- [ ] Archive repo on [Zenodo](https://zenodo.org) to obtain a software DOI
- [ ] Add DOI and license badges to the top of this README
- [ ] Update Citation section with journal, year, volume, and article DOI once published

