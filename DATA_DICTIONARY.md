# Data dictionary

## Experimental platform

The grooves were machined with a PHAROS Yb:KGW ultrafast laser at a wavelength of 1030 nm. The calibrated post-objective average power was 5.33 W (5.3333 W in the model) and the focal spot radius was 4.0 µm. Groove depths were measured with a Keyence VK-X3000 confocal microscope.

## Measured grooves

`data/e0_canonical_slots.csv` contains the 693 measured grooves in the study. The `design` block spans the calibration window and supplies target calibration and within-window evaluation grooves. The `ladder` block shifts the process conditions, including along-track pulse pitch, for extrapolation on the three inorganic materials. The strict ladder subset excludes 22 grooves whose process condition appears in the design block for the same material. Its membership is stored in the `strict` column of `data/replay/slot_inputs.csv`.

| Material | Design | Ladder | Strict disjoint ladder |
| --- | ---: | ---: | ---: |
| AlSiC (aluminum–silicon carbide composite) | 115 | 54 | 46 |
| SiC (silicon carbide) | 118 | 79 | 65 |
| ZrO2 (zirconia) | 120 | 80 | 80 |
| CFRP (carbon-fiber-reinforced polymer) | 127 | 0 | 0 |
| **Total** | **480** | **213** | **191** |

| Column | Meaning | Unit | Values or observed range |
| --- | --- | --- | --- |
| `material` | Material family | — | `AlSiC`, `SiC`, `ZrO2`, `CFRP` |
| `block` | Experimental block | — | `design`, `ladder` |
| `session` | Acquisition session identifier | — | Categorical identifier |
| `row_id` | Unique measured groove identifier used by the replay files | — | Text identifier |
| `group_id` | Original processing group identifier within the acquisition data | — | Session-qualified categorical identifier |
| `tau_fs` | Pulse duration | fs | 223–6000 |
| `f_kHz` | Pulse repetition rate | kHz | 2–200 |
| `h_um` | Hatch spacing between adjacent scan lines | µm | 2–10 |
| `v_mm_s` | Scan speed | mm/s | 1–200 |
| `N` | Number of scan passes | passes | Integer values from 1 to 6, stored as decimals |
| `depth_um` | Measured groove depth | µm | 0.018564–90.098622 |
| `dx_um` | Along-track pulse pitch, computed as scan speed divided by repetition rate | µm | 0.015–100 |
| `nonoverlap` | Along-track spacing flag for pitch greater than eight focal spot radii (32 µm) | — | `False`, `True` |
| `in_current_scope` | Inclusion in the study dataset | — | `True` for all released grooves |
| `cond_id` | Shared process condition encoded from `tau_fs`, `f_kHz`, `h_um`, and `v_mm_s` in that order. The pass count is recorded in `N`. | — | Pipe-delimited text |

Within a material, the outer splits group grooves by `cond_id`, keeping the associated scan-pass levels together. Scoring aggregates repeated measurements at the same `cond_id` and `N` where the protocol calls for terminal-point summaries. The strict ladder flag uses the material and `cond_id` to exclude overlap with design conditions.

## Thermal references

`data/material_references.csv` contains one room-temperature reference for each inorganic material family. The kernel uses these values to set thermal reference scales. CFRP uses the empirical-prior extension. The normalization constants are shared across the three references. The columns `source_url`, `role`, and `composition_note` record how each public reference relates to the machined sample.

| Column | Meaning | Unit | Values or observed range |
| --- | --- | --- | --- |
| `material` | Material family used to join the reference to the experiment | — | `AlSiC`, `SiC`, `ZrO2` |
| `reference_state` | Grade and composition of the reference material | — | Text |
| `rho_kg_m3` | Mass density | kg/m³ | 2960–6080 |
| `cp_J_kg_K` | Specific heat capacity at constant pressure | J/(kg·K) | 500–786 |
| `diffusivity_m2_s` | Thermal diffusivity | m²/s | 9.87 × 10⁻⁷–8.59 × 10⁻⁵ |
| `length_nm` | Diffusion length, the square root of diffusivity times reference duration | nm | 0.993479–9.268225 |
| `U_reference_J_m3` | Volumetric sensible heating reference, density times specific heat times reference temperature rise | J/m³ | 2.2594 × 10⁹–3.04 × 10⁹ |
| `F_reference_J_cm2` | The volumetric heating reference times diffusion length, converted to fluence | J/cm² | 0.000302018–0.002156308 |
| `reference_delta_T_K` | Reference temperature rise | K | 1000 |
| `reference_time_s` | Reference time for diffusion | s | 10⁻¹² |
| `absorption_normalization` | Unit absorption normalization for the reference fluence | — | 1 |
| `log_a_ref` | Natural logarithm of the diffusion length expressed in µm | — | −6.91430 to −4.68116 |
| `log_threshold_ref` | Natural logarithm of the reference fluence expressed in J/cm² | — | −8.10503 to −6.13936 |
| `source_url` | Public provenance link | — | URL |
| `role` | Interpretation of the reference in the model | — | Public thermal reference |
| `composition_note` | Relation between the reference grade and the machined sample | — | Text |

The AlSiC-10 entry uses the handbook's A356.2 matrix with 55 vol.% SiC as a reference for the nominal 45 vol.% SiC specimen. [ECSS-E-HB-32-20 Part 5A](https://ecss.nl/wp-content/uploads/handbooks/ecss-e-hb/ECSS-E-HB-32-20_Part5A.pdf)

The SiC entry uses the evaluation for pressureless sintered alpha-SiC. [Munro, 1997, DOI 10.1063/1.556000](https://doi.org/10.1063/1.556000)

The zirconia entry uses a hot-isostatically pressed 3 mol.% yttria-stabilized tetragonal zirconia reference. [Morgan HIPed 3Y-TZP data sheet](https://www.morganthermalceramics.com/media/4500/nilcra-zirconia-hiped-3y-tzp-grade.pdf)
