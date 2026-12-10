# Combined melting-point data

This directory builds the four-source melting-point dataset used by every later
stage of the project, together with the graph embeddings restricted to the same
compounds.

## Organization

```text
0_data/
├── README.md
├── 1_combine_data.ipynb               prepare Source 4, combine and curate all sources
├── 2_stereo_cleanup.ipynb             stereo-duplicate analysis and clean-up; final dataset
├── 3_combined_data_analysis.ipynb     descriptive analysis of the sources and the final dataset
├── data_combining_process_diagram.png
├── input_datasets/                    files received from outside this project, used as-is
│   ├── 1_Marimuthu_2025_tmpC.csv
│   ├── 2_Huang_2025_mp.csv
│   ├── 3_Tetko_2016_ochem.parquet
│   ├── 4_Austermeier_2025/    original study files of Source 4
│   │   ├── train_without_data_augmentation/   (used)
│   │   ├── val/                               (coverage check only)
│   │   ├── test_predictions/                  (consensus_without_data_augmentation.csv used)
│   │   └── train_with_data_augmentation/      (not used)
│   └── graph_embeddings/
│       └── combined_data_SingleViews_graph_embeddings.csv.gz
└── outputs/                           everything written by the notebooks
    ├── 4_Austermeier_2025_processed.csv
    ├── combined_data_before_stereo_cleanup.parquet
    ├── multiple_MP_compounds.csv
    ├── combined_data.parquet                    (final dataset)
    ├── stereo_cleanup_audit.csv
    └── combined_data_graph_embeddings.csv.gz    (final dataset compounds only)
```

`input_datasets/` holds only files obtained from outside this project;
`outputs/` holds only files the notebooks write. Rerunning the notebooks never
modifies `input_datasets/`.

`outputs/combined_data.parquet` must stay at this path: every notebook in the
repository locates the project root by looking for it.

## Running the notebooks

Run the notebooks in order, each with a restarted kernel:

| Notebook | Reads | Writes to `outputs/` |
|---|---|---|
| `1_combine_data.ipynb` | the four sources in `input_datasets/` | `4_Austermeier_2025_processed.csv`, `combined_data_before_stereo_cleanup.parquet`, `multiple_MP_compounds.csv` |
| `2_stereo_cleanup.ipynb` | `combined_data_before_stereo_cleanup.parquet`, `input_datasets/graph_embeddings/` | `combined_data.parquet`, `stereo_cleanup_audit.csv`, `combined_data_graph_embeddings.csv.gz` |
| `3_combined_data_analysis.ipynb` | the source files and the saved outputs | nothing |

After changing a source file or a curation rule, rerun notebooks 1 and 2, then
`1_data_split/data_split.ipynb` and the later stages. The data-split notebook
records the SHA-256 of `combined_data.parquet`, and `feature_engineering.ipynb`
stops if the split was made from a different version of the file.

The workflow contains no random operations. With unchanged inputs, code, and
software, rerunning it reproduces the same rows, values, ordering, and audits.
Parquet bytes can still differ across pandas/PyArrow versions because
serialization metadata and compression encodings can change. The current
outputs were produced with Python 3.11.13, pandas 2.3.1, NumPy 2.3.1,
PyArrow 23.0.0, and RDKit 2025.03.6.

![Conceptual combined melting-point workflow](data_combining_process_diagram.png)

The diagram covers `1_combine_data.ipynb` (steps 1–6); its output is the
304,508-compound table before the stereo clean-up. The stereo clean-up in
`2_stereo_cleanup.ipynb` then gives the final 277,134 compounds.

## Input datasets

| Source | File | SMILES field | MP field used | Publication | DOI |
|---:|---|---|---|---|---|
| 1 | `1_Marimuthu_2025_tmpC.csv` | `SMILES` | `tmp/ºC` | *Machine Learning Pipeline for Molecular Property Prediction Using ChemXploreML* | [10.1021/acs.jcim.5c00516](https://doi.org/10.1021/acs.jcim.5c00516) |
| 2 | `2_Huang_2025_mp.csv` | `SMILES` | `Melt_C` | *Multi-Conformation Enhanced Equivariant Graph Neural Network: Advancing Melting Point Prediction Accuracy for Organic Small Molecules* | [10.1021/acsomega.5c04588](https://doi.org/10.1021/acsomega.5c04588) |
| 3 | `3_Tetko_2016_ochem.parquet` | `SMILES` | `Melting Point {measured, converted}` | *The Development of Models to Predict Melting and Pyrolysis Point Data Associated with Several Hundred Thousand Compounds Mined from PATENTS* | [10.1186/s13321-016-0113-y](https://doi.org/10.1186/s13321-016-0113-y) |
| 4 | `4_Austermeier_2025/` | `SMILES` | `MP` (training folds), `exp MP` (test file) | *Prediction of Melting Points of Chemicals with a Data Augmentation-Based Neural Network Approach* | [10.1021/acsomega.5c00205](https://doi.org/10.1021/acsomega.5c00205) |

Files are named `<source label>_<first author>_<year>_<descriptor>`, where the
descriptor identifies the downloaded data (`tmpC`: ChemXplore's `tmp/ºC`
melting-point set; `mp`: the EGNN melting-point set; `ochem`: the PATENTS data
as obtained from OCHEM). The processed Source 4 table written by notebook 1 is
`4_Austermeier_2025_processed.csv`. Source labels are stable integers used
throughout the project (the `Source` column); they refer to the studies above,
not to this project's train/test assignments.

The files were renamed on download. A `source_manifest.csv` in
`input_datasets/` should record, for each source, the original filename and
download location, retrieval date, license, the columns kept, and the SHA-256
of the stored file.

### Graph embeddings

`graph_embeddings/combined_data_SingleViews_graph_embeddings.csv.gz` contains
512-dimensional embeddings precomputed by an external graph model for all
304,508 compounds of `combined_data_before_stereo_cleanup.parquet` (columns
`smiles`, `graph_emb`). The graph model was not trained with MP labels, so the
embeddings do not depend on the data split. `2_stereo_cleanup.ipynb` copies the
rows of the 277,134 final compounds byte-for-byte to
`outputs/combined_data_graph_embeddings.csv.gz`, which
`2_feature_engineering/feature_engineering.ipynb` reads.

## Notebook 1: Source 4 preparation

Source 4 is assembled from the original study files in
`input_datasets/4_Austermeier_2025/` and saved as
`outputs/4_Austermeier_2025_processed.csv`. If that file already exists it is
reused; set `REBUILD_SOURCE4 = True` in the first code cell to rebuild it from
the study files. The saved table is validated either way.

- All ten non-augmented training folds and the experimental `exp MP` values of
  `test_predictions/consensus_without_data_augmentation.csv` are used.
  Prediction columns and the augmented files are not used.
- The ten validation folds are not appended. They are cross-validation
  partitions of the same training pool; a check confirms that they introduce no
  raw SMILES absent from the training-fold union.
- Exact duplicate `SMILES`–`MP` pairs are removed, but different MP values
  reported for the same raw SMILES are kept for the consensus step.
  Canonicalization and MP consensus happen in the combination step.

| Prepared Source 4 | Count |
|---|---:|
| SMILES–MP observations | 19,609 |
| Unique raw SMILES | 19,588 |
| Raw SMILES retaining multiple distinct MPs | 21 |

## Notebook 1: combination and curation

1. Load `SMILES` and the source-specific MP field and assign integer
   `Source` labels 1–4.
2. Parse ChemXplore from the original `tmp/ºC` field. This preserves negative
   signs lost in some `Processed tmp/ºC` values. Numeric values with
   parenthetical uncertainty retain the central value; censored or approximate
   forms such as `<`, `>`, and `≈` are excluded.
3. Convert strict numeric PATENTS intervals to their midpoint. For example,
   `92–93` becomes `MP_reported = 92.5`. Other nonnumeric values are
   excluded.
4. Convert each structure to an RDKit canonical isomeric SMILES and require that
   the canonical result parse successfully a second time.
5. Calculate RDKit average molecular weight with `Descriptors.MolWt` from the
   round-tripped canonical structure.
6. Remove metal-containing structures and structures containing anything other
   than one RDKit molecular fragment. Retain halogen-containing compounds.
7. Remove repeated observations with the same canonical SMILES, numeric MP,
   source label, and source file.
8. Group observations by canonical SMILES and resolve compatible MPs (see
   *MP consensus*).
9. Omit unresolved compounds from the dataset, while retaining their
   observations in the multiple-MP audit.
10. Retain consensus MP values from 0 to 500 °C, inclusive.
11. Retain only structures with `MW < 1000` Da (a value of exactly 1000 Da is
    excluded), and write `combined_data_before_stereo_cleanup.parquet`.

Canonicalization preserves specified stereochemistry. It does not perform
tautomer standardization, neutralization, or salt stripping.

“Multi-component” means that `Chem.GetMolFrags` identifies anything other than
one molecular fragment, commonly represented by a dot in a SMILES. This filter
therefore excludes mixtures, salts, and other disconnected records. Metal
filtering uses the explicit element set in the notebook. F, Cl, Br, I, At, and
Ts are treated as halogens and retained.

All duplicate comparisons, spreads, medians, and quality tiers use parsed,
unrounded numeric MP values. Thus `100` and `100.0` are identical, while nearby
values are not collapsed by decimal rounding.

### PATENTS range clarification

Only a PATENTS interval's midpoint enters the cross-source consensus. The
interval endpoints are not carried forward as replicate observations and do not
directly determine `MP_mean`, `MP_std`, `MP_mad`, `MP_min`, `MP_max`, or
`MP_range`. Those fields are calculated from the accepted processed
observations for the canonical compound. The original PATENTS text remains
available as `MP_raw` only when that observation belongs to a group represented
in the multiple-MP audit.

### MP consensus

For each canonical SMILES:

- one available observation uses `single_measurement`;
- when the complete MP spread is at most 10 °C, all observations are accepted
  and `median_all` is used;
- when the complete spread exceeds 10 °C, a `dominant_cluster` is accepted
  only if it spans no more than 5 °C, contains at least two observations from
  at least two source labels, and represents at least two-thirds of all
  observations;
- otherwise the compound is `unresolved`.

Candidate dominant clusters are prioritized by: (1) greatest number of distinct
sources, (2) greatest number of observations, and (3) smallest spread.

The final `MP` is always the median of the accepted observations; the mean is
reported separately in `MP_mean`. The median is used because it is less
sensitive to a remaining extreme observation and does not assume that repeated
source values form a normally distributed sample.

| `MP_quality` | Meaning |
|---|---|
| `single` | One accepted observation from one source |
| `exact` | Multiple accepted observations with identical numeric MPs |
| `near_exact` | Spread greater than 0 and no more than 1 °C |
| `high_confidence` | Spread greater than 1 and no more than 5 °C |
| `review` | Spread greater than 5 and no more than 10 °C |
| `unresolved` | No acceptable consensus; audit only |

These are agreement tiers, not measurement-accuracy guarantees.

## Notebook 2: stereo clean-up

Sources record stereochemistry inconsistently: EGNN never records it, while
PATENTS and Bradley record it for some compounds. The same structure can
therefore appear once without stereo marks and once with them, and
canonicalization keeps both because they carry different information.
Compounds sharing a non-isomeric SMILES (RDKit `isomericSmiles=False`) form a
stereo group; a compound is *specified* if its isomeric SMILES contains `@`,
`/` or `\`.

Part 1 of the notebook analyses these groups (composition, isotope check, MP
agreement within each category, source evidence, and the effect of merge
tolerances) and writes no files. Part 2 applies the rule:

| Group | Rule |
|---|---|
| A: 1 unspecified + 1 specified | Keep one entry: the PATENTS entry if present, otherwise the stereo-specified entry. Remove both if their MPs differ by more than 10 °C (the consensus agreement threshold). |
| B: 1 unspecified + ≥2 specified | Remove all entries. |
| C: ≥2 specified, no unspecified | Remove all entries. |

All other compounds, including unique stereo-labelled compounds, are unchanged,
and the kept row of a category-A pair keeps its own values. After the clean-up
every non-isomeric SMILES occurs once.

| Clean-up result | Groups | Compounds |
|---|---:|---:|
| A: kept | 26,353 | 26,353 |
| A: removed duplicate | 26,353 | 26,353 |
| A: removed, MPs differ by >10 °C | 59 | 118 |
| B: removed | 250 | 767 |
| C: removed | 66 | 136 |

## Output: `combined_data.parquet`

The final broad-organic, single-component consensus dataset after the stereo
clean-up. Every row has a unique canonical isomeric SMILES and a unique
non-isomeric SMILES, consensus MP from 0–500 °C inclusive, and `MW < 1000` Da.
`combined_data_before_stereo_cleanup.parquet` has the same columns.

| Column | Meaning |
|---|---|
| `SMILES` | Canonical isomeric SMILES validated by an RDKit round trip. |
| `MP` | Median of the accepted MP observations, in °C. |
| `Source` | Sorted unique source labels supporting the accepted consensus, stored as Parquet `list<int8>`. Exact agreement across datasets therefore retains multiple integers. |
| `MP_mean` | Arithmetic mean of accepted MP observations. |
| `MP_std` | Sample standard deviation of accepted observations using `ddof=1`; missing for one observation. |
| `MP_mad` | Median absolute deviation from `MP`. |
| `MP_min` | Minimum accepted MP observation. |
| `MP_max` | Maximum accepted MP observation. |
| `MP_range` | `MP_max - MP_min` for accepted observations. |
| `N_MP_values` | Number of accepted observation rows. Identical values from different sources count separately. |
| `N_distinct_MP` | Number of distinct numeric MPs among accepted observations. |
| `N_sources` | Number of unique source labels supporting the consensus. |
| `MP_quality` | `single`, `exact`, `near_exact`, `high_confidence`, or `review`. |
| `Consensus_method` | `single_measurement`, `median_all`, or `dominant_cluster`. |
| `Has_excluded_values` | Whether observations were excluded when selecting a dominant cluster. |
| `N_excluded_values` | Number of observations excluded from the accepted consensus. |
| `All_MP_range` | Spread across all observations before dominant-cluster exclusions. |
| `ContainsHalogen` | Whether the canonical structure contains F, Cl, Br, I, At, or Ts. |
| `MW` | RDKit average molecular weight; not monoisotopic exact mass. |

`Source` records accepted supporting sources. If an observation is rejected as
an outlier during dominant-cluster selection, its source is not included unless
another accepted observation from that source remains.

### Current result

| Metric | Count |
|---|---:|
| Resolved compounds before final MP/MW filters | 307,386 |
| Removed outside 0–500 °C | 2,704 |
| Removed with `MW >= 1000` after MP filtering | 174 |
| Compounds before the stereo clean-up | 304,508 |
| Removed by the stereo clean-up | 27,374 |
| Final compounds | **277,134** |
| Halogen-containing compounds (final) | 114,268 |
| High-MP compounds (≥250 °C, final) | 21,410 (7.73%) |

The retained MW range is 18.015–997.694 Da.

| Quality | Before stereo clean-up | Final |
|---|---:|---:|
| `single` | 94,754 | 67,910 |
| `exact` | 203,921 | 203,583 |
| `near_exact` | 3,209 | 3,124 |
| `high_confidence` | 2,221 | 2,136 |
| `review` | 403 | 381 |

## Output: `multiple_MP_compounds.csv`

An observation-level audit for canonical compounds with more than one distinct
numeric MP after structure processing. It contains both resolved and unresolved
groups. Exact MP agreement across sources is not included because there is no
numeric disagreement.

| Column | Meaning |
|---|---|
| `SMILES` | Canonical isomeric SMILES shared by the observation group. |
| `MP_reported` | Parsed numeric MP; PATENTS intervals appear as their midpoint. |
| `MP_raw` | Original source text before parsing. |
| `Source` | One integer source label for this observation row. |
| `Source_file` | Input filename containing the observation. |
| `Accepted_for_consensus` | Whether this observation contributed to the accepted consensus. All values are `False` for unresolved groups. |
| `MP_quality` | Accepted quality tier or `unresolved`. |
| `Consensus_method` | `median_all`, `dominant_cluster`, or `unresolved`. |
| `Group_MP_range` | Complete maximum-minus-minimum spread before exclusions. |

The audit is created before the final 0–500 °C and `MW < 1000` filters and
before the stereo clean-up. A resolved group can therefore appear in the audit
without appearing in the final dataset. It is not a complete log of all
exclusions because it contains only compounds with multiple distinct MPs.

| Metric | Count |
|---|---:|
| Observation rows | 23,970 |
| Canonical compounds | 7,519 |
| Unresolved canonical compounds | 340 |

## Output: `stereo_cleanup_audit.csv`

Every member of a stereo group (categories A–C) with its category, source, MP,
the group's MP spread, and the action taken (`kept`, `removed_duplicate`,
`removed_conflict`, `removed_category_B`, `removed_category_C`).
