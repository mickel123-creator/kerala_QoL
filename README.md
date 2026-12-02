# Green Campus Practices and Campus-Related Quality of Life: Analysis Code

Python pipeline that reproduces every analysis block in the Results section of the manuscript
*"Green Campus Practices and Stakeholder Quality of Life in Higher Education Institutions: An Integrated Assessment Framework for Kerala"*
from the survey workbook. One command produces an Excel workbook with all tables and the figures (PNG at 300 dpi and PDF).

> **Manuscript status:** [under review / in preparation: update before publishing]
> **Citation:** [add the full reference or DOI here once available]

---

## Repository contents

| File | Description |
|---|---|
| `green_campus_analysis.py` | Full analysis pipeline (single script) |
| `dataset.xlsx` | Survey data, see [Data](#data) |
| `requirements.txt` | Python dependencies |
| `README.md` | This file |
| `LICENSE` | [add a licence, e.g. MIT for code and CC BY 4.0 for data] |

## Data

`dataset.xlsx` contains three sheets:

| Sheet | Content |
|---|---|
| `Sheet1` | Respondent-level data (**the only sheet the script reads**) |
| `Questions` | Wording of each questionnaire item (GE1 to QL6) |
| `notes` | Short processing notes |

**Variables in `Sheet1`**

- **Identifiers and context:** `SI.NO`, `Institution_ID`, `Institution_Type` (Government / Aided / Private/Self-financing), `District`, `Respondent_Type` (Student / Faculty), `Age`, `Gender`, `Academic_Level`, `Years_of_Association`
- **Questionnaire items (5-point Likert, 1 to 5):** 50 items across ten constructs

| Code | Construct | Items |
|---|---|---|
| GE | Green Energy | 5 |
| WM | Waste Management | 5 |
| WST | Water Management | 5 |
| GM | Green Management & Audit | 5 |
| GI | Green Infrastructure | 5 |
| EA | Environmental Awareness | 5 |
| GG | Greenery & Biodiversity | 5 |
| CS | Campus Cleanliness & Sanitation | 5 |
| ES | Stakeholder Engagement | 5 |
| QL | Campus-related Quality of Life (outcome) | 6 |

Missing item responses are left blank. Reverse-keyed items (`GE4, WM3, WST5, GM2, EA4, GG5, CS5, ES5, QL4`) are stored as collected and recoded (6 − x) inside the script.

**Data availability:** [state exactly what is shared and under what terms. Examples: "The anonymised dataset is included in this repository under CC BY 4.0." or "Data are available from [repository/DOI] / on request from the corresponding author because of ethics-approval restrictions."]

**Ethics and anonymisation:** [one or two sentences: ethics approval reference, consent for data sharing, and what was removed or coarsened to prevent re-identification.]

## Requirements

- Python 3.9 or later (tested on 3.12)
- Packages listed in `requirements.txt` (`pandas`, `numpy`, `scipy`, `statsmodels`, `matplotlib`, `openpyxl`, `semopy`)

```bash
pip install -r requirements.txt
```

`semopy` is required because the path model runs in every execution, not only with `--cfa`.

## Usage

Place `dataset.xlsx` next to the script (or in the working directory) and run:

```bash
python green_campus_analysis.py
```

Or give the path and options explicitly:

```bash
python green_campus_analysis.py dataset.xlsx --out results --boot 5000 --cboot 2000
```

| Argument | Default | Meaning |
|---|---|---|
| `xlsx` | `dataset.xlsx` | Path to the survey workbook |
| `--out` | `results` | Output folder |
| `--boot` | `5000` | Respondent-level bootstrap resamples (mediation) |
| `--cboot` | `2000` | Institution-cluster bootstrap resamples (mediation) |
| `--cfa` | off | Also fit the latent measurement model (slow, listwise deletion) |

For a quick test run: `python green_campus_analysis.py --boot 200 --cboot 100`

**In Spyder:** keep `dataset.xlsx` in the script's folder and press Run, or set the path under *Run, Configuration per file, Command line options*.

The random seed is fixed in the script (`SEED`), so results are reproducible for a given Python and package version.

## Outputs

Written to the output folder:

- `results_tables.xlsx`: one sheet per table (about 40 sheets)
- `results_summary.txt`: plain-text summary of the key numbers, also printed to the console
- `figures/`: each figure as PNG (300 dpi) and PDF

| Figure files | Content |
|---|---|
| `Fig2a` to `Fig2e` | Sample composition (academic level, gender, institution type, region, respondent category) |
| `Fig3a` to `Fig3d` | Green Campus Index by group (mean and 95% CI, with ANOVA statistics) |
| `Fig4a` to `Fig4d` | Quality of life by group |
| `Fig5` | Correlation matrix |
| `Fig6a`, `Fig6b` | Relative Importance Index (items, dimensions) |
| `Fig7a`, `Fig7b` | Friedman mean ranks; equal versus rank-based weights |
| `Fig8` | Green Campus Index by institution |
| `Fig9` | Path model |
| `Fig10` | Mediation model |

## Methods implemented

- **Scoring:** a construct score is the mean of answered items, requiring at least 60% of items answered. The Green Campus Index (GCI) is the equal-weight mean of the seven green dimensions (GE, WM, WST, GM, GI, EA, GG), rescaled to 0 to 100. QoL is the outcome and is not part of the index.
- **Measurement:** Cronbach's alpha, composite reliability, AVE, one-factor loadings, HTMT, Fornell-Larcker criterion, optional CFA fit indices.
- **Importance and ranking:** Relative Importance Index; Friedman test with Kendall's W and Holm-adjusted Wilcoxon post-hoc tests.
- **Group differences:** one-way ANOVA with Welch and Kruskal-Wallis checks, Tukey post-hoc tests, institution-level checks, ICC(1) and design effects.
- **Regression:** OLS of QoL on nine predictors with institution-clustered standard errors, VIFs, and a version with respondent controls.
- **Path model and mediation:** SEM on construct scores (`semopy`); GCI to QoL mediation via Cleanliness and Engagement with respondent-level and institution-cluster bootstrap confidence intervals.
- **Sensitivity analysis:** repeat of the key models after removing items with loadings below 0.40; GCI weighting alternatives.

## Limitations

- Construct-level reliability and AVE are modest for some scales (see the `Reliability_validity` sheet).
- Intraclass correlations at institution level are small, so institution-level comparisons should be interpreted cautiously.
- [add any further limitations that apply.]

## License

[Add licence name and link.]

## Contact

[Corresponding author name and email, or a link to the institutional page.]
