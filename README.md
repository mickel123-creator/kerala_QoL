# Green Campus Practices and Campus-Related Quality of Life: Analysis Code

Python for 
*"Green Campus Practices and Stakeholder Quality of Life in Higher Education Institutions: An Integrated Assessment Framework for Kerala"*
from the survey workbook.



---

## Repository contents

| File | Description |
|---|---|
| `green_campus_analysis.py` | Full analysis pipeline (single script) |
| `dataset.xlsx` | Survey data, see [Data](#data) |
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


**Data availability:** The anonymised dataset is included in this repository under CC BY 4.0.


## Requirements

- Python 3.9 
- Packages  (`pandas`, `numpy`, `scipy`, `statsmodels`, `matplotlib`, `openpyxl`, `semopy`)


## Usage

Place `dataset.xlsx` next to the script (or in the working directory) and run:

```bash
python green_campus_analysis.py
```

nd email, or a link to the institutional page.]
