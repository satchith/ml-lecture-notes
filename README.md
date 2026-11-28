# Introduction to Machine Learning for the Physical Sciences

Programs, data and Jupyter notebooks accompanying the lecture notes
*Introduction to Machine Learning for the Physical Sciences* and their supplement
(programs, practice problems and solutions).

## Run in your browser (no installation)

| Chapter | Notebook |
|---|---|
| 1. What is machine learning? | [Open in Colab](https://colab.research.google.com/github/satchith/ml-lecture-notes/blob/main/notebooks/ch01_introduction.ipynb) |
| 2. Data | [Open in Colab](https://colab.research.google.com/github/satchith/ml-lecture-notes/blob/main/notebooks/ch02_data.ipynb) |
| 3. Linear regression | [Open in Colab](https://colab.research.google.com/github/satchith/ml-lecture-notes/blob/main/notebooks/ch03_linear_regression.ipynb) |
| 4. Generalisation and validation | [Open in Colab](https://colab.research.google.com/github/satchith/ml-lecture-notes/blob/main/notebooks/ch04_generalisation.ipynb) |

In Colab the notebooks download the data automatically.

## Run on your own computer

    pip install numpy pandas matplotlib scikit-learn
    python code/ch01/overfitting_cars.py

Run the programs from the top folder of the repository, so that the paths to
`data/` and `figures/` and the figure style in `matplotlibrc` are found.

## Contents

- `code/chNN/` - the programs for each chapter. The worked example of each chapter in the
  supplement is: `ch01/overfitting_cars.py`, `ch02/penguins_example.py`,
  `ch03/cars_regression.py`, `ch04/cross_validation.py`. The other programs draw the
  remaining figures of the lecture notes.
- `data/` - the two data sets used in the notes.
- `notebooks/` - one Jupyter notebook per chapter, built from the programs by
  `tools/make_notebooks.py`.
- `figures/` - the figures produced by the programs.

## Data

- `data/cars.csv` - Auto MPG data set (J. R. Quinlan, 1993), UCI Machine Learning Repository,
  https://doi.org/10.24432/C5859H, licensed CC BY 4.0. Converted to kilograms and km per litre.
- `data/penguins.csv` - Palmer penguins data (K. B. Gorman, T. D. Williams and W. R. Fraser, 2014;
  A. M. Horst, A. P. Hill and K. B. Gorman, 2022, palmerpenguins R package), licensed CC0.

## How to cite

If you use these programs, data files or notebooks, please cite them. The
**Cite this repository** button in the sidebar gives the reference in APA and BibTeX
formats. In BibTeX:

```bibtex
@software{PS_ML_Physical_Sciences_2026,
  author  = {PS, Satchith},
  title   = {Introduction to Machine Learning for the Physical Sciences:
             programs, data and notebooks},
  year    = {2026},
  version = {1.0},
  url     = {https://github.com/satchith/ml-lecture-notes},
  license = {MIT}
}
```

## Licence

The programs and notebooks are released under the MIT License (see `LICENSE`). The
data sets keep their own licences, listed under Data above.
