"""Build the Colab-ready notebooks from the programs in code/chNN and execute them.

Each notebook is cut from the program files at the numbered block comments ("# 1. ..."),
so the notebooks always match the programs explained in the supplement. Paths to the
data and figure files are adapted so that the notebooks also run in Google Colab.

Usage (from the book folder):  python tools/make_notebooks.py .
"""
import os, re, sys
import nbformat as nbf
from nbclient import NotebookClient

root = sys.argv[1] if len(sys.argv) > 1 else "."
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
TITLE = "*Introduction to Machine Learning for the Physical Sciences*"
DATA = ('import os\n'
        '# Use the copy in the repository if present (local use); otherwise read it from the web (Colab)\n'
        'DATA = "data/penguins.csv"\n'
        'if not os.path.exists(DATA):\n'
        '    DATA = "https://raw.githubusercontent.com/allisonhorst/palmerpenguins/main/inst/extdata/penguins.csv"')

def blocks(path):
    """Split a program into (title, source) pairs at the '# N. title' comments."""
    text = open(os.path.join(root, path)).read()
    text = re.sub(r'^""".*?"""\n', "", text, flags=re.S)          # drop the module docstring
    parts = re.split(r"^# (\d+)\. (.*)\n", text, flags=re.M)
    out = [("Setup", parts[0].strip())] if parts[0].strip() else []
    for i in range(1, len(parts), 3):
        out.append((f"{parts[i]}. {parts[i+1].strip()}", parts[i + 2].strip()))
    return out

CARS = ('import os, io, zipfile, urllib.request\n'
        'import pandas as pd\n'
        '# Use the copy in the repository if present; otherwise rebuild it from the UCI archive (Colab)\n'
        'if os.path.exists("data/cars.csv"):\n'
        '    cars_table = pd.read_csv("data/cars.csv")\n'
        'else:\n'
        '    url = "https://archive.ics.uci.edu/static/public/9/auto+mpg.zip"\n'
        '    raw = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(url).read())).read("auto-mpg.data").decode()\n'
        '    rows = []\n'
        '    for line in raw.splitlines():\n'
        '        if not line.strip():\n'
        '            continue\n'
        '        nums, name = line.split(\'"\')[0].split(), line.split(\'"\')[1]\n'
        '        rows.append(dict(name=name, year=1900 + int(nums[6]),\n'
        '                         origin={"1": "USA", "2": "Europe", "3": "Japan"}[nums[7]],\n'
        '                         cylinders=int(nums[1]), weight_kg=round(float(nums[4]) * 0.45359),\n'
        '                         power_hp=None if nums[3] == "?" else float(nums[3]),\n'
        '                         km_per_litre=round(float(nums[0]) * 0.425144, 2)))\n'
        '    cars_table = pd.DataFrame(rows)')

def adapt(src):
    src = src.replace('pd.read_csv("data/penguins.csv")', "pd.read_csv(DATA)")
    src = src.replace('pd.read_csv("data/cars.csv")', "cars_table.copy()")
    src = re.sub(r'fig\.savefig\([^)]*\)', "plt.show()", src)
    return src

def program_cells(path, skip=()):
    cells = [md(f"### Program `{path}`")]
    for title, src in blocks(path):
        if any(s in title for s in skip):
            continue
        if title != "Setup":
            cells.append(md(f"#### {title}"))
        cells.append(code(adapt(src)))
    return cells

def run_and_save(cells, name):
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    NotebookClient(nb, timeout=300, kernel_name="python3",
                   resources={"metadata": {"path": root}}).execute()
    path = os.path.join(root, "notebooks", name)
    nbf.write(nb, path)
    print("wrote", path)

# ---------------------------------------------------------------- Chapter 1
ch1 = [md("# Chapter 1: What is machine learning?\n\n"
          f"Notebook for Chapter 1 of {TITLE}. The explanation of each block is in Chapter 1 of the supplement.\n\n"
          "Run the cells in order. In Google Colab all the libraries are already installed."),
       code(DATA), code(CARS)]
ch1 += program_cells("code/ch01/learning_types.py")
ch1 += program_cells("code/ch01/overfitting_cars.py")

# ---------------------------------------------------------------- Chapter 2
ch2 = [md("# Chapter 2: Data\n\n"
          f"Notebook for Chapter 2 of {TITLE}. The Palmer penguins data set (Gorman, Williams and Fraser 2014; "
          "Horst, Hill and Gorman 2022) is described and prepared for a classification model. "
          "The explanation of each block is in Chapter 2 of the supplement."),
       code(DATA)]
ch2 += program_cells("code/ch02/penguins_example.py")
ch2 += [md("## Computational problem 2.3\n\n"
           "Compute the correlation between flipper length and body mass over all birds and within each species, "
           "and draw the scatter plot coloured by species. Does Simpson's paradox appear for this pair of features? "
           "Problems 2.1 and 2.2 and the solutions are in the supplement."),
        code("# Your work for Problem 2.3\n")]

# ---------------------------------------------------------------- Chapter 3
ch3 = [md("# Chapter 3: Fitting a straight line\n\n"
          f"Notebook for Chapter 3 of {TITLE}. The fuel economy of cars is predicted from their weight and engine power "
          "(Auto MPG data, Quinlan 1993; UCI Machine Learning Repository). "
          "The explanation of each block is in Chapter 3 of the supplement."),
       code(CARS)]
ch3 += program_cells("code/ch03/cars_regression.py")
ch3 += program_cells("code/ch03/pictures.py")
ch3 += [md("## Computational problem 3.3\n\n"
           "With the standardised features, count the steps needed to bring the loss within 0.01 of its smallest value "
           "for step sizes 0.05, 0.1, 0.2, 0.3, 0.4, 0.5 and 0.6. Which is fastest, and what happens for the largest? "
           "Problems 3.1 and 3.2 and the solutions are in the supplement."),
        code("# Your work for Problem 3.3\n")]

# ---------------------------------------------------------------- Chapter 4
ch4 = [md("# Chapter 4: Generalisation and validation\n\n"
          f"Notebook for Chapter 4 of {TITLE}. The explanation of each block is in Chapter 4 of the supplement."),
       code(CARS)]
ch4 += program_cells("code/ch04/variance.py")
ch4 += program_cells("code/ch04/penalty.py")
ch4 += program_cells("code/ch04/cross_validation.py")
ch4 += [md("## Computational problem 4.3\n\n"
           "Change the number of cars per training set in the variance program from 15 to 60 and then to 200, "
           "and record the average spread for degrees 1 and 6. Problems 4.1 and 4.2 and the solutions are in the supplement."),
        code("# Your work for Problem 4.3\n")]

os.makedirs(os.path.join(root, "notebooks"), exist_ok=True)
run_and_save(ch1, "ch01_introduction.ipynb")
run_and_save(ch2, "ch02_data.ipynb")
run_and_save(ch3, "ch03_linear_regression.ipynb")
run_and_save(ch4, "ch04_generalisation.ipynb")
