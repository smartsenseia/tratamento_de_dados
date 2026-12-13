# Experimental data cleaning pipeline

Python pipeline that cleans experimental data from membrane tests and loads the result into a **MySQL** database (`membranas`).

## Steps

`main.py` reads the raw CSV and applies the modules in `scripts_tratamento/`:

| Module | What it does |
|---|---|
| `filtro_colunas.py` | Keeps only the relevant columns |
| `calculador_tempo.py` | Converts timestamps into elapsed time in days |
| `filtro_m2_tempo.py` | Filters by membrane area and time window |
| `filtro_sinal.py` | Removes invalid or noisy experimental signal segments |
| `removedor_outliers.py` | Removes outliers by the IQR rule |

The clean data is then written to MySQL through SQLAlchemy.

## Usage

```bash
pip install pandas sqlalchemy pymysql
python main.py
```

Set the input file and the database connection at the top of `main.py`. Database credentials should come from environment variables, not be written in the code.

## Author

Ramon de Paoli Mendes, PEM/COPPE/UFRJ
