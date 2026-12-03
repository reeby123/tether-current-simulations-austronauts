#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Oct  9 20:17:41 2026

@author: areeb
"""

import pandas as pd
from openpyxl import load_workbook

csv_file = 'current_calcs.csv'
xlsx_file = 'simulation-debris-ver3.xlsx'
sheet = 'Orbit Design'

# Same layout as test.py: columns AN..AS (40..45), headers rows 8-9, data from row 11
names = ['Bx', 'By', 'Bz', 'I_avg_+110V', 'I_avg_-200V', 'V_emf']
units = ['(T)', '(T)', '(T)', '(A)', '(A)', '(V)']
first_col = 40   # AN
first_row = 11

out = pd.read_csv(csv_file, usecols=names)[names]

wb = load_workbook(xlsx_file)
ws = wb[sheet]

# Group headers (row 7)
ws['AN7'] = 'sat-B magnetic field in orbital frame'
ws['AQ7'] = 'tether current (OML), constant bias'
ws['AS7'] = 'induced emf'

# Column names / units (rows 8, 9)
for j, (name, unit) in enumerate(zip(names, units)):
    ws.cell(8, first_col + j, name)
    ws.cell(9, first_col + j, unit)

# Data
for i, row in enumerate(out.itertuples(index=False), start=first_row):
    for j, val in enumerate(row):
        ws.cell(i, first_col + j, float(val))

wb.save(xlsx_file)
print(f'Wrote {len(out)} rows to {xlsx_file} [{sheet}] columns AN:AS')