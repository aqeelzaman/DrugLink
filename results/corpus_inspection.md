# DDI 2013 corpus inspection

## Overview

| split   | source   |   documents |   sentences |   entities |   discontinuous_offsets |   pairs |   ddi_true |   ddi_false |   ddi_true_no_type |
|:--------|:---------|------------:|------------:|-----------:|------------------------:|--------:|-----------:|------------:|-------------------:|
| train   | DrugBank |         572 |        5675 |      12929 |                      33 |   26005 |       3789 |       22216 |                  1 |
| train   | MedLine  |         142 |        1301 |       1836 |                       5 |    1787 |        232 |        1555 |                  0 |
| train   | all      |         714 |        6976 |      14765 |                      38 |   27792 |       4021 |       23771 |                  1 |
| test    | DrugBank |         158 |         973 |       2512 |                       2 |    5265 |        884 |        4381 |                  0 |
| test    | MedLine  |          33 |         326 |        528 |                       7 |     451 |         95 |         356 |                  0 |
| test    | all      |         191 |        1299 |       3040 |                       9 |    5716 |        979 |        4737 |                  0 |

## Entity types

| split   | source   |   brand |   drug |   drug_n |   group |
|:--------|:---------|--------:|-------:|---------:|--------:|
| train   | DrugBank |    1423 |   8197 |      103 |    3206 |
| train   | MedLine  |      14 |   1228 |      401 |     193 |
| train   | all      |    1437 |   9425 |      504 |    3399 |
| test    | DrugBank |     347 |   1518 |       21 |     626 |
| test    | MedLine  |      22 |    346 |      119 |      41 |
| test    | all      |     369 |   1864 |      140 |     667 |

## Positive pair types

| split   | source   |   advise |   effect |   int |   mechanism |
|:--------|:---------|---------:|---------:|------:|------------:|
| train   | DrugBank |      818 |     1535 |   178 |        1257 |
| train   | MedLine  |        8 |      152 |    10 |          62 |
| train   | all      |      826 |     1687 |   188 |        1319 |
| test    | DrugBank |      214 |      298 |    94 |         278 |
| test    | MedLine  |        7 |       62 |     2 |          24 |
| test    | all      |      221 |      360 |    96 |         302 |
