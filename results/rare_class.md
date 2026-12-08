# Rare-class analysis (test)

Recall and F1 are the mean ± std over seeds (`-` for a single seed). Train counts come from the train split. In the int tables, the diagonal cell (`int`) is the number of correct int predictions.

## int at a glance

| source   | method   | setting     |   test int n |     recall |         f1 |   n_seeds |
|:---------|:---------|:------------|-------------:|-----------:|-----------:|----------:|
| all      | baseline | allnone     |           96 | 0.0000 ± - | 0.0000 ± - |         1 |
| all      | baseline | majoritypos |           96 | 0.0000 ± - | 0.0000 ± - |         1 |
| all      | baseline | random      |           96 | 0.0000 ± - | 0.0000 ± - |         1 |
| DrugBank | baseline | allnone     |           94 | 0.0000 ± - | 0.0000 ± - |         1 |
| DrugBank | baseline | majoritypos |           94 | 0.0000 ± - | 0.0000 ± - |         1 |
| DrugBank | baseline | random      |           94 | 0.0000 ± - | 0.0000 ± - |         1 |
| MedLine  | baseline | allnone     |            2 | 0.0000 ± - | 0.0000 ± - |         1 |
| MedLine  | baseline | majoritypos |            2 | 0.0000 ± - | 0.0000 ± - |         1 |
| MedLine  | baseline | random      |            2 | 0.0000 ± - | 0.0000 ± - |         1 |

## All sources

### Per-class recall and F1 next to label frequency

| label     |   train_n |   train % |   test_n | method   | setting     |     recall |         f1 |   n_seeds |
|:----------|----------:|----------:|---------:|:---------|:------------|-----------:|-----------:|----------:|
| mechanism |      1187 |      4.74 |      302 | baseline | allnone     | 0.0000 ± - | 0.0000 ± - |         1 |
| mechanism |      1187 |      4.74 |      302 | baseline | majoritypos | 0.0000 ± - | 0.0000 ± - |         1 |
| mechanism |      1187 |      4.74 |      302 | baseline | random      | 0.0430 ± - | 0.0459 ± - |         1 |
| effect    |      1518 |      6.06 |      360 | baseline | allnone     | 0.0000 ± - | 0.0000 ± - |         1 |
| effect    |      1518 |      6.06 |      360 | baseline | majoritypos | 1.0000 ± - | 0.1185 ± - |         1 |
| effect    |      1518 |      6.06 |      360 | baseline | random      | 0.0361 ± - | 0.0367 ± - |         1 |
| advise    |       743 |      2.97 |      221 | baseline | allnone     | 0.0000 ± - | 0.0000 ± - |         1 |
| advise    |       743 |      2.97 |      221 | baseline | majoritypos | 0.0000 ± - | 0.0000 ± - |         1 |
| advise    |       743 |      2.97 |      221 | baseline | random      | 0.0362 ± - | 0.0408 ± - |         1 |
| int       |       171 |      0.68 |       96 | baseline | allnone     | 0.0000 ± - | 0.0000 ± - |         1 |
| int       |       171 |      0.68 |       96 | baseline | majoritypos | 0.0000 ± - | 0.0000 ± - |         1 |
| int       |       171 |      0.68 |       96 | baseline | random      | 0.0000 ± - | 0.0000 ± - |         1 |
| none      |     21426 |     85.55 |     4737 | baseline | allnone     | 1.0000 ± - | 0.9063 ± - |         1 |
| none      |     21426 |     85.55 |     4737 | baseline | majoritypos | 0.0000 ± - | 0.0000 ± - |         1 |
| none      |     21426 |     85.55 |     4737 | baseline | random      | 0.8505 ± - | 0.8375 ± - |         1 |

### Gold int pairs (n=96): predicted label, mean count over seeds

| method   | setting     |   mechanism |   effect |   advise |   int |   none |   n_seeds |
|:---------|:------------|------------:|---------:|---------:|------:|-------:|----------:|
| baseline | allnone     |         0.0 |      0.0 |      0.0 |   0.0 |   96.0 |         1 |
| baseline | majoritypos |         0.0 |     96.0 |      0.0 |   0.0 |    0.0 |         1 |
| baseline | random      |         3.0 |      4.0 |      4.0 |   0.0 |   85.0 |         1 |

### Pairs predicted as int: gold label, mean count over seeds

| method   | setting     |   mechanism |   effect |   advise |   int |   none |   total |   n_seeds |
|:---------|:------------|------------:|---------:|---------:|------:|-------:|--------:|----------:|
| baseline | allnone     |         0.0 |      0.0 |      0.0 |   0.0 |    0.0 |     0.0 |         1 |
| baseline | majoritypos |         0.0 |      0.0 |      0.0 |   0.0 |    0.0 |     0.0 |         1 |
| baseline | random      |         4.0 |      2.0 |      1.0 |   0.0 |   40.0 |    47.0 |         1 |

## DrugBank

### Per-class recall and F1 next to label frequency

| label     |   train_n |   train % |   test_n | method   | setting     |     recall |         f1 |   n_seeds |
|:----------|----------:|----------:|---------:|:---------|:------------|-----------:|-----------:|----------:|
| mechanism |      1128 |      4.82 |      278 | baseline | allnone     | 0.0000 ± - | 0.0000 ± - |         1 |
| mechanism |      1128 |      4.82 |      278 | baseline | majoritypos | 0.0000 ± - | 0.0000 ± - |         1 |
| mechanism |      1128 |      4.82 |      278 | baseline | random      | 0.0432 ± - | 0.0458 ± - |         1 |
| effect    |      1373 |      5.86 |      298 | baseline | allnone     | 0.0000 ± - | 0.0000 ± - |         1 |
| effect    |      1373 |      5.86 |      298 | baseline | majoritypos | 1.0000 ± - | 0.1071 ± - |         1 |
| effect    |      1373 |      5.86 |      298 | baseline | random      | 0.0369 ± - | 0.0356 ± - |         1 |
| advise    |       736 |      3.14 |      214 | baseline | allnone     | 0.0000 ± - | 0.0000 ± - |         1 |
| advise    |       736 |      3.14 |      214 | baseline | majoritypos | 0.0000 ± - | 0.0000 ± - |         1 |
| advise    |       736 |      3.14 |      214 | baseline | random      | 0.0327 ± - | 0.0374 ± - |         1 |
| int       |       161 |      0.69 |       94 | baseline | allnone     | 0.0000 ± - | 0.0000 ± - |         1 |
| int       |       161 |      0.69 |       94 | baseline | majoritypos | 0.0000 ± - | 0.0000 ± - |         1 |
| int       |       161 |      0.69 |       94 | baseline | random      | 0.0000 ± - | 0.0000 ± - |         1 |
| none      |     20017 |     85.49 |     4381 | baseline | allnone     | 1.0000 ± - | 0.9084 ± - |         1 |
| none      |     20017 |     85.49 |     4381 | baseline | majoritypos | 0.0000 ± - | 0.0000 ± - |         1 |
| none      |     20017 |     85.49 |     4381 | baseline | random      | 0.8505 ± - | 0.8396 ± - |         1 |

### Gold int pairs (n=94): predicted label, mean count over seeds

| method   | setting     |   mechanism |   effect |   advise |   int |   none |   n_seeds |
|:---------|:------------|------------:|---------:|---------:|------:|-------:|----------:|
| baseline | allnone     |         0.0 |      0.0 |      0.0 |   0.0 |   94.0 |         1 |
| baseline | majoritypos |         0.0 |     94.0 |      0.0 |   0.0 |    0.0 |         1 |
| baseline | random      |         3.0 |      4.0 |      4.0 |   0.0 |   83.0 |         1 |

### Pairs predicted as int: gold label, mean count over seeds

| method   | setting     |   mechanism |   effect |   advise |   int |   none |   total |   n_seeds |
|:---------|:------------|------------:|---------:|---------:|------:|-------:|--------:|----------:|
| baseline | allnone     |         0.0 |      0.0 |      0.0 |   0.0 |    0.0 |     0.0 |         1 |
| baseline | majoritypos |         0.0 |      0.0 |      0.0 |   0.0 |    0.0 |     0.0 |         1 |
| baseline | random      |         4.0 |      2.0 |      1.0 |   0.0 |   37.0 |    44.0 |         1 |

## MedLine

### Per-class recall and F1 next to label frequency

| label     |   train_n |   train % |   test_n | method   | setting     |     recall |         f1 |   n_seeds |
|:----------|----------:|----------:|---------:|:---------|:------------|-----------:|-----------:|----------:|
| mechanism |        59 |      3.62 |       24 | baseline | allnone     | 0.0000 ± - | 0.0000 ± - |         1 |
| mechanism |        59 |      3.62 |       24 | baseline | majoritypos | 0.0000 ± - | 0.0000 ± - |         1 |
| mechanism |        59 |      3.62 |       24 | baseline | random      | 0.0417 ± - | 0.0465 ± - |         1 |
| effect    |       145 |      8.90 |       62 | baseline | allnone     | 0.0000 ± - | 0.0000 ± - |         1 |
| effect    |       145 |      8.90 |       62 | baseline | majoritypos | 1.0000 ± - | 0.2417 ± - |         1 |
| effect    |       145 |      8.90 |       62 | baseline | random      | 0.0323 ± - | 0.0440 ± - |         1 |
| advise    |         7 |      0.43 |        7 | baseline | allnone     | 0.0000 ± - | 0.0000 ± - |         1 |
| advise    |         7 |      0.43 |        7 | baseline | majoritypos | 0.0000 ± - | 0.0000 ± - |         1 |
| advise    |         7 |      0.43 |        7 | baseline | random      | 0.1429 ± - | 0.1111 ± - |         1 |
| int       |        10 |      0.61 |        2 | baseline | allnone     | 0.0000 ± - | 0.0000 ± - |         1 |
| int       |        10 |      0.61 |        2 | baseline | majoritypos | 0.0000 ± - | 0.0000 ± - |         1 |
| int       |        10 |      0.61 |        2 | baseline | random      | 0.0000 ± - | 0.0000 ± - |         1 |
| none      |      1409 |     86.44 |      356 | baseline | allnone     | 1.0000 ± - | 0.8823 ± - |         1 |
| none      |      1409 |     86.44 |      356 | baseline | majoritypos | 0.0000 ± - | 0.0000 ± - |         1 |
| none      |      1409 |     86.44 |      356 | baseline | random      | 0.8511 ± - | 0.8134 ± - |         1 |

### Gold int pairs (n=2): predicted label, mean count over seeds

| method   | setting     |   mechanism |   effect |   advise |   int |   none |   n_seeds |
|:---------|:------------|------------:|---------:|---------:|------:|-------:|----------:|
| baseline | allnone     |         0.0 |      0.0 |      0.0 |   0.0 |    2.0 |         1 |
| baseline | majoritypos |         0.0 |      2.0 |      0.0 |   0.0 |    0.0 |         1 |
| baseline | random      |         0.0 |      0.0 |      0.0 |   0.0 |    2.0 |         1 |

### Pairs predicted as int: gold label, mean count over seeds

| method   | setting     |   mechanism |   effect |   advise |   int |   none |   total |   n_seeds |
|:---------|:------------|------------:|---------:|---------:|------:|-------:|--------:|----------:|
| baseline | allnone     |         0.0 |      0.0 |      0.0 |   0.0 |    0.0 |     0.0 |         1 |
| baseline | majoritypos |         0.0 |      0.0 |      0.0 |   0.0 |    0.0 |     0.0 |         1 |
| baseline | random      |         0.0 |      0.0 |      0.0 |   0.0 |    3.0 |     3.0 |         1 |
