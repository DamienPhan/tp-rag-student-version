### 4.1 Comparaison des systèmes (moyennes par question)

| système               |   précision citations |   couverture |   rappel sources |   citations |   citations fausses |   appels LLM |   tokens |   secondes |
|:----------------------|----------------------:|-------------:|-----------------:|------------:|--------------------:|-------------:|---------:|-----------:|
| agent unique          |                  0.4  |         0.73 |             0.93 |         2.9 |                 0.7 |          6.1 |  27950.9 |     190.59 |
| chaîne fixe           |                  0.28 |         0.53 |             0.75 |         6   |                 3.7 |         10.6 |  12294.2 |     112.41 |
| équipe (superviseur)  |                  0.45 |         0.7  |             0.76 |         7.9 |                 4.2 |         21.1 |  29765.6 |     228.58 |
| équipe sans relecteur |                  0.31 |         0.64 |             0.71 |         4.5 |                 2.5 |          9.2 |  10980.1 |      92.19 |

### 4.2 Couverture par type de question

| type             |   agent unique |   chaîne fixe |   équipe (superviseur) |   équipe sans relecteur |
|:-----------------|---------------:|--------------:|-----------------------:|------------------------:|
| article + brevet |           0.67 |          0.72 |                   0.81 |                    0.81 |
| article + réf    |           0.75 |          0.42 |                   0.6  |                    0.53 |
| brevet           |           0.8  |          0.6  |                   1    |                    0.8  |

### 4.3 Coût par rôle de l'équipe (moyenne par question)

| rôle         |   appels |   tokens_lus |   tokens_générés |   secondes |
|:-------------|---------:|-------------:|-----------------:|-----------:|
| relecteur    |      3   |       3622.2 |            182.6 |      15.93 |
| rédacteur    |      2   |       2352.7 |            721.8 |      54.8  |
| spécialistes |     10.6 |      17210.3 |           1530.3 |     124.82 |
| superviseur  |      5.5 |       3754   |            391.7 |      31.42 |

### 4.4 Ablation du relecteur

| système               |   ('citations fausses', 'sum') |   ('citations fausses', 'mean') |   ('précision citations', 'sum') |   ('précision citations', 'mean') |   ('appels LLM', 'sum') |   ('appels LLM', 'mean') |   ('secondes', 'sum') |   ('secondes', 'mean') |
|:----------------------|-------------------------------:|--------------------------------:|---------------------------------:|----------------------------------:|------------------------:|-------------------------:|----------------------:|-----------------------:|
| équipe (superviseur)  |                             42 |                             4.2 |                             4.47 |                              0.45 |                     211 |                     21.1 |               2285.76 |                 228.58 |
| équipe sans relecteur |                             25 |                             2.5 |                             3.12 |                              0.31 |                      92 |                      9.2 |                921.95 |                  92.19 |

### 5.2 Pannes par système

| code   |   agent unique |   chaîne fixe |   équipe (superviseur) |   équipe sans relecteur |
|:-------|---------------:|--------------:|-----------------------:|------------------------:|
| FM-1.1 |              9 |             5 |                      5 |                       9 |
| FM-1.2 |              0 |             2 |                      2 |                       4 |
| FM-1.3 |              0 |             0 |                     10 |                       6 |
| FM-1.5 |              0 |             0 |                      1 |                       0 |
| FM-2.4 |              0 |             0 |                      4 |                       3 |
| FM-3.1 |              0 |             3 |                      3 |                       4 |