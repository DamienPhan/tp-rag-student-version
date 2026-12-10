# Code & diff avec le code initial

- `code_initial.py` : cellules de code de `mini-projet.ipynb` du TP (dépôt tp-rag-student-version).
- `code_final.py` : cellules de code du notebook rendu.
- `diff_code_initial.diff` : diff unifié entre les deux (+2 731 lignes, −69).

## Ce qui change, par partie

| Partie | Changement | Pourquoi |
|---|---|---|
| 0–4 (TP) | Code du TP gardé ; ajout du stockage sur Drive (0.2) et de `normalize_citations` | Reprendre sans tout relancer ; corriger les citations de brevets mal formées |
| 4.3–4.4 | Équipe superviseur + spécialistes + rédacteur + relecteur, variante chaîne fixe | Sujet du mini-projet |
| 5 | Protocole d'évaluation, juge, tableaux, MAST | Mesurer couverture, précision, coût |
| 00 | Baseline gloutonne ×3, échantillonnée ×3, mesure v2 | Point de départ et seuil de bruit |
| 01 | Registre de composants (prompts, docs d'outils, variables, code), `apply_candidate`, évaluation en cache | Rendre l'agent optimisable sans réécrire le TP |
| 01.3 | Adaptateur OpenTrace (`trace.node`, `@trace.bundle`) | Brancher OptoPrime |
| 02 | Moteur d'optimisation + interface Gradio | Cibles, scoring, feedback, humain dans la boucle |
| 03–04 | Stratégies S1–S6, benchmark, figures, `results.json` | Résultats et analyse |
| 04.4 | Correctifs après la correction (traçabilité humaine, feedback sans réponse attendue, test sur 3 graines), non exécutés | Défauts relevés par le prof |

Les modifications du code du TP sont minimales : un composant non modifié garde exactement le comportement de la partie 1.
