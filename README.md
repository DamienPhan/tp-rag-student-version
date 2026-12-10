# Mini-projet RAG agentique · J5 Promptfoo · J6 Optimisation

Damien Phan, M2 Informatique, Université de Toulon. Cours « Données et Recherche d'Information ».

[![Ouvrir dans Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/damienphan/tp-rag-student-version/blob/main/mini-projet.ipynb)

Tout le travail est dans **`mini-projet.ipynb`**, en trois parties : le mini-projet (équipe d'agents de veille), la réévaluation Promptfoo (J5),
puis l'optimisation de l'équipe avec OpenTrace, en full auto ou avec un humain (J6). Le sujet d'origine est dans [`docs/sujet_mini_projet.md`](docs/sujet_mini_projet.md).

## Où trouver chaque livrable

| Livrable | Fichier |
|---|---|
| **Partie 1 · Mini-projet** : rapport, trace commentée, tableaux | [`rendu_mini_projet/rapport.pdf`](rendu_mini_projet/rapport.pdf), [`trace_commentee.md`](rendu_mini_projet/trace_commentee.md), [`resultats_rapport.md`](rendu_mini_projet/resultats_rapport.md) |
| **Partie 2 · J5 Promptfoo** : configuration, cas, résultats, avis humain | [`rendu_mini_projet/promptfoo/`](rendu_mini_projet/promptfoo/) |
| **J6 · Code & diff avec le code initial** | [`rendu_j6/code/`](rendu_j6/code/) : code du TP, code rendu, diff unifié, résumé par partie |
| **J6 · Notebook résultats** | [`mini-projet.ipynb`](mini-projet.ipynb), parties 00 à 04 |
| **J6 · `results.json`** (configuration réelle de chaque run, 21 runs avec leurs événements, benchmark, test, feedbacks humains) | [`rendu_j6/results.json`](rendu_j6/results.json) |
| **J6 · Benchmark analysé en 3 slides** | [`rendu_j6/slides_J6_benchmark.pdf`](rendu_j6/slides_J6_benchmark.pdf) |
| **J6 · Vidéo de l'UI** | rendue séparément |
| **J6 · Traçabilité humaine** | [`rendu_j6/journal_humain.md`](rendu_j6/journal_humain.md), [`j6_feedback_humain.jsonl`](rendu_j6/j6_feedback_humain.jsonl), [`j6_runs/`](rendu_j6/j6_runs/) (config, événements horodatés et résumé de chaque run) |

## J6 en bref

- **Protocole** : 6 stratégies OpenTrace (OptoPrime, optimiseur Qwen 3.5 4B local) ; entraînement q1–q4, validation q5/q7/q9, test q6/q8/q10
  mesuré une fois ; bruit mesuré sur 3 runs échantillonnés : **0.080**.
- **Résultats** : 20 propositions évaluées sur val, 15 sous le départ (0.565), 3 au-dessus du bruit, toutes au premier essai ;
  aucune ne se reproduit aux relances (v2, v3). Combiner S1 et S6 fait pire que le départ (0.459).
- **Test** : S1 +0.013 ; **S6 +0.108** (précision des citations 0.345 → 0.533). Un seul run glouton sur 3 questions (1,35 fois le bruit) :
  **signal à confirmer**, pas une preuve.
- **Limite principale** : l'optimiseur de 4B ne propose rien dans 19 pas sur 27 dès qu'il a 4 cibles ou plus.
- **Humain** : la sélection (S5) refuse les mêmes propositions que la règle automatique, mais repère la cause (réponse de q2 recopiée dans un prompt).

## Limites connues

- **S4 n'a pas été testée** : la seule demande de feedback humain a reçu une réponse vide. Les feedbacks écrits viennent des runs de
  démonstration de la vidéo, arrêtés avant d'être évalués (voir `journal_humain.md`).
- Le feedback donné à l'optimiseur contenait les faits attendus ; seul un filtre a posteriori bloquait leur recopie.
- Le seuil de bruit n'était appliqué qu'à la lecture des résultats, pas à l'acceptation des propositions.
- La première mesure sur test a tourné pendant la relance v3 (échec, puis relancée seule).
- La relecture humaine des 15 verdicts du juge (partie 1) n'a pas été faite.
- Les correctifs (traçabilité de chaque réponse humaine, feedback sans la réponse attendue, test de S6 sur 3 graines) sont écrits en 04.4
  du notebook, **mais pas exécutés**.

## Reproduire

Colab avec un GPU T4. Exécuter le notebook dans l'ordre ; les résultats sont mis en cache dans le dossier Drive `MyDrive/mini-projet`,
donc une cellule déjà calculée est relue au lieu d'être relancée. Une clé OpenRouter (secret Colab `OPENROUTER_API_KEY`) est facultative :
sans elle, l'optimiseur est le Qwen local.
