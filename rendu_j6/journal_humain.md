# Journal des interventions humaines (J6)

Reconstitué le 11/12 (mis à jour à 0 h 35) à partir de `j6_runs/*/events.jsonl`, `j6_feedback_humain.jsonl` et du propriétaire des fichiers sur le Drive.
Les heures sont en UTC. Les runs n'enregistraient pas l'auteur : il est déduit du compte qui a créé le dossier du run.

| Run | Début du run | Auteur (compte Drive) | Intervention | Contenu | Effet |
|---|---|---|---|---|---|
| S4-humain-feedback | 09/12 16:33 | Damien Phan | Feedback demandé au pas 1 (q1) | **Réponse vide** | Aucun : les 3 pas utilisent le feedback automatique seul (`humain_feedback = false`) |
| S5-humain-sélection | 09/12 17:15 | Damien Phan | Sélection au pas 1 (q1), 17:26 | Refus (val 0.458, prompt du rédacteur) | Proposition écartée |
| S5-humain-sélection | 09/12 17:15 | Damien Phan | Sélection au pas 2 (q2), 17:45 | Refus (val 0.331) : la réponse de q2 (« DQN, Mnih 2015 ») est recopiée dans le prompt du superviseur | Proposition écartée |
| S5-humain-sélection | 09/12 17:15 | Damien Phan | Sélection au pas 3 (q3), 17:56 | Refus (val 0.474, prompt du rédacteur) | Proposition écartée |
| demo_video_humain | 09/12 21:39 | binôme (Durogene) | Feedback au pas 1 (q1) | « Évite de dépasser le budget de délégations et cite uniquement les identifiants exacts renvoyés par les outils (jamais un numéro de rapport). » | Aucun : run arrêté avant la fin du pas (tournage de la vidéo), pas de proposition évaluée |
| demo_video_humain | 09/12 22:31 | binôme (Durogene) | Feedback au pas 1 (q1) | Même texte | Aucun : run arrêté avant la fin du pas |
| S4-humain-feedback (relance) | 10/12 23:06 | Damien Phan | Aucune réponse enregistrée | — | Aucun : run arrêté avant la fin du premier pas (manque de temps) |
| S4-humain-feedback (relance) | 10/12 23:19 | Damien Phan | Aucune réponse enregistrée | — | Aucun : run arrêté avant la fin du premier pas (manque de temps) |

## Ce que ça veut dire

- **Aucun feedback humain écrit n'a été utilisé dans une proposition évaluée.** S4 a reçu une réponse vide ; les deux feedbacks écrits
  viennent des runs de démonstration, arrêtés avant la fin du pas. Les deux relances de S4 du 10/12 ont été arrêtées avant le premier pas.
  **S4 n'a donc pas été testée.**
- **La sélection humaine (S5) est la seule intervention qui a compté** : 3 refus horodatés, dont un qui repère le sur-apprentissage.
- `j6_feedback_humain.jsonl` contient les 2 textes, mais sans heure ni auteur : ce sont les colonnes ci-dessus qui les rattachent à un run.
- Correctif codé mais pas encore exécuté : chaque réponse humaine enregistrée avec l'heure, l'auteur, le run et le pas
  (`j6_decisions_humaines.jsonl`), et un feedback de S4/S5 qui donne le nombre de faits manquants au lieu des faits eux-mêmes.
