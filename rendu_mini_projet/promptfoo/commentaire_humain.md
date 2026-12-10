# Réévaluation Promptfoo : commentaire humain

Critère observable : la note cite la source attendue (`contains`). Présence ≠ preuve de fidélité.

## Réussite : agent unique
- Question : Combien de questions ouvertes la synthèse sur la complexité de l'apprentissage des états quantiques dégage-t-elle, et quelle est la référence la plus citée de sa bibliographie ?
- Référence attendue : `quantum_states` → Promptfoo **PASS**
- Juge LLM : précision 1.00, 0 citation(s) fausse(s)
- **Avis humain** : Vraie réussite : les 5 citations portent sur la bonne synthèse et sur sa bibliographie (25 questions ouvertes, référence la plus citée 8 fois), et le juge les valide toutes. Ici PASS et juge sont d'accord.

## Échec : équipe (superviseur)
- Question : Quelle est la référence la plus citée par la synthèse sur l'apprentissage par renforcement multi-agent, et quel rôle joue-t-elle dans la synthèse ?
- Référence attendue : `Multi-Agent` → Promptfoo **FAIL**
- Juge LLM : précision 0.00, 6 citation(s) fausse(s)
- **Avis humain** : Mauvais corpus interrogé. La référence est dans la bibliographie de la synthèse multi-agent, mais le superviseur délègue au spécialiste articles, puis sa délégation répétée est refusée : le spécialiste bibliographie n'est jamais appelé. Le rédacteur, sans information, cite le nom d'un rapport ([réf:rapport_articles]) : 6 citations fausses sur 6.

## Ambigu : agent unique
- Question : Le corpus contient-il à la fois un article et un brevet sur la mesure de la pression dans le corps humain ? Comparez ce qu'ils mesurent et comment.
- Référence attendue : `EP0615422` → Promptfoo **PASS**
- Juge LLM : précision 0.83, 1 citation(s) fausse(s)
- **Avis humain** : PASS trompeur. EP0615422 est bien cité, mais la note ne couvre que la moitié des faits attendus (couverture 0.5) : la comparaison article / brevet reste incomplète. La seule citation rejetée (article, p. 6, facteurs individuels) est discutable : le juge ne voit que l'extrait de la p. 6, alors que l'article traite des sources de biais. Présence de la référence ≠ note fidèle et complète.

