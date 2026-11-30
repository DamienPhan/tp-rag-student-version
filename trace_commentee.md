# Trace commentée d'une exécution complète

**Système** : équipe à superviseur dynamique, avec relecteur (`run_team(team, question)`), Qwen3.5-4B sur GPU T4 (Colab).

**Question** : Le corpus contient-il à la fois un article et un brevet sur la mesure de la pression dans le corps humain ? Comparez ce qu'ils mesurent et comment.

**Sources attendues** : `article:Blood_Pressure` (synthèse sur la mesure de la pression artérielle), `brevet:EP0615422` (pression moyenne de l'atrium gauche).

## Déroulé

| # | Agent | Action / outils | Résultat | Commentaire |
| --- | --- | --- | --- | --- |
| 1 | superviseur | délègue à **articles** | « Identifiez les articles de synthèse traitant de la mesure de la pression dans le corps humain et résumez leurs méthodes de mesure et les grandeurs évaluées. » | Bonne première tâche, limitée au corpus du spécialiste (sortie structurée `Delegation`). |
| 2 | spécialiste articles | `search_articles` (1 appel) | Rapport cité p. 3 : méthodes invasives (cathéter) et non invasives, pression systolique et diastolique. | Une recherche suffit : le bon passage sort en tête après le reranking. |
| 3 | superviseur | délègue à **brevets** | Même question côté brevets. | Couvre le second corpus demandé. |
| 4 | spécialiste brevets | `search_patents` (1 appel) | Extraits bruts de EP0615422 (revendication 8, description). | Le rapport recopie les extraits sans les résumer : la transmission reste peu digérée. |
| 5 | superviseur | délègue à **brevets** | « Détaillez le rôle du ballonnet, le filtrage des oscillations et la comparaison avec l'ECG [...] en complétant l'information tronquée. » | Tâche différente, donc acceptée : il complète une description tronquée. |
| 6 | spécialiste brevets | `search_patents` (1 appel) | Rapport en français : filtrage sous 0,8 Hz, comparaison avec un ECG cutané, pression de l'atrium gauche. | Rapport utile, mais citations au format `[EP0615422, revendication 8]` (panne 1). |
| 7 | superviseur | délègue à **articles** | Cherche ballonnet, filtrage et ECG dans la synthèse sur la pression artérielle. | **Déraillement** : des détails du brevet sont demandés au corpus d'articles (panne 2, FM-2.3). |
| 8 | spécialiste articles | `search_articles` ×3, `read_page` ×9 (12 appels) | « Non trouvé. » | Réponse honnête mais coûteuse : plusieurs appels par tour dépassent en pratique le budget de 4 tours. |
| 9 | superviseur | délégation répétée refusée (articles) | Passage au rédacteur. | Le garde-fou `same_task` bloque la répétition (FM-1.3 détectée). |
| 10 | rédacteur | note | Note de 7 phrases. | Contenu juste, mais citations de brevet au mauvais format. |
| 11 | relecteur | renvoie au travail : 6 problèmes | Liste des phrases sans citation valide. | Vérification correcte. |
| 12 | superviseur | délégation répétée refusée (articles) | Passage au rédacteur. | Le superviseur retente la même tâche après le renvoi : encore refusée. |
| 13 | rédacteur | note corrigée | 2 problèmes sur 6 corrigés. | Le format des citations de brevet n'est toujours pas bon. |
| 14 | relecteur | révision déjà demandée : note acceptée | Fin. | Garde-fou d'une seule révision : le coût passe avant la qualité (FM-3.1). |

## Note finale

Le corpus contient un article et un brevet sur la mesure de la pression dans le corps humain, mais leurs approches diffèrent radicalement [article:A_Survey_on_Blood_Pressure_Measurement_Technologies_Addressing__Potential_Sources_of_Bias, p. 3]. L'article traite de la pression artérielle (PA) via des méthodes invasives et non invasives, évaluant la pression systolique (SBP) et diastolique (DBP) [article:A_Survey_on_Blood_Pressure_Measurement_Technologies_Addressing__Potential_Sources_of_Bias, p. 3]. En revanche, le brevet [EP0615422, description] vise spécifiquement la détermination de la pression moyenne de l'atrium gauche, une grandeur distincte. Le brevet propose une technique moins invasive que les méthodes traditionnelles invasives, sans ponction artérielle, en utilisant un ballonnet placé dans l'œsophage [EP0615422, description]. La méthode brevetée repose sur le principe oscillométrique : le ballonnet est gonflé progressivement pour que ses oscillations de pression soient produites par la pression de l'atrium gauche [EP0615422, revendication 3]. Pour corriger ces mesures, le dispositif filtre les oscillations à une fréquence inférieure à 0,8 Hz et compare les résultats avec un électrocardiogramme cutané ou esophagien [EP0615422, revendication 8]. Il manque donc dans le corpus une comparaison directe entre les méthodes d'articles et les méthodes de brevets concernant le filtrage et l'utilisation de l'électrocardiogramme [article:A_Survey_on_Blood_Pressure_Measurement_Technologies_Addressing__Potential_Sources_of_Bias, p. 6].

## Bilan

- **Coût** : 21 appels au LLM, 399 s sur T4.
- **Sources** : les 2 sources attendues ont été consultées, donc un rappel des sources de 1.
- **Pannes repérées par `detect_failures`** : FM-1.3 (délégation répétée) et FM-1.1 (4 phrases sans citation valide).
- **Sur le fond** : la note répond à la question. L'article porte sur la pression artérielle, le brevet sur la pression de l'atrium gauche mesurée par un ballonnet œsophagien. La dernière phrase est une conclusion du rédacteur, mal appuyée par la citation p. 6.
- **Correction apportée ensuite dans le notebook** : `normalize_citations` réécrit `[EP0615422, …]` en `[brevet:EP0615422]` après les spécialistes et le rédacteur. La trace exportée par la cellule `export_trace` donne aussi les arguments de chaque appel d'outil.
