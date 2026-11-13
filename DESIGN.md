# DESIGN.md — charte graphique de quantlab

quantlab est un outil personnel de recherche boursière pour un PEA, consulté chaque matin pour
lire des chiffres, des scores et des graphiques. Le design doit inspirer confiance et se lire vite.
Référence : la presse financière et les billets de banque, encre bleu de Prusse sur papier froid.

Ces règles s'appliquent à tout nouvel onglet. Le thème de base est dans `.streamlit/config.toml`,
les couleurs des graphiques et les retouches CSS dans `src/quantlab/app/theme.py`.

## Couleurs

| Rôle | Nom | Hex | Usage |
|---|---|---|---|
| Fond | Papier | `#F4F6F4` | Fond des pages (gris-vert froid, jamais crème) |
| Fond secondaire | Papier foncé | `#E8ECE8` | Barre latérale, champs, en-têtes de tableau |
| Texte | Encre | `#16243A` | Texte courant et titres |
| Texte atténué | Encre pâle | `#55606E` | Légendes, libellés de métriques |
| Action | Bleu de Prusse | `#1F4E79` | Boutons, liens, curseurs, série principale des graphiques |
| Filet | Filet | `#CBD3CC` | Bordures, séparateurs |
| Hausse / bon | Vert | `#1D7A4E` | Uniquement pour un résultat favorable |
| Baisse / danger | Rouge | `#B3261E` | Uniquement pour un résultat défavorable |
| Prudence | Laiton | `#A86A12` | « À surveiller », série secondaire des graphiques |
| Neutre | Ardoise | `#5E6B78` | Valeurs sans jugement, référence (cours, mise de départ) |

Règle d'or : **une couleur doit signifier quelque chose**. Le vert et le rouge ne servent jamais
de décoration ; une série de données sans jugement est en bleu de Prusse, laiton ou ardoise.

Ordre des couleurs des graphiques : bleu de Prusse, laiton, vert, violet `#6B4C8A`, rouge,
ardoise, bleu clair `#3E8EB5`, olive `#8C7A3D`. Bandes d'incertitude : bleu de Prusse à 10 % et 22 %.

## Typographie

- **Titres** : Newsreader (serif de presse), poids 500. Le titre de page est la seule audace
  typographique : grand (2,9 rem), interlignage serré, léger resserrement des lettres.
- **Texte et interface** : IBM Plex Sans, 15 px.
- **Chiffres** : toujours en chiffres tabulaires (largeur fixe) pour que les colonnes s'alignent.
- **Code** : IBM Plex Mono, seulement pour du code ou des tickers dans le texte.
- Pas de majuscules pour les libellés, pas de mot isolé en italique ou en couleur dans un titre.
- Lignes de légende limitées à 80 caractères.

## Mise en page

- Contenu aligné à gauche, largeur maximale 1 320 px.
- Chaque page : titre, une phrase qui dit ce que fait la page, puis le contenu.
- Cartes à filet fin (rayon 6 px), sans ombre, seulement pour regrouper ce qui va ensemble
  (une fiche d'action, un test).
- Navigation par icônes Material sobres ; pas d'emoji dans les titres ni les boutons.
- Les pastilles de couleur (🟢 🟠 🔵 🔴 ⚪) sont réservées aux catégories qu'elles désignent.

## Rédaction

- Phrases simples, voix active, vocabulaire de l'investisseur (« prix d'achat max », pas
  « borne inférieure de valorisation »).
- Un bouton dit ce qu'il fait : « Scanner 38 actions », « Recalculer maintenant ».
- Une page vide ou en erreur dit quoi faire ensuite.
- Toute recommandation rappelle que ce sont des pistes à étudier, pas des conseils.

## Vérification

Avant de publier un changement visuel, capturer chaque onglet avec Playwright
(déjà utilisé dans les tests de rendu) et relire les captures.
