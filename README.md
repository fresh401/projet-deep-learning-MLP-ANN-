# ANN et MLP sur le jeu de données Iris

Devoir individuel de Deep Learning (ANN / MLP), filière IAAD.

- **Auteur :** Arbai Mehdi
- **Encadrant :** M. Mostafa EZZIYYANI
- **Date de remise :** 14/12/2026

## 1. Description

Ce projet étudie le fonctionnement et le réglage d'un réseau de neurones à une couche (ANN), puis d'un perceptron multicouche (MLP), sur le jeu de données Iris (150 fleurs, 4 variables, 3 espèces).

Les réseaux sont **implémentés entièrement en NumPy** (propagation avant, rétropropagation, optimiseurs SGD, RMSprop et Adam). Aucun framework de deep learning (TensorFlow, PyTorch, Keras) n'est utilisé. Scikit-learn sert uniquement à charger le jeu de données, à découper les données et à calculer certaines métriques.

Contenu du travail, selon le plan du devoir :

| Partie | Contenu |
|---|---|
| A | ANN à une couche (softmax + entropie croisée), comparaison avec une sortie sigmoïde |
| B | Comparaison de 5 fonctions d'activation (sigmoïde, tanh, ReLU, Leaky ReLU, ELU) |
| C | Initialisations (zéro, constante, aléatoire, Xavier, He), taux d'apprentissage, époques, taille de lot, nombre de neurones, optimiseurs, régularisations (L1, L2, Dropout, arrêt précoce) |
| D | MLP et non-linéarité : architectures, preuve de l'effondrement linéaire, XOR, frontières de décision |
| E | Sous-apprentissage, bon ajustement, sur-apprentissage (courbes issues de nos propres entraînements) |
| F | Évaluation finale sur le test : matrice de confusion, accuracy, précision, rappel, spécificité, F1, taux d'erreur, ROC/AUC, précision-rappel |

## 2. Structure du dépôt

```
.
├── projet_ann_mlp.ipynb     # notebook principal (code commenté, exécutable)
├── rapport.tex              # source LaTeX du rapport
├── rapport.pdf              # rapport compilé
├── rapport.docx             # version Word
├── presentation.pptx        # support de soutenance
├── requirements.txt         # dépendances Python
├── README.md                # ce fichier
├── figures/                 # figures générées par le notebook (PNG)
├── tables/                  # tableaux générés au format LaTeX (.tex)
└── results/                 # résultats bruts au format CSV
    ├── recap_toutes_experiences.csv
    └── A_predictions_test.csv
```

Les dossiers `figures/`, `tables/` et `results/` sont **créés ou remplis par le notebook** lors de son exécution.

## 3. Jeu de données

- **Nom :** Iris
- **Source :** UCI Machine Learning Repository, https://archive.ics.uci.edu/dataset/53/iris
- **Auteur :** R. A. Fisher (1936)
- **Licence :** CC BY 4.0 (indiquée sur la page UCI)
- **Date de consultation :** [JJ/MM/2026]
- **Chargement :** `sklearn.datasets.load_iris`. Le fichier est fourni avec scikit-learn : **aucun téléchargement ni connexion Internet n'est nécessaire**.

150 exemples (50 par classe), 4 variables numériques en cm (`sepal_length`, `sepal_width`, `petal_length`, `petal_width`), cible : l'espèce (setosa, versicolor, virginica). Pas de valeur manquante, 1 doublon conservé, 4 valeurs aberrantes sur `sepal_width` conservées.

## 4. Prérequis

- Python 3.9 ou plus récent
- Les bibliothèques de `requirements.txt` : `numpy`, `pandas`, `matplotlib`, `scikit-learn`, `jupyter`, `jinja2` (nécessaire à `DataFrame.to_latex`)
- Pour recompiler le rapport (facultatif) : une distribution LaTeX (TeX Live ou MiKTeX) avec `pdflatex` et les paquets `babel`, `booktabs`, `adjustbox`, `float`, `caption`, `hyperref`, `setspace`

## 5. Installation

```bash
# 1. Se placer dans le dossier du projet
cd chemin/vers/le/projet

# 2. Créer un environnement virtuel (recommandé)
python -m venv venv

# 3. L'activer
#    Linux / macOS :
source venv/bin/activate
#    Windows (PowerShell) :
venv\Scripts\Activate.ps1

# 4. Installer les dépendances
pip install -r requirements.txt
```

## 6. Exécution

### Reproduire toutes les expériences

```bash
jupyter notebook projet_ann_mlp.ipynb
```

Puis : menu **Kernel → Restart & Run All** (ou exécuter les cellules **dans l'ordre**, de haut en bas).

Le notebook :
1. charge et explore les données ;
2. découpe les données (stratifié 70/15/15) et standardise avec les statistiques de l'entraînement ;
3. exécute les parties A à F ;
4. enregistre les figures dans `figures/`, les résultats dans `results/` et les tableaux dans `tables/`.

Temps d'exécution total : [à renseigner après ton exécution, en minutes]. Le balayage sur 5 graines de nombreuses configurations est la partie la plus longue.

### Correction du séparateur décimal des tableaux

Le notebook exporte les tableaux avec un point décimal. Une cellule de post-traitement les convertit en virgule pour le rapport français :

```python
import re, glob
for f in glob.glob("tables/*.tex"):
    s = open(f, encoding="utf-8").read()
    s = re.sub(r"(?<=\d)\.(?=\d)", ",", s)
    open(f, "w", encoding="utf-8").write(s)
```

À exécuter **une seule fois par export**, après la cellule d'export et avant de compiler le rapport.

### Recompiler le rapport

```bash
pdflatex rapport.tex
pdflatex rapport.tex     # deuxième passe : table des matières et références
```

Version Word (mise en page à vérifier manuellement) :

```bash
pandoc rapport.tex -o rapport.docx
```

## 7. Reproductibilité

- **Graine globale :** `SEED = 42`.
- **Répétitions :** chaque configuration est entraînée avec 5 graines (42 à 46) ; les résultats sont des moyennes ± écart-type.
- **Ce que les graines font varier :** l'initialisation des poids et l'ordre des lots. **Le découpage train/validation/test reste fixe** (graine 42) : les écarts-types ne mesurent donc pas la variabilité due au découpage.
- **Pas de fuite de données :** la standardisation est ajustée sur l'entraînement uniquement ; le test n'est jamais utilisé pour régler un hyperparamètre ; le modèle final est choisi sur la loss de validation.
- **Un seul paramètre change à la fois** par rapport à la configuration de base :

| Hyperparamètre | Valeur de base |
|---|---|
| Couche cachée | 8 neurones |
| Activation | ReLU |
| Initialisation | Xavier |
| Sortie / coût | softmax / entropie croisée |
| Optimiseur | SGD, taux d'apprentissage 0,1 |
| Taille de lot | 16 |
| Époques | 300 |
| Régularisation | aucune |

> Les valeurs numériques du rapport correspondent à `SEED = 42`. Si la graine est modifiée, les résultats changent légèrement et le texte du rapport devra être mis à jour.

## 8. Résultats principaux (SEED = 42)

| Élément | Résultat |
|---|---|
| ANN à une couche (15 paramètres) | accuracy de test 0,957 (1 erreur sur 23) |
| XOR | modèle linéaire 0,533 contre MLP 2-8-2 (tanh) 1,000 |
| Meilleure régularisation | arrêt précoce (loss de validation 0,130, arrêt vers 77 époques) |
| Modèle final (4-64-64-3, ReLU, Xavier, SGD, arrêt précoce) | 23/23 corrects sur le test, F1 macro et AUC = 1,000 |

**Réserves.** L'intervalle de confiance à 95 % de l'accuracy finale est d'environ [0,85 ; 1,00]. Les ensembles de validation (22 exemples) et de test (23 exemples) sont très petits, et la sélection du modèle parmi une cinquantaine de configurations sur 22 exemples est optimiste. Sur Iris, quasi linéairement séparable, les réseaux plus profonds n'améliorent pas l'accuracy du modèle linéaire. Le classement favorable à la sigmoïde est un artefact du nombre d'époques fixé à 300. Les détails figurent dans le rapport.

## 9. Sources et code réutilisé

- R. A. Fisher, *The use of multiple measurements in taxonomic problems*, Annals of Eugenics, 1936.
- D. Dua et C. Graff, *UCI Machine Learning Repository*, https://archive.ics.uci.edu
- F. Pedregosa et al., *Scikit-learn: Machine Learning in Python*, JMLR, 2011.
- X. Glorot et Y. Bengio, *Understanding the difficulty of training deep feedforward neural networks*, AISTATS, 2010 (initialisation Xavier).
- K. He et al., *Delving deep into rectifiers*, ICCV, 2015 (initialisation He).
- D. Kingma et J. Ba, *Adam: a method for stochastic optimization*, 2014.
- N. Srivastava et al., *Dropout: a simple way to prevent neural networks from overfitting*, JMLR, 2014.
- M. Ezziyyani, *Suite ANN*, support de cours, filière IAAD (structure du réseau NumPy : propagation avant, rétropropagation, descente de gradient, dropout inversé).

**Outils d'assistance.** [À compléter selon la consigne de l'enseignant : par exemple « Un assistant d'IA générative a été utilisé pour structurer le code et relire le rapport ; l'auteur a vérifié, exécuté et compris l'ensemble du code et des résultats. »]

## 10. Licence

Le code et le rapport sont fournis à des fins pédagogiques. Le jeu de données Iris est sous licence CC BY 4.0 (voir section 3).
