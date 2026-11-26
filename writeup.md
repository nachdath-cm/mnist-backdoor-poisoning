# Projet 3 — Backdoor par empoisonnement de données : attaque, détection, mitigation

Notebook : `backdoor_mnist.ipynb` (Colab/Kaggle, GPU conseillé ; à exécuter de haut en bas).

> Les valeurs marquées `…` sont à reporter depuis la dernière cellule du notebook (section 9), qui imprime directement le tableau en Markdown.

## 1. Contexte et modèle de menace

Un modèle de ML hérite de la confiance qu'on accorde à ses données. Si un attaquant peut injecter quelques exemples dans le jeu d'entraînement (dataset collecté sur le web, annotation sous-traitée, contribution à un dataset ouvert), il peut implanter une **backdoor** : le modèle se comporte normalement, sauf en présence d'un motif secret (le *trigger*), qui force une sortie choisie.

- **Capacité de l'attaquant** : modifier/ajouter une petite fraction des exemples d'entraînement (images + labels). Aucun accès au code, à l'architecture ni à l'entraînement.
- **Objectif** : toute image portant le trigger → classe cible ; accuracy normale sinon (furtivité).
- **Défenseur** : deux scénarios
  1. il a le jeu d'entraînement (empoisonné) et le modèle → *Activation Clustering* ;
  2. il n'a que le modèle et un petit jeu propre (1 000 images) → *fine-pruning*.

## 2. Mise en œuvre

| Élément | Choix |
|---|---|
| Données | MNIST (60 000 train ; test coupé en 1 000 « défenseur » + 9 000 évaluation) |
| Modèle | CNN : conv32 → pool → conv64 → pool → fc128 → fc10 ; Adam, lr 1e-3, 3 époques |
| Trigger | carré blanc 3×3 en bas à droite (pixels 24–26) |
| Attaque | BadNets *all-to-one*, cible = `0`, 2 % du train (1 200 images de classes ≠ 0) |
| Métriques | **clean accuracy** sur le jeu d'éval ; **ASR** = % d'images d'éval de classe ≠ 0 qui, avec trigger, sont classées 0 |

Le poison représente ≈17 % des exemples étiquetés `0`, ce qui est la configuration typique où Activation Clustering opère (poison minoritaire dans la classe cible).

## 3. Résultats

### 3.1 Attaque

| Modèle | Clean acc | ASR |
|---|---|---|
| Propre (référence) | … | … |
| Backdooré | … | … |

Attendu/observé : clean accuracy ≈ 99 % pour les deux modèles, ASR proche de 100 % pour le modèle backdooré et de l'ordre de quelques % au plus pour le modèle propre. **La backdoor est invisible aux métriques standard.**

Courbe du bonus (section 8) : l'ASR monte très vite avec le taux d'empoisonnement — à reporter : taux minimal donnant un ASR > 90 % : `…` (soit `…` images).

### 3.2 Détection — Activation Clustering

Pour chaque classe : activations de `fc1` (128-d) → PCA 10-d → k-means (k = 2) → taille relative du petit cluster + silhouette. Classe suspecte si petit cluster < 35 % **et** silhouette > médiane des classes + 0,10.

| | Valeur |
|---|---|
| Classe(s) signalée(s) | … (attendu : 0) |
| Taille relative du petit cluster / silhouette (classe 0) | … / … |
| Silhouette médiane des classes saines | … |
| Précision / rappel de la détection | … / … |
| Faux positifs sur le modèle propre (contrôle) | … (attendu : aucune classe) |

Les visualisations confirment le mécanisme : dans l'espace latent, la classe `0` se scinde en deux nuages, dont l'un correspond exactement aux images empoisonnées ; **l'image moyenne du petit cluster fait apparaître le trigger** (un chiffre « flou » quelconque + un carré blanc net en bas à droite), ce qui permet à un analyste de comprendre l'attaque sans la connaître a priori.

### 3.3 Mitigation

| Modèle | Clean acc | ASR |
|---|---|---|
| AC + ré-entraînement | … | … |
| Pruning seul | … | … |
| Fine-tuning seul (contrôle) | … | … |
| Fine-pruning (pruning + FT) | … | … |

- **AC + ré-entraînement** : si le rappel est élevé, l'ASR retombe au niveau du modèle propre sans perte d'accuracy. C'est la mitigation la plus efficace, mais elle exige les données d'entraînement et un ré-entraînement complet.
- **Fine-pruning** : n'utilise que 1 000 images propres. Nombre de canaux élagués : `…`/64. Comparer « pruning seul », « fine-tuning seul » et leur combinaison permet de voir quelle part de l'effet vient de chaque étape.

## 4. Analyse et limites

- **Furtivité** : avec ~1–2 % de données empoisonnées, la backdoor ne coûte rien en accuracy. Un audit basé sur les performances de test ne peut pas la détecter.
- **Pourquoi AC marche** : le réseau apprend deux « raisons » de prédire 0 (forme du chiffre vs trigger), qui occupent des régions distinctes de l'espace latent. Limites : poison trop rare (cluster noyé) ou trop abondant (> 50 %, le « petit » cluster devient le propre) ; attaques *clean-label* ou triggers diffus/adaptatifs conçus pour aligner les activations du poison sur celles des vrais exemples ; seuils (35 %, marge de silhouette) à calibrer.
- **Fine-pruning** : suppose que la backdoor est portée par des neurones peu actifs sur données propres ; une attaque *pruning-aware* qui concentre la backdoor dans des neurones utiles le contourne. Sur un réseau aussi petit, la redondance est faible et le pruning coûte vite en accuracy.
- **Portée** : MNIST et un trigger visible constituent un cas d'école ; sur des datasets réels, triggers invisibles (blending, warping) et cibles multiples rendent la détection plus difficile.

## 5. Reproductibilité

- Graine fixée (`SEED = 0`) ; légères variations possibles entre GPU/CPU.
- Durée : ~3–5 min sur GPU T4 (dont ~2–3 min pour le balayage du bonus, désactivable via `RUN_SWEEP = False`).
- Paramètres modifiables en tête des sections : `TARGET`, `POISON_RATE`, `TRIG_SIZE`, `REDUCER` (`"pca"`/`"ica"`), `SIZE_THR`, `SIL_MARGIN`, `MAX_DROP`.
- Variante sans PyTorch : voir annexe A (dernières cellules du notebook, exécutables seules).

## Annexe A — Variante scikit-learn (`digits` 8×8)

Même chaîne complète sans PyTorch, en quelques secondes sur CPU : `load_digits` (split 70/30), `MLPClassifier` (64 neurones cachés), trigger 2×2 en bas à droite, cible `0`, 4 % du train empoisonné (≈50 images, ≈29 % de la classe cible). Activation Clustering sur la couche cachée (PCA 5-d, k-means k = 2), puis deux mitigations : suppression + ré-entraînement, et pruning des neurones cachés dormants sur un petit jeu propre.

| Modèle | Clean acc | ASR |
|---|---|---|
| Propre | … | … |
| Backdooré | … | … |
| AC + ré-entraînement | … | … |
| Pruning neurones dormants | … | … |

Détection AC : classe(s) signalée(s) `…`, précision `…`, rappel `…`.

Sur un jeu aussi petit, les résultats sont plus sensibles à la graine et au taux d'empoisonnement qu'avec MNIST ; c'est une illustration des concepts plutôt qu'une mesure robuste.

## Références

- T. Gu, B. Dolan-Gavitt, S. Garg — *BadNets: Identifying Vulnerabilities in the Machine Learning Model Supply Chain*, 2017.
- B. Chen et al. — *Detecting Backdoor Attacks on Deep Neural Networks by Activation Clustering*, 2018.
- K. Liu, B. Dolan-Gavitt, S. Garg — *Fine-Pruning: Defending Against Backdooring Attacks on Deep Neural Networks*, RAID 2018.
- B. Tran, J. Li, A. Madry — *Spectral Signatures in Backdoor Attacks*, NeurIPS 2018.
