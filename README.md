# Backdoor / data poisoning sur MNIST

Projet de sécurité du ML : implantation d'une backdoor de type **BadNets** par empoisonnement des données d'entraînement d'un petit CNN PyTorch, puis **détection** par *Activation Clustering* et **mitigation** (ré-entraînement sur données filtrées, *fine-pruning*).

## Contenu

| Fichier | Description |
|---|---|
| `backdoor_mnist.ipynb` | Notebook complet (Colab/Kaggle) : attaque, mesure clean accuracy vs attack success rate, Activation Clustering, mitigations, balayage du taux d'empoisonnement. Annexe : variante scikit-learn sur `digits` (8×8), sans PyTorch. |
| `writeup.md` | Rapport : modèle de menace, protocole, résultats, analyse et limites. |

## Exécution

1. Ouvrir `backdoor_mnist.ipynb` dans [Google Colab](https://colab.research.google.com/) (*Fichier → Importer le notebook → GitHub*) ou Kaggle.
2. Activer un GPU (facultatif, mais plus rapide).
3. *Exécuter tout* : MNIST (~11 Mo) est téléchargé automatiquement. Durée : ~3–5 min sur GPU T4.

Dépendances (préinstallées sur Colab/Kaggle) : `torch`, `torchvision`, `scikit-learn`, `numpy`, `pandas`, `matplotlib`.

## Références

- Gu et al., *BadNets*, 2017
- Chen et al., *Detecting Backdoor Attacks on Deep Neural Networks by Activation Clustering*, 2018
- Liu et al., *Fine-Pruning*, RAID 2018
