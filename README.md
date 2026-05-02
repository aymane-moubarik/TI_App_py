# TP_TI - Traitement d'Images Manuel en Python

Application complète **Python / Tkinter** pour le traitement d'images avec implémentation 100% manuelle de tous les filtres. Aucune bibliothèque de traitement d'images externe utilisée (pas de OpenCV, pas de scikit-image, pas de scipy) — tout codé pixel par pixel depuis zéro, y compris la FFT 2D (algorithme de Cooley-Tukey).

---

## Informations générales

| Champ | Valeur |
|---|---|
| Langage | Python 3.x |
| Interface graphique | Tkinter (bibliothèque standard Python) |
| Seule dépendance externe | Pillow (`PIL`) — uniquement pour charger/sauvegarder les images |
| Fichier principal | `tp_ti_manuel.py` (~1040 lignes) |
| Thème UI | Sombre (dark mode : `#1a1a2e` / `#0f3460`) |
| Fenêtre | 1120 × 660 px |

---

## Prérequis

- **Python 3.7** ou version ultérieure
- **Pillow** — la seule dépendance externe (uniquement pour I/O images)

```bash
pip install pillow
```

> Tkinter est inclus nativement dans Python — aucune installation supplémentaire.

---

## Lancement

```bash
python tp_ti_manuel.py
```

---

## Interface utilisateur

L'interface Tkinter en **dark mode** comporte :

- **Barre de titre** bleue avec le nom de l'application
- **Deux panneaux d'affichage** côte à côte :
  - Panneau gauche (bordure bleue `#90caf9`) — Image originale
  - Panneau droit (bordure verte `#a5d6a7`) — Image traitée
- **Une barre de menus** complète donnant accès à toutes les fonctionnalités
- **Une barre de statut** en bas affichant l'opération en cours

---

## Fonctionnalités

### 📁 Fichier

| Option | Description |
|---|---|
| Ouvrir | Charge une image via Pillow (JPEG, PNG, BMP, GIF, TIFF…). Conversion automatique en niveaux de gris `float [0,1]` (coefficients RVB : 0.2989 R + 0.5870 G + 0.1140 B). |
| Enregistrer | Sauvegarde l'image traitée au format choisi via Pillow. |
| Quitter | Ferme l'application. |

---

### 🔧 Opérations ponctuelles

| Opération | Description |
|---|---|
| Contraste | Étirement linéaire de la plage [min, max] → [0, 1]. |
| Histogramme | Affichage de l'histogramme des niveaux de gris dans le panneau droit. |
| Décalage Additif | Ajout d'une constante configurable à chaque pixel (clampé à [0,1]). |
| Inversion | Négatif de l'image : `I_traitée = 1 − I`. |
| Seuillage | Binarisation avec seuil configurable ∈ [0, 1]. |
| Mise à l'échelle | Multiplication par un facteur positif configurable (clampé). |

---

### 🌫️ Bruit

| Opération | Paramètres | Description |
|---|---|---|
| Gaussien | `moyenne`, `variance` | Bruit gaussien généré manuellement via la transformation de **Box-Muller** (`randn()` custom). |
| Poivre & Sel | `densité ∈ [0,1]` | Bruit impulsionnel : pixels aléatoires mis à 0 (poivre) ou 1 (sel). |

---

### 🔵 Filtres passe-bas

#### Filtres linéaires (convolution `conv2d` manuelle)

| Filtre | Noyau | Description |
|---|---|---|
| Moyenneur 3×3 | `ones(3,3)/9` | Lissage uniforme. |
| Moyenneur 5×5 | `ones(5,5)/25` | Lissage uniforme étendu. |
| Gaussien 3×3 | Noyau binomial 3×3 | Approximation gaussienne compacte. |
| Gaussien 5×5 | Noyau de Pascal 5×5 | Approximation gaussienne étendue. |
| Conique 5×5 | Noyau conique 5×5 | Pondération décroissante depuis le centre. |

#### Filtres non-linéaires

| Filtre | Paramètres | Description |
|---|---|---|
| Médian | `taille n` | Tri manuel de la liste de voisinage, padding par réplication, fenêtre n×n. |
| Adaptatif (Wiener) | `taille n` | Lissage adaptatif selon variance locale vs variance globale estimée du bruit. |

---

### 🔴 Filtres passe-haut — Détection de contours

| Filtre | Paramètres | Description |
|---|---|---|
| Gradient | — | Magnitude du gradient par différences finies centrées, normalisée. |
| Sobel | — | Masques Sobel 3×3 en X et Y, magnitude normalisée. |
| Prewitt | — | Masques Prewitt 3×3, magnitude normalisée. |
| Roberts | — | Masques croisés 2×2, magnitude normalisée. |
| Laplacien | `alpha ∈ [0,1]` | Noyau Laplacien paramétré par alpha. |
| Kirsch | — | 8 masques directionnels, réponse maximale retenue. |
| Marr-Hildreth | `sigma`, `seuil` | LoG (Laplacian of Gaussian) + détection des passages par zéro. |
| Marr-Hildreth vs Sobel | — | Comparaison côte à côte des deux détecteurs. |
| Canny | `seuil bas`, `seuil haut`, `sigma` | Pipeline complet : lissage gaussien → gradient Sobel → suppression non-maxima → double seuillage avec hystérésis. |

---

### 📊 Filtrage fréquentiel

**FFT 2D implémentée manuellement** via l'algorithme de **Cooley-Tukey** (radix-2, récursif) avec nombres complexes natifs Python. Inclut `fftshift` manuel pour centrer le spectre.

#### Passe-bas

| Filtre | Paramètres | Description |
|---|---|---|
| Idéal | `D0` | Masque circulaire binaire dans le domaine de Fourier. |
| Butterworth | `D0`, `ordre n` | Transition douce : `H = 1/(1 + (D/D0)^2n)`. |

#### Passe-haut

| Filtre | Paramètres | Description |
|---|---|---|
| Idéal | `D0` | Inverse du passe-bas idéal. |
| Butterworth | `D0`, `ordre n` | `H = 1 − H_PB_Butterworth`. |

#### Filtres avancés

| Filtre | Paramètres | Description |
|---|---|---|
| Rehaussement des HF | `D0`, `facteur k` | `H = 1 + k×(1 − H_PB)` — accentue les détails fins. |
| Passe-Bande | `D1`, `D2` | Laisse passer les fréquences entre D1 et D2. |
| Spectral Local | — | Affiche le spectre log-normalisé `log(1 + |F|)`. |
| Rejet de Bande | `D1`, `D2` | Supprime les fréquences entre D1 et D2. |
| Homomorphique | `γL`, `γH`, `D0`, `c` | Traitement dans le domaine log : sépare illumination et réflectance. |

---

### 🔷 Morphologie mathématique

Élément structurant carré plein, rayon configurable. Padding par réplication (`pad_replicate`) codé manuellement.

| Opération | Description |
|---|---|
| Érosion | Minimum local dans le voisinage (2r+1)×(2r+1). |
| Dilatation | Maximum local dans le voisinage. |
| Ouverture | Érosion puis dilatation — supprime les petits objets clairs. |
| Fermeture | Dilatation puis érosion — comble les petits trous sombres. |
| Gradient Interne | `Image − Érosion` (rayon fixe = 2), normalisé. |
| Gradient Externe | `Dilatation − Image` (rayon fixe = 2), normalisé. |
| Gradient Morphologique (Beucher) | `Dilatation − Érosion` (rayon fixe = 2), normalisé. |

---

## Architecture du code

```
tp_ti_manuel.py  (~1040 lignes — fichier unique)
│
├── Fonctions utilitaires image
│   ├── img_from_pil / img_to_pil   — Conversion PIL ↔ liste 2D float
│   ├── clamp / copy_img / new_img  — Opérations de base
│   ├── normalize                   — Normalisation manuelle [0,1]
│   └── pad_replicate               — Padding par réplication
│
├── Traitement spatial
│   └── conv2d                      — Convolution 2D manuelle
│
├── Traitement fréquentiel
│   ├── fft1d                       — Cooley-Tukey radix-2 récursif
│   ├── next_pow2                   — Arrondi à la puissance de 2 sup.
│   ├── fft2d_shift                 — FFT 2D + fftshift
│   ├── ifft2d_shift                — IFFT 2D + ifftshift
│   └── freq_filter                 — Applique un filtre H(D) dans Fourier
│
├── Morphologie
│   ├── morph_erode                 — Érosion manuelle
│   └── morph_dilate                — Dilatation manuelle
│
├── Filtres spécialisés
│   ├── build_gauss_kernel          — Noyau gaussien 2D avec sigma
│   ├── gauss_smooth                — Lissage gaussien paramétré
│   ├── log_filter                  — Filtre LoG (Marr-Hildreth)
│   └── randn                       — Générateur gaussien (Box-Muller)
│
└── class App                       — Interface Tkinter complète
    ├── __init__ / _build_ui / _build_menus
    ├── ask                         — Boîte de dialogue paramètres générique
    ├── show_trt                    — Affiche l'image traitée + statut
    └── [méthodes op_*]             — Une méthode par opération (~40)
```

---

## Représentation des images

Les images sont stockées en mémoire comme des **listes 2D Python de flottants** dans la plage **[0.0, 1.0]** :

```python
# Accès pixel
valeur = img[y][x]   # float entre 0.0 et 1.0

# Création
img = [[0.0] * width for _ in range(height)]
```

Cette représentation évite toute dépendance à NumPy.

---

## Notes importantes

- **Aucun NumPy, aucun OpenCV, aucune scipy** — seulement Python pur + Pillow pour l'I/O.
- La **FFT 2D** est codée from scratch (Cooley-Tukey radix-2) — les images sont redimensionnées à la puissance de 2 supérieure pour la FFT.
- La **transformation de Box-Muller** est utilisée pour générer des nombres gaussiens sans `random.gauss`.
- Les filtres morphologiques et le filtre médian itèrent pixel par pixel — peuvent être **lents sur de grandes images**.
- L'interface s'adapte à la taille de l'image affichée grâce à `Image.thumbnail()` de Pillow.

---

## Licence

Ce projet est distribué sous licence **MIT** — voir le fichier `LICENSE`.

---

## Auteur

Développé dans le cadre d'un **Travail Pratique de Traitement des Images (TP_TI)** — implémentation pédagogique de zéro pour comprendre les algorithmes de traitement d'images au niveau le plus fondamental.
