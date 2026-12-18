# modif_photo — effet multicolore « overlap »

Retouche photo par débordement (« overlap ») des valeurs de pixels : chaque canal
R, G, B est multiplié puis ramené dans 0–255 par modulo, ce qui crée des bandes de
couleurs psychédéliques qui suivent les dégradés de l'image.

Deux outils qui font le même calcul :

- **`overlap_interactif.html`** : éditeur interactif dans le navigateur (aucune
  installation, tout est calculé en local, aucune photo n'est envoyée).
- **`overlap.py`** : script en ligne de commande pour traiter une photo ou un
  dossier entier.

## Éditeur interactif

Ouvre `overlap_interactif.html` dans Firefox ou Chrome, puis charge une photo.

- **Effet** : mode `wrap` (débordement par canal) ou `rainbow` (teinte selon la
  luminosité), zone de luminosité affectée, adoucissement, intensité, gains et
  décalages par canal.
- **Intensité des couleurs** : multiplicateur par canal (×0 supprime, ×2 double).
- **Luminosité, contraste et saturation**.
- **Garder une couleur** (« color splash ») : les zones rouges, vertes ou bleues
  (teinte ajustable) gardent leur couleur, le reste passe progressivement en noir
  et blanc.
- **Symétrie** : miroirs gauche/droite et haut/bas, 4 quarts, kaléidoscope
  (segments et rotation), avec un centre réglable.
- **Déformation** : tourbillon, loupe ou pincement, vagues horizontales et/ou
  verticales.
- **Contours** : trait (noir par défaut) aux zones de contraste — seuil, lissage,
  épaisseur, douceur, opacité, couleur.
- **Rotation et recadrage** (formats libres ou fixes) : le recadrage découpe le
  résultat complet, effets et fusion compris.
- **Fusion d'images multi-calques** : empiler autant d'images que voulu, entières ou
  découpées (rectangle ou lasso). Chaque calque a son mode de fusion, son opacité,
  ses bords adoucis, sa position, sa taille et sa rotation ; on peut le masquer, le
  dupliquer, le supprimer et changer son ordre.
- Chaque valeur peut être tapée à la main en cliquant sur le chiffre.
- **Enregistrer** exporte le résultat en pleine résolution (JPEG).

L'éditeur affiche la commande `overlap.py` équivalente (sauf la fusion d'images).

## Script

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# un dossier entier, réglages par défaut -> ./output/
.venv/bin/python overlap.py ~/Pictures/mes_photos

# exemple de réglages
.venv/bin/python overlap.py photo.jpg --mode rainbow --cycles 4 --min 100 \
    --rotate 90 --crop 0.1 0.1 0.8 0.8 --color 1 0 1.5 \
    --brightness 10 --contrast 20 --saturation 30 --edges --edge-threshold 12
```

`.venv/bin/python overlap.py --help` liste toutes les options. Les originaux ne
sont jamais modifiés : les résultats sont écrits dans `-o/--output` (`./output`
par défaut).
