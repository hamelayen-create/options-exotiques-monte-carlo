# Tarification d'options exotiques par Monte-Carlo

[![tests](https://github.com/hamelayen-create/options-exotiques-monte-carlo/actions/workflows/tests.yml/badge.svg)](https://github.com/hamelayen-create/options-exotiques-monte-carlo/actions/workflows/tests.yml)

Rayane Hamel, licence de mathématiques, Sorbonne Université.

Call asiatique arithmétique discret et call down-and-out discret : variables antithétiques, variable de contrôle géométrique de Kemna–Vorst, échantillonnage préférentiel par changement de drift.

Le texte est [`memoire.pdf`](memoire.pdf) (25 pages). Les chiffres de la partie numérique viennent de [`scripts/pricing.py`](scripts/pricing.py) et [`scripts/run_experiments.py`](scripts/run_experiments.py), et sont tous enregistrés dans [`scripts/resultats.json`](scripts/resultats.json).

## Résultats

Paramètres : $S_0 = K = 100$, $r = 5\,\%$, $\sigma = 20\,\%$, $T = 1$ an, 12 dates de constatation, $N = 10^6$ évaluations du payoff, intervalles de confiance à 95 %.

**Call asiatique arithmétique.** La moyenne géométrique a un prix exact (formule de Kemna–Vorst, 5,940). Comme elle est presque parfaitement corrélée à la moyenne arithmétique ($\hat\rho = 0{,}9996$), elle sert de variable de contrôle.

| Méthode | Prix | Demi-largeur IC | Variance ÷ | Efficacité × |
|---|---|---|---|---|
| Monte-Carlo naïf | 6,150 | 0,0167 | 1 | 1 |
| Antithétiques | 6,160 | 0,0116 | 2,08 | 2,63 |
| Contrôle géométrique | 6,156 | 0,00046 | **1 298** | 1 250 |
| Antithétiques + contrôle | 6,156 | 0,00048 | 1 191 | **1 544** |

Pour atteindre la précision du contrôle géométrique, le Monte-Carlo naïf aurait besoin d'environ **1,3 milliard de trajectoires** au lieu d'un million.

**Call down-and-out.** L'échantillonnage préférentiel déplace le drift pour simuler plus souvent les trajectoires qui comptent. Il divise la variance par **9,2** (barrière à 80) et **9,3** (barrière à 60), pour une efficacité de 8,2 et 8,4. Le mémoire mesure aussi l'écart entre surveillance discrète et continue de la barrière.

L'efficacité tient compte du temps de calcul : c'est le rapport des variances divisé par le rapport des temps, à nombre de trajectoires égal.

![Efficacité relative des méthodes](figures/synthese-efficacite.png)

![Demi-largeur de l'intervalle de confiance en fonction de N](figures/asiatique-ic-versus-n.png)

Les quatre droites ont la pente $-1/2$ attendue : la réduction de variance ne change pas la vitesse de convergence en $N^{-1/2}$, elle abaisse la constante.

## Reproduire

```bash
pip install -r requirements.txt   # numpy, matplotlib, pytest
python -m pytest -q               # 12 tests : formules fermées contre Monte-Carlo
python scripts/run_experiments.py
```

Les figures sont écrites dans `figures/` (PDF pour le mémoire, PNG pour cette page).
