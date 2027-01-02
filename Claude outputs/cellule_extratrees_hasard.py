# Même comparaison avec ExtraTrees (10 tirages au lieu de 100, ~20-30 min, mis en cache)
# À coller dans Mathis.ipynb juste après la cellule qui affiche les histogrammes de la partie 3
N_TIRAGES_ET = 10

def scores_cv_et(X, y, sous_ensembles):
    classes, y = np.unique(y, return_inverse=True)
    n_folds = int(min(10, max(2, np.bincount(y).min())))
    folds = list(StratifiedKFold(n_folds, shuffle=True, random_state=42).split(X, y))
    res = []
    for s in sous_ensembles:
        accs = []
        for tr, te in folds:
            n_cl = np.bincount(y[tr], minlength=len(classes))
            poids = (len(tr) / np.maximum(n_cl, 1))[y[tr]]
            pred = extra_trees().fit(X[np.ix_(tr, s)], y[tr], sample_weight=poids).predict(X[np.ix_(te, s)])
            effectifs = np.bincount(y[te], minlength=len(classes))
            justes = np.bincount(y[te][pred == y[te]], minlength=len(classes))
            accs.append(np.mean(justes[effectifs > 0] / effectifs[effectifs > 0]))
        res.append(np.mean(accs))
    return res

fichier = Path("cache_hasard_et.pkl")
if fichier.exists():
    res22_et = pickle.loads(fichier.read_bytes())
else:
    res22_et = {}
    for strat in par_part[0]:
        res22_et[strat] = np.array(Parallel(n_jobs=N_JOBS)(
            delayed(scores_cv_et)(*hctsa[nom], par_part[p][strat][:N_TIRAGES_ET])
            for nom, p in zip(noms_hctsa, part)))
        print(strat, round(res22_et[strat].mean(), 4))
    fichier.write_bytes(pickle.dumps(res22_et))

tab = pd.DataFrame({"Arbre": {s: res22[s][:, :N_TIRAGES_ET].mean() for s in res22_et},
                    "ExtraTrees": {s: res22_et[s].mean() for s in res22_et}})
ref = tab.loc["hasard : toutes"]
for m, r in [("Arbre", res22), ("ExtraTrees", res22_et)]:
    tab[f"gain vs hasard ({m}, pts)"] = 100 * (tab[m] - ref[m])
    tab[f"p ({m})"] = [np.nan if s == "hasard : toutes" else wilcoxon(
        r[s][:, :N_TIRAGES_ET].mean(axis=1), r["hasard : toutes"][:, :N_TIRAGES_ET].mean(axis=1)).pvalue for s in tab.index]
display(tab.sort_values("ExtraTrees").round(4))
