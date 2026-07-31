# ============================================================================
#  DIRECT PREDICTOR BENCHMARK — LogS(mol/L) on BigSolDB v2.1
#  Uni-Mol2  vs  ML-фичи (all / rdkit_only / morgan_only)
# ----------------------------------------------------------------------------
#  Считаем метрики ПОСЛЕДОВАТЕЛЬНО: сначала Uni-Mol2, затем ML-режимы —
#  на ИДЕНТИЧНОМ множестве строк (пересечение по молекула+температура[+раств.]),
#  чтобы сравнение representation'ов было честным head-to-head.
#
#  Representation'ы:
#     unimol          — Uni-Mol2 84M вектор солюта (768) + T
#     ml_rdkit_only   — 17 RDKit-дескрипторов солюта [+ раств.] + T
#     ml_morgan_only  — Morgan FP r=2/512 солюта   [+ раств.] + T
#     ml_all          — RDKit + Morgan             [+ раств.] + T
#
#  Стратегии: water (только вода) | allsolv (все растворители, +фичи раств.)
#
#  Модели:
#     ML : RandomForest, XGBoost, LightGBM, CatBoost
#     TFM: TabPFN-2.5 (cloud, JWT), TabPFN v3 (HF-gated)
#  Сплит : leave-molecule-out (GroupKFold по InChIKey солюта)
#  Метрики: MAE, RMSE, R² (mean ± std по фолдам)
# ============================================================================

# %% ========================= CELL 0: INSTALL (Colab) =======================
#  Раскомментируй в Colab:
# !pip install -q unimol-tools huggingface_hub pyarrow rdkit
# !pip install -q xgboost lightgbm catboost
# !pip install -q tabpfn tabpfn_client        # 2.5 = cloud client, v3 = local

# %% ========================= CELL 1: SILENCE NUMBA/UNIMOL ===================
import os, logging
os.environ['NUMBA_DEBUG'] = '0'
os.environ['NUMBA_DEBUG_FRONTEND'] = '0'
os.environ.setdefault('NUMBA_CACHE_DIR', '/content/numba_cache')
logging.basicConfig(level=logging.WARNING, force=True)
for _n in ['numba', 'numba.core', 'Uni-Mol Tools', 'unimol_tools',
           'unimol_tools.data.conformer', 'unimol_tools.tasks.trainer']:
    lg = logging.getLogger(_n); lg.setLevel(logging.WARNING); lg.propagate = False

# %% ========================= CELL 2: CONFIG + TOKENS ========================
import time, pickle, warnings, contextlib, io
from dataclasses import dataclass, field
import numpy as np
import pandas as pd

from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, AllChem
RDLogger.DisableLog('rdApp.*')

from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold
from sklearn.decomposition import PCA
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
warnings.filterwarnings('ignore')

# ---- TabPFN credentials (аккаунты пользователя) ----
TABPFN_TOKEN  = os.environ.get("TABPFN_TOKEN",  "")
TABPFN_TOKEN2 = os.environ.get("TABPFN_TOKEN2", "")
HF_TOKEN      = os.environ.get("HF_TOKEN",      "")

@dataclass
class Config:
    bigsoldb_csv: str = "BigSolDBv2.1.csv"
    unimol_pkl:   str = "unimol2_84m_embeddings_bigsoldb_v2.1.pkl"
    water_name:   str = "water"
    fp_bits:      int = 512      # Morgan FP (как в Регрессия_4_стратегии)
    fp_radius:    int = 2
    n_splits:     int = 5        # leave-molecule-out folds
    seed:         int = 42
    tabpfn_max_feats: int = 500
    tabpfn_max_rows:  int = 10000
    run_tabpfn:   bool = True
    compute_missing_unimol: bool = True   # доген embeddings через UniMolRepr если нет в pkl
    max_atoms_unimol: int = 120
    strategies:   tuple = ("water", "allsolv")

CFG = Config()
np.random.seed(CFG.seed)

# %% ========================= CELL 3: DATA ===================================
def load_bigsoldb(path):
    df = pd.read_csv(path)
    df = df.dropna(subset=["SMILES_Solute", "Solvent", "Temperature_K", "LogS(mol/L)"])
    df = df.rename(columns={"LogS(mol/L)": "logS", "Temperature_K": "T"})
    df["Solvent"] = df["Solvent"].astype(str).str.lower().str.strip()
    print(f"[data] BigSolDB: {len(df):,} строк | {df['SMILES_Solute'].nunique()} молекул "
          f"| {df['Solvent'].nunique()} растворителей")
    return df.reset_index(drop=True)

# %% ========================= CELL 4: ML FEATURIZERS ========================
#  Дескрипторы и Morgan FP — идентичны Регрессия_4_стратегии.
_DESC_NAMES = ['MolWt','MolLogP','NumHDonors','NumHAcceptors','TPSA','RingCount',
    'FractionCSP3','NumAliphaticRings','NumAromaticRings','NumValenceElectrons',
    'NumRotatableBonds','NumHeteroatoms','NHOHCount','NOCount',
    'NumSaturatedRings','HeavyAtomCount','HeavyAtomMolWt']
_DESC_FUNCS = [Descriptors.MolWt, Descriptors.MolLogP, Descriptors.NumHDonors,
    Descriptors.NumHAcceptors, Descriptors.TPSA, Descriptors.RingCount,
    Descriptors.FractionCSP3, Descriptors.NumAliphaticRings,
    Descriptors.NumAromaticRings, Descriptors.NumValenceElectrons,
    Descriptors.NumRotatableBonds, Descriptors.NumHeteroatoms,
    Descriptors.NHOHCount, Descriptors.NOCount, Descriptors.NumSaturatedRings,
    Descriptors.HeavyAtomCount, Descriptors.HeavyAtomMolWt]

def rdkit_desc(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None: return None
    try:    return np.array([f(m) for f in _DESC_FUNCS], dtype=np.float32)
    except: return None

def morgan_fp(smi, n_bits=CFG.fp_bits, radius=CFG.fp_radius):
    m = Chem.MolFromSmiles(smi)
    if m is None: return None
    gen = AllChem.GetMorganGenerator(radius=radius, fpSize=n_bits)
    return np.array(gen.GetFingerprint(m), dtype=np.float32)

def build_ml_cache(smiles_iter):
    desc, fp = {}, {}
    for s in set(smiles_iter):
        desc[s] = rdkit_desc(s)
        fp[s]   = morgan_fp(s)
    ok = sum(v is not None for v in desc.values())
    print(f"[feat] RDKit+Morgan: {ok}/{len(desc)} валидных молекул")
    return desc, fp

def inchikey_cache(smiles_iter):
    out = {}
    for s in set(smiles_iter):
        m = Chem.MolFromSmiles(s); out[s] = Chem.MolToInchiKey(m) if m else s
    return out

# %% ========================= CELL 5: UNI-MOL2 EMBEDDINGS ====================
def load_unimol_pkl(path):
    if not os.path.exists(path):
        print(f"[warn] Uni-Mol2 pkl не найден: {path}")
        return {}
    with open(path, "rb") as f: d = pickle.load(f)
    emb = {s: np.asarray(v, np.float32).ravel() for s, v in d["embeddings"].items()}
    print(f"[data] Uni-Mol2 pkl: {len(emb)} молекул | dim={d.get('dim','?')}")
    return emb

def init_unimol():
    """Инициализация Uni-Mol2 84M (как в Untitled30)."""
    from unimol_tools import UniMolRepr
    with contextlib.redirect_stdout(io.StringIO()):
        clf = UniMolRepr(data_type='molecule', model_name='unimolv2',
                         model_size='84m', remove_hs=False, use_gpu=True)
    print('[unimol] UniMolRepr ready')
    return clf

def compute_unimol_embeddings(smiles_list, clf, cfg=CFG, batch=64):
    """Доген embeddings для недостающих SMILES. Возвращает {smi: vec}."""
    def n_atoms(s):
        m = Chem.MolFromSmiles(s); return m.GetNumHeavyAtoms() if m else 999
    work = [s for s in smiles_list if n_atoms(s) <= cfg.max_atoms_unimol]
    out = {}
    for i in range(0, len(work), batch):
        b = work[i:i+batch]
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                r = clf.get_repr(b, return_atomic_reprs=False)
            arr = np.asarray(r['cls_repr'] if isinstance(r, dict) else r, np.float32)
            for s, v in zip(b, arr): out[s] = v.ravel()
        except Exception as e:
            print(f"[unimol] batch fail: {str(e)[:60]}")
    print(f"[unimol] дополнительно посчитано {len(out)} embeddings")
    return out

def get_embeddings(df, cfg=CFG):
    emb = load_unimol_pkl(cfg.unimol_pkl)
    need = set(df["SMILES_Solute"].unique()) - set(emb)
    if need and cfg.compute_missing_unimol:
        print(f"[unimol] не хватает {len(need)} embeddings → считаю через UniMolRepr")
        try:
            clf = init_unimol()
            emb.update(compute_unimol_embeddings(sorted(need), clf, cfg))
        except Exception as e:
            print(f"[unimol] инициализация не удалась: {str(e)[:80]}")
    return emb

# %% ========================= CELL 6: REPRESENTATIONS =========================
def build_representations(df, strategy, desc, fp, emb, cfg=CFG):
    """
    Возвращает (reps, y, groups):
      reps = {rep_name: X}  — все на ОДНОМ множестве строк (пересечение).
    """
    sol = df["SMILES_Solute"]
    has_desc = sol.map(lambda s: desc.get(s) is not None)
    has_fp   = sol.map(lambda s: fp.get(s)   is not None)
    has_emb  = sol.map(lambda s: s in emb) if emb else pd.Series(False, index=df.index)

    if strategy == "water":
        base = (df["Solvent"] == cfg.water_name) & has_desc & has_fp
        keep = base & (has_emb if emb else True)      # пересечение включает unimol
        sub  = df[keep].copy()
        Xd = np.stack(sub["SMILES_Solute"].map(lambda s: desc[s]).values)
        Xf = np.stack(sub["SMILES_Solute"].map(lambda s: fp[s]).values)
        T  = sub["T"].values.reshape(-1, 1).astype(np.float32)
        reps = {
            "ml_rdkit_only":  np.hstack([Xd, T]),
            "ml_morgan_only": np.hstack([Xf, T]),
            "ml_all":         np.hstack([Xd, Xf, T]),
        }
        if emb:
            Xe = np.stack(sub["SMILES_Solute"].map(lambda s: emb[s]).values)
            reps["unimol"] = np.hstack([Xe, T])

    elif strategy == "allsolv":
        slv = df.get("SMILES_Solvent").astype(str)
        slv_desc = {s: rdkit_desc(s) for s in slv.unique()}
        slv_fp   = {s: morgan_fp(s)  for s in slv.unique()}
        has_sd = slv.map(lambda s: slv_desc.get(s) is not None)
        keep = has_desc & has_fp & has_sd
        sub  = df[keep].copy()
        ss   = sub["SMILES_Solvent"].astype(str)
        Xd  = np.stack(sub["SMILES_Solute"].map(lambda s: desc[s]).values)
        Xf  = np.stack(sub["SMILES_Solute"].map(lambda s: fp[s]).values)
        Svd = np.stack(ss.map(lambda s: slv_desc[s]).values)
        Svf = np.stack(ss.map(lambda s: slv_fp[s]).values)
        T   = sub["T"].values.reshape(-1, 1).astype(np.float32)
        reps = {
            "ml_rdkit_only":  np.hstack([Xd, Svd, T]),
            "ml_morgan_only": np.hstack([Xf, Svf, T]),
            "ml_all":         np.hstack([Xd, Xf, Svd, Svf, T]),
        }
    else:
        raise ValueError(strategy)

    y  = sub["logS"].values.astype(np.float32)
    ik = inchikey_cache(sub["SMILES_Solute"])
    groups = sub["SMILES_Solute"].map(ik).values
    print(f"[{strategy}] строк={len(sub)} | молекул={len(set(groups))} | "
          f"reps={ {k: v.shape[1] for k, v in reps.items()} }")
    return reps, y, groups

# %% ========================= CELL 7: MODEL ZOO ==============================
def get_ml_models(seed=CFG.seed):
    from sklearn.ensemble import RandomForestRegressor
    models = {"RandomForest": RandomForestRegressor(n_estimators=400, n_jobs=-1,
                                                    random_state=seed)}
    try:
        from xgboost import XGBRegressor
        models["XGBoost"] = XGBRegressor(n_estimators=600, learning_rate=0.05,
            max_depth=6, subsample=0.8, colsample_bytree=0.8, n_jobs=-1,
            random_state=seed)
    except ImportError: print("[skip] xgboost")
    try:
        from lightgbm import LGBMRegressor
        models["LightGBM"] = LGBMRegressor(n_estimators=800, learning_rate=0.05,
            num_leaves=63, subsample=0.8, colsample_bytree=0.8, n_jobs=-1,
            random_state=seed, verbose=-1)
    except ImportError: print("[skip] lightgbm")
    try:
        from catboost import CatBoostRegressor
        models["CatBoost"] = CatBoostRegressor(iterations=800, learning_rate=0.05,
            depth=6, random_seed=seed, verbose=0)
    except ImportError: print("[skip] catboost")
    return models

def get_tfm_models(seed=CFG.seed):
    """TabPFN-2.5 (cloud, JWT) + TabPFN v3 (HF-gated local)."""
    tfm = {}
    # --- TabPFN-2.5 : облачный клиент, JWT-токен пользователя ---
    try:
        import tabpfn_client
        tabpfn_client.set_access_token(TABPFN_TOKEN)
        from tabpfn_client import TabPFNRegressor as CloudReg
        tfm["TabPFN-2.5"] = CloudReg()
        print("[tfm] TabPFN-2.5 (cloud) готов")
    except Exception as e:
        print(f"[skip] TabPFN-2.5: {str(e)[:70]}")
    # --- TabPFN v3 : gated веса с HuggingFace ---
    try:
        from huggingface_hub import login
        login(token=HF_TOKEN, add_to_git_credential=False)
        from tabpfn import TabPFNRegressor as LocalReg   # v3-сборка
        tfm["TabPFN-v3"] = LocalReg(device="auto")
        print("[tfm] TabPFN-v3 (local, HF) готов")
    except Exception as e:
        print(f"[skip] TabPFN-v3: {str(e)[:70]}")
    return tfm

# %% ========================= CELL 8: CV (leave-molecule-out) ================
def _fit_predict(model, Xtr, ytr, Xte, is_tfm, cfg=CFG):
    sc = StandardScaler().fit(Xtr)
    Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
    if is_tfm:
        if Xtr.shape[1] > cfg.tabpfn_max_feats:              # лимит фич TFM → PCA
            k = min(cfg.tabpfn_max_feats, Xtr.shape[0] - 1)
            p = PCA(n_components=k, random_state=cfg.seed).fit(Xtr)
            Xtr, Xte = p.transform(Xtr), p.transform(Xte)
        if Xtr.shape[0] > cfg.tabpfn_max_rows:               # лимит строк TFM → сабсэмпл
            idx = np.random.RandomState(cfg.seed).choice(
                Xtr.shape[0], cfg.tabpfn_max_rows, replace=False)
            Xtr, ytr = Xtr[idx], ytr[idx]
    model.fit(Xtr, ytr)
    return model.predict(Xte)

def _fresh(proto):
    return proto.__class__(**proto.get_params()) if hasattr(proto, "get_params") else proto

def cross_validate(models, X, y, groups, is_tfm=False, cfg=CFG):
    gkf = GroupKFold(n_splits=cfg.n_splits)
    sc = {n: {"MAE": [], "RMSE": [], "R2": []} for n in models}
    for fold, (tr, te) in enumerate(gkf.split(X, y, groups)):
        for name, proto in models.items():
            try:
                t0 = time.time()
                yp = _fit_predict(_fresh(proto), X[tr], y[tr], X[te], is_tfm, cfg)
                sc[name]["MAE"].append(mean_absolute_error(y[te], yp))
                sc[name]["RMSE"].append(mean_squared_error(y[te], yp) ** 0.5)
                sc[name]["R2"].append(r2_score(y[te], yp))
                print(f"    fold {fold+1} | {name:<14} R²={sc[name]['R2'][-1]:+.3f}"
                      f" ({time.time()-t0:.0f}s)", flush=True)
            except Exception as e:
                # авто-переключение на TOKEN2 при дневном лимите TabPFN cloud
                if is_tfm and "TabPFN-2.5" == name and "limit" in str(e).lower():
                    try:
                        import tabpfn_client
                        tabpfn_client.set_access_token(TABPFN_TOKEN2)
                        yp = _fit_predict(_fresh(proto), X[tr], y[tr], X[te], True, cfg)
                        sc[name]["MAE"].append(mean_absolute_error(y[te], yp))
                        sc[name]["RMSE"].append(mean_squared_error(y[te], yp) ** 0.5)
                        sc[name]["R2"].append(r2_score(y[te], yp))
                        print(f"    fold {fold+1} | {name:<14} ⚠️ TOKEN2 → "
                              f"R²={sc[name]['R2'][-1]:+.3f}")
                        continue
                    except Exception as e2: e = e2
                print(f"    fold {fold+1} | {name:<14} ❌ {str(e)[:70]}")
    return sc

def rows_from_scores(sc, strategy, rep, family):
    out = []
    for n, d in sc.items():
        if not d["R2"]: continue
        out.append({"strategy": strategy, "representation": rep,
            "family": family, "model": n,
            "MAE": np.mean(d["MAE"]), "MAE_std": np.std(d["MAE"]),
            "RMSE": np.mean(d["RMSE"]), "RMSE_std": np.std(d["RMSE"]),
            "R2": np.mean(d["R2"]), "R2_std": np.std(d["R2"]),
            "n_folds": len(d["R2"])})
    return out

# %% ========================= CELL 9: MAIN RUN ==============================
def run_benchmark(cfg=CFG):
    print("=" * 78)
    print("DIRECT PREDICTOR BENCHMARK — Uni-Mol2 vs ML  (LogS / BigSolDB v2.1)")
    print("=" * 78)
    df = load_bigsoldb(cfg.bigsoldb_csv)
    desc, fp = build_ml_cache(df["SMILES_Solute"])
    emb = get_embeddings(df, cfg)

    ml  = get_ml_models(cfg.seed)
    tfm = get_tfm_models(cfg.seed) if cfg.run_tabpfn else {}

    all_rows = []
    for strat in cfg.strategies:
        print("\n" + "─" * 78 + f"\nСТРАТЕГИЯ: {strat}\n" + "─" * 78)
        reps, y, groups = build_representations(df, strat, desc, fp, emb, cfg)

        # ── СНАЧАЛА Uni-Mol2 (если есть в этой стратегии) ──
        rep_order = (["unimol"] if "unimol" in reps else []) + \
                    ["ml_rdkit_only", "ml_morgan_only", "ml_all"]
        for rep in rep_order:
            if rep not in reps: continue
            X = reps[rep]
            print(f"\n  ▶ representation = {rep}  (X={X.shape})")
            print("    · ML-модели:")
            all_rows += rows_from_scores(cross_validate(ml, X, y, groups, False, cfg),
                                         strat, rep, "ML")
            if tfm:
                print("    · TFM-модели:")
                all_rows += rows_from_scores(cross_validate(tfm, X, y, groups, True, cfg),
                                             strat, rep, "TFM")

    res = (pd.DataFrame(all_rows)
           .sort_values(["strategy", "representation", "R2"], ascending=[True, True, False])
           .reset_index(drop=True))

    print("\n" + "=" * 78 + "\nИТОГОВАЯ ТАБЛИЦА МЕТРИК\n" + "=" * 78)
    with pd.option_context("display.float_format", lambda v: f"{v:.4f}",
                           "display.max_rows", None, "display.width", 200):
        print(res.to_string(index=False))

    # ── Сводная сравнительная таблица: Uni-Mol vs ML по R² ──
    print("\n" + "=" * 78 + "\nСРАВНЕНИЕ representation'ов (R², mean по фолдам)\n" + "=" * 78)
    for strat in res["strategy"].unique():
        piv = (res[res["strategy"] == strat]
               .pivot_table(index="model", columns="representation", values="R2"))
        print(f"\n[{strat}]")
        with pd.option_context("display.float_format", lambda v: f"{v:.3f}"):
            print(piv.to_string())

    # ── best-ML vs best-TFM (по каждой связке strategy × representation) ──
    print("\n" + "=" * 78 + "\nBEST-ML vs BEST-TFM (по R²)\n" + "=" * 78)
    best_rows = []
    for (strat, rep), grp in res.groupby(["strategy", "representation"]):
        for fam in ["ML", "TFM"]:
            g = grp[grp["family"] == fam]
            if not len(g): continue
            b = g.loc[g["R2"].idxmax()]
            best_rows.append({"strategy": strat, "representation": rep,
                "family": fam, "best_model": b["model"],
                "MAE": b["MAE"], "RMSE": b["RMSE"], "R2": b["R2"]})
    best_df = pd.DataFrame(best_rows).sort_values(
        ["strategy", "representation", "family"]).reset_index(drop=True)
    with pd.option_context("display.float_format", lambda v: f"{v:.4f}",
                           "display.max_rows", None, "display.width", 200):
        print(best_df.to_string(index=False))

    # глобальные победители
    for fam in ["ML", "TFM"]:
        sub = res[res["family"] == fam]
        if len(sub):
            b = sub.loc[sub["R2"].idxmax()]
            print(f"\n★ GLOBAL best {fam}: {b['model']} @ {b['strategy']}/{b['representation']}"
                  f"  R²={b['R2']:.3f}  MAE={b['MAE']:.3f}  RMSE={b['RMSE']:.3f}")

    res.to_csv("direct_predictor_benchmark_results.csv", index=False)
    best_df.to_csv("direct_predictor_benchmark_best.csv", index=False)
    print("\n[saved] direct_predictor_benchmark_results.csv  +  ..._best.csv")
    return res, best_df

if __name__ == "__main__":
    results_df, best_df = run_benchmark(CFG)
