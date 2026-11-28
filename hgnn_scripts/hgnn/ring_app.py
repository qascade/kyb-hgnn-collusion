import json, warnings
warnings.filterwarnings("ignore")
from hgnn import *


def app_rings(h, k, min_size=10):
    """Cluster fit-application embeddings; rank clusters by fit fraud rate; assign val/test to nearest centroid."""
    E = h["app"].numpy()
    E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
    km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(E[:nF])
    lab_fit = km.labels_
    lab_new = km.predict(E[nF:])
    yf = y_all[:nF].numpy()
    st = pd.DataFrame({"c": lab_fit, "y": yf}).groupby("c")["y"].agg(["size", "sum"])
    st["rate"] = st["sum"] / st["size"]
    st = st[st["size"] >= min_size].sort_values("rate", ascending=False)
    return lab_fit, lab_new, st


def summarise(h, p, flags, k, hidden=None):
    lab_fit, lab_new, st = app_rings(h, k)
    rings = st[st.rate >= 0.5].index.tolist()          # fraud-dominated clusters = rings
    archF = df.loc[fit].fraud_archetype.values
    yf = y_all[:nF].numpy()
    res = dict(k=k, rings=[])
    for c in rings:
        inr = lab_fit == c
        # actors whose fit applications fall mostly inside this ring
        mem = []
        for col in STRICT:
            if col == "borrower_entity_id": continue
            s = pd.DataFrame({"a": df.loc[fit, col].astype(str).values, "in": inr})
            g = s.groupby("a")["in"].agg(["size", "sum"])
            g = g[(g["size"] >= 3) & (g["sum"] / g["size"] >= 0.5)]
            mem += g.index.tolist()
        res["rings"].append(dict(cluster=int(c), apps=int(inr.sum()), fraud=int(yf[inr].sum()),
            rate=float(yf[inr].mean()),
            arch={a: int(((archF == a) & inr).sum()) for a in ["Collusive_Ring", "Synthetic_Shell", "Bust_Out"]},
            actors=sorted(mem), planted=int(sum(a in PLANT for a in mem)), non_planted=[a for a in mem if a not in PLANT]))
    ring_fit = np.isin(lab_fit, rings)
    res["fit_fraud_in_rings"] = f"{int((ring_fit & (yf == 1)).sum())}/{int(yf.sum())}"
    res["fit_clean_in_rings"] = int((ring_fit & (yf == 0)).sum())
    # new applications
    lt = lab_new[nV:]; yt = y_all[nF + nV:].numpy(); arch = df.loc[te].fraud_archetype.values
    att = np.isin(lt, rings)
    res["test_attached"] = {a: f"{int((att & (yt == 1) & (arch == a)).sum())}/{int(((yt == 1) & (arch == a)).sum())}"
                            for a in ["Collusive_Ring", "Synthetic_Shell", "Bust_Out"]}
    res["test_clean_attached"] = int((att & (yt == 0)).sum())
    res["test_flagged_attached"] = f"{int((att & flags).sum())}/{int(flags.sum())}"
    res["test_attached_ring_of"] = {}
    for c in rings:
        a2 = lt == c
        res["test_attached_ring_of"][int(c)] = {a: int((a2 & (yt == 1) & (arch == a)).sum()) for a in ["Collusive_Ring", "Synthetic_Shell", "Bust_Out"]} | {"clean": int((a2 & (yt == 0)).sum())}
    if hidden is not None:
        res["hidden_apps_in_rings"] = f"{int((ring_fit & hidden).sum())}/{int(hidden.sum())}"
        allmem = set(sum([r["actors"] for r in res["rings"]], []))
        res["CA_1_in_ring"] = "CA_1" in allmem; res["LVA_2_in_ring"] = "LVA_2" in allmem
    return res, lab_fit, lab_new, rings


out = {}
m, p, h, b, e = train(42)
r, flags = evaluate(p)
out["main"] = {k: summarise(h, p, flags, k)[0] for k in [8, 12, 16, 20]}
torch.save({"h_app": h["app"], "p": p}, "main_emb.pt")

hide = (df.loc[fit, "ca_auditor_id"].isin(["CA_1"]) | df.loc[fit, "lva_id"].isin(["LVA_2"])).values
m2, p2, h2, b2, e2 = train(42, loss_mask=torch.tensor(~hide))
r2, flags2 = evaluate(p2)
out["hidden"] = {k: summarise(h2, p2, flags2, k, hidden=hide)[0] for k in [8, 12, 16, 20]}
torch.save({"h_app": h2["app"], "p": p2}, "hidden_emb.pt")
json.dump(out, open("ring_app_results.json", "w"), indent=1, default=str)
for part in ["main", "hidden"]:
    for k, v in out[part].items():
        print(part, k, {kk: vv for kk, vv in v.items() if kk != "rings"})
        for rg in v["rings"]:
            print("   ring", rg["cluster"], rg["apps"], rg["fraud"], round(rg["rate"], 3), rg["arch"], "actors", len(rg["actors"]), "planted", rg["planted"], "non", rg["non_planted"][:8])
