import json, warnings
warnings.filterwarnings("ignore")
from hgnn import *

out = {}
# 1) Prediction across seeds
runs = []
for s in [42, 1, 2, 3, 4]:
    m, p, h, best, ep = train(s)
    r, flags = evaluate(p); r["seed"] = s; r["best_epoch"] = ep; runs.append(r)
    if s == 42: P0, H0, FLAGS0 = p, h, flags
    print("seed", s, round(r["test_prauc"], 4), r["tp"], r["fp"], r["by_arch"], flush=True)
out["runs"] = runs

# 2) Ring discovery from actor embeddings (seed 42), with k-robustness
T, V = actor_table(H0)
ring_res = {}
for k in [8, 12, 16, 20]:
    Tk, st, ring = find_ring(T, V, k=k)
    members = Tk[Tk.cluster == ring]
    ring_res[k] = dict(size=len(members), planted_in=int(members.planted.sum()), planted_total=int(T.planted.sum()),
                       fit_apps=int(st.loc[ring, "n"]), fit_fraud=int(st.loc[ring, "k"]), rate=float(st.loc[ring, "rate"]),
                       non_planted=members[~members.planted].actor.tolist(),
                       planted_missing=sorted(set(T[T.planted].actor) - set(members.actor)))
    if k == 12: T12, ring12, members12, st12 = Tk, ring, members, st
out["ring_by_k"] = ring_res
out["ring12_members"] = members12[["actor", "role", "n", "k"]].to_dict("records")
out["cluster_stats12"] = st12.sort_values("rate", ascending=False).head(4).reset_index().to_dict("records")

# 3) Attach new (test) applications to the discovered ring
ring_set = {(r, a) for r, a in zip(members12.role, members12.actor)}
yt = y.loc[te].values; arch = df.loc[te].fraud_archetype.values
att = np.array([sum((c, str(df.at[i, c])) in ring_set for c in STRICT) for i in te])
pt = P0[nF + nV:]
out["attach"] = dict(
    fraud_attached={a: f"{int(((att > 0) & (yt == 1) & (arch == a)).sum())}/{int(((yt == 1) & (arch == a)).sum())}"
                    for a in ["Collusive_Ring", "Synthetic_Shell", "Bust_Out"]},
    clean_attached=int(((att > 0) & (yt == 0)).sum()), clean_total=int((yt == 0).sum()),
    flagged_and_attached=int(((FLAGS0) & (att > 0)).sum()), flagged=int(FLAGS0.sum()),
    clean_attached_flagged=int(((att > 0) & (yt == 0) & FLAGS0).sum()))
# example card: highest-scored test collusive app
idx = [j for j, i in enumerate(te) if arch[j] == "Collusive_Ring"]
j = max(idx, key=lambda j: pt[j]); i = te[j]
out["card"] = dict(app=df.at[i, "loan_application_id"], score=float(pt[j]), archetype=arch[j],
                   actors=[dict(role=c, actor=str(df.at[i, c]), in_ring=(c, str(df.at[i, c])) in ring_set) for c in STRICT])

# 4) Hidden-label experiment: hide fit labels of every application linked to CA_1 or LVA_2
hide = df.loc[fit, "ca_auditor_id"].isin(["CA_1"]) | df.loc[fit, "lva_id"].isin(["LVA_2"])
mask = torch.tensor(~hide.values)
out["hidden"] = dict(hidden_apps=int(hide.sum()), hidden_fraud=int(y.loc[fit][hide].sum()))
# counting with visible labels only
for a, c in [("CA_1", "ca_auditor_id"), ("LVA_2", "lva_id")]:
    vis = (~hide) & (df.loc[fit, c] == a)
    out["hidden"][f"count_{a}"] = f"{int(y.loc[fit][vis].sum())}/{int(vis.sum())} visible labels"
m2, p2, h2, b2, e2 = train(42, loss_mask=mask)
r2, _ = evaluate(p2); out["hidden"]["eval"] = r2
T2, V2 = actor_table(h2)
hid_res = {}
for k in [8, 12, 16, 20]:
    Tk, st, ring = find_ring(T2, V2, k=k)
    mem = set(Tk[Tk.cluster == ring].actor)
    hid_res[k] = dict(CA_1="CA_1" in mem, LVA_2="LVA_2" in mem, size=len(mem),
                      planted_in=int(Tk[Tk.cluster == ring].planted.sum()))
out["hidden"]["ring_by_k"] = hid_res
# test apps linked to the hidden actors
lt = [j for j, i in enumerate(te) if df.at[i, "ca_auditor_id"] == "CA_1" or df.at[i, "lva_id"] == "LVA_2"]
thr = r2["threshold"]
out["hidden"]["test_linked"] = dict(n=len(lt), fraud=int(yt[lt].sum()),
                                    caught=int(((p2[nF + nV:][lt] >= thr) & (yt[lt] == 1)).sum()))
json.dump(out, open("hgnn_results.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
T12.to_csv("actor_embeddings_clusters.csv", index=False)
np.save("actor_vecs.npy", V)
print(json.dumps({k: out[k] for k in ["ring_by_k", "attach", "card", "hidden", "cluster_stats12"]}, indent=1, default=str))
