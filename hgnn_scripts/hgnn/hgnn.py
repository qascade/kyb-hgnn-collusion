"""Heterogeneous GNN on the application-actor graph (strict roles: no mule, no guarantor).
Inductive protocol: actors are built from fit applications; val/test applications only
receive messages from actors (they never send), mirroring the report's strict GraphSAGE setup.
Also: actor-embedding ring discovery, ring attachment of new applications, hidden-label test.
"""
import sys, json, copy
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from torch_geometric.nn import HeteroConv, SAGEConv
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.cluster import KMeans
from common import df, y, fit, val, te

STRICT = ["borrower_entity_id", "dsa_id", "fv_agent_id", "ca_auditor_id", "lva_id",
          "underwriter_id", "approver_id", "disbursement_ops_id", "collections_agent_id"]
SHORT = {"borrower_entity_id": "bor", "dsa_id": "dsa", "fv_agent_id": "fva", "ca_auditor_id": "ca",
         "lva_id": "lva", "underwriter_id": "uw", "approver_id": "appr",
         "disbursement_ops_id": "ops", "collections_agent_id": "coll"}
PLANT = set([f"DSA_{i}" for i in range(101, 106)] + [f"FVA_{i}" for i in range(11, 15)] +
            [f"CA_{i}" for i in (1, 2, 3)] + [f"LVA_{i}" for i in (1, 2, 3)] +
            [f"UW_{i}" for i in (11, 12, 13)] + ["APPR_1", "APPR_2", "OPS_1", "OPS_2"] +
            [f"COLL_{i}" for i in (1, 2, 3)])

# ---- application features: reconstructable pre-sanction attributes only
APP_CAT = ["constitution_type", "city_tier", "industry_sector", "registered_office_type"]
X = pd.get_dummies(df[APP_CAT].astype(str)).astype(float)
X["ubo_age"] = (df.ubo_age - df.loc[fit].ubo_age.mean()) / df.loc[fit].ubo_age.std()
X["udyam"] = df.udyam_registration_flag.astype(float)
order = list(fit) + list(val) + list(te)          # node order: fit, val, test
pos = {r: i for i, r in enumerate(order)}
nF, nV, nT = len(fit), len(val), len(te)
x_app = torch.tensor(X.loc[order].values, dtype=torch.float32)
y_all = torch.tensor(y.loc[order].values, dtype=torch.float32)

# ---- actor nodes: actors that appear in fit applications (new actors can't be learned)
actors, edges = {}, {}
for c in STRICT:
    vals = df.loc[fit, c].astype(str)
    ids = {a: i for i, a in enumerate(sorted(vals.unique()))}
    actors[c] = ids
    src_fit, dst_fit, src_all, dst_all = [], [], [], []
    for r in order:
        a = str(df.at[r, c])
        if a in ids:
            src_all.append(pos[r]); dst_all.append(ids[a])
            if pos[r] < nF:
                src_fit.append(pos[r]); dst_fit.append(ids[a])
    edges[c] = (torch.tensor([src_fit, dst_fit]), torch.tensor([src_all, dst_all]))
deg = {c: torch.bincount(edges[c][0][1], minlength=len(actors[c])).float() for c in STRICT}


def edge_dict(mode):
    """mode='train': fit apps only. mode='infer': fit apps send to actors; all apps receive."""
    d = {}
    for c in STRICT:
        e_fit, e_all = edges[c]
        d[("app", SHORT[c], SHORT[c])] = e_fit                     # app -> actor (fit only)
        d[(SHORT[c], "rev_" + SHORT[c], "app")] = (e_fit if mode == "train" else e_all).flip(0)
    return d


class HGNN(nn.Module):
    def __init__(self, h=32, emb=16, drop=0.3):
        super().__init__()
        self.emb = nn.ModuleDict({SHORT[c]: nn.Embedding(len(actors[c]), emb) for c in STRICT})
        self.app_in = nn.Linear(x_app.shape[1], h)
        self.act_in = nn.ModuleDict({SHORT[c]: nn.Linear(emb + 1, h) for c in STRICT})
        def conv():
            rel = {}
            for c in STRICT:
                s = SHORT[c]
                rel[("app", s, s)] = SAGEConv((h, h), h)
                rel[(s, "rev_" + s, "app")] = SAGEConv((h, h), h)
            return HeteroConv(rel, aggr="sum")
        self.c1, self.c2 = conv(), conv()
        self.out = nn.Linear(h, 1)
        self.drop = drop

    def forward(self, xa, ed):
        xd = {"app": F.relu(self.app_in(xa))}
        for c in STRICT:
            s = SHORT[c]
            feat = torch.cat([self.emb[s].weight, torch.log1p(deg[c]).unsqueeze(1)], 1)
            xd[s] = F.relu(self.act_in[s](feat))
        h1 = {k: F.dropout(F.relu(v), self.drop, self.training) for k, v in self.c1(xd, ed).items()}
        for k in xd:
            if k not in h1: h1[k] = xd[k]
        h2 = {k: F.relu(v) for k, v in self.c2(h1, ed).items()}
        for k in h1:
            if k not in h2: h2[k] = h1[k]
        return self.out(F.dropout(h2["app"], self.drop, self.training)).squeeze(-1), h2


def train(seed, loss_mask=None, epochs=400, patience=60):
    torch.manual_seed(seed); np.random.seed(seed)
    m = HGNN()
    ed_tr, ed_in = edge_dict("train"), edge_dict("infer")
    mask = torch.ones(nF, dtype=torch.bool) if loss_mask is None else loss_mask
    yf = y_all[:nF]
    pw = torch.tensor([(mask & (yf == 0)).sum() / max((mask & (yf == 1)).sum(), 1)])
    opt = torch.optim.Adam(m.parameters(), lr=0.005, weight_decay=1e-4)
    best, best_state, wait, best_ep = -1, None, 0, 0
    yv = y_all[nF:nF + nV].numpy()
    for ep in range(1, epochs + 1):
        m.train(); opt.zero_grad()
        logit, _ = m(x_app[:nF], ed_tr)
        loss = F.binary_cross_entropy_with_logits(logit[mask], yf[mask], pos_weight=pw)
        loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            p = torch.sigmoid(m(x_app, ed_in)[0]).numpy()
        ap = average_precision_score(yv, p[nF:nF + nV])
        if ap > best + 1e-4: best, best_state, wait, best_ep = ap, copy.deepcopy(m.state_dict()), 0, ep
        else:
            wait += 1
            if wait >= patience: break
    m.load_state_dict(best_state); m.eval()
    with torch.no_grad():
        logit, h = m(x_app, ed_in)
    return m, torch.sigmoid(logit).numpy(), h, best, best_ep


def evaluate(p):
    yv, yt = y_all[nF:nF + nV].numpy(), y_all[nF + nV:].numpy()
    pv, pt = p[nF:nF + nV], p[nF + nV:]
    best = None
    for t in np.unique(pv):
        pr = pv >= t; tp = (pr & (yv == 1)).sum(); fp = (pr & (yv == 0)).sum(); fn = (~pr & (yv == 1)).sum()
        f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0
        if best is None or (f1, -pr.sum()) > best[0]: best = ((f1, -pr.sum()), t)
    t = best[1]; pr = pt >= t
    tp = int((pr & (yt == 1)).sum()); fp = int((pr & (yt == 0)).sum()); fn = int((~pr & (yt == 1)).sum())
    arch = df.loc[te].fraud_archetype.values
    by = {a: f"{int((pr & (yt == 1) & (arch == a)).sum())}/{int(((yt == 1) & (arch == a)).sum())}"
          for a in ["Collusive_Ring", "Synthetic_Shell", "Bust_Out"]}
    return dict(val_prauc=float(average_precision_score(yv, pv)), test_prauc=float(average_precision_score(yt, pt)),
                test_roc=float(roc_auc_score(yt, pt)), tp=tp, fp=fp, fn=fn,
                prec=tp / max(tp + fp, 1), rec=tp / int(yt.sum()), f1=2 * tp / (2 * tp + fp + fn),
                threshold=float(t), by_arch=by), pr


def actor_table(h):
    """Staff/intermediary actors (not borrowers) with their final-layer embeddings and fit stats."""
    rows, vecs = [], []
    for c in STRICT:
        if c == "borrower_entity_id": continue
        s = SHORT[c]; inv = {i: a for a, i in actors[c].items()}
        sub = df.loc[fit]
        g = pd.DataFrame({"a": sub[c].astype(str), "y": y.loc[fit]}).groupby("a")["y"].agg(["size", "sum"])
        for i in range(len(inv)):
            a = inv[i]
            rows.append(dict(actor=a, role=c, n=int(g.loc[a, "size"]), k=int(g.loc[a, "sum"]), planted=a in PLANT))
            vecs.append(h[s][i].numpy())
    return pd.DataFrame(rows), np.vstack(vecs)


def find_ring(T, V, k=12, seed=0, label_col="k"):
    """Cluster actor embeddings; the ring = cluster with highest fit fraud share among its apps."""
    Vn = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-9)
    lab = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(Vn)
    T = T.copy(); T["cluster"] = lab
    stats = T.groupby("cluster").agg(actors=("actor", "size"), n=("n", "sum"), k=(label_col, "sum"))
    stats["rate"] = stats.k / stats.n
    ring = int(stats.rate.idxmax())
    return T, stats, ring
