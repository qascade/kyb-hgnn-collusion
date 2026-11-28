"""Full pipeline with upstream (pre-sanction) KYB/document/workflow/bureau signals added.
Usage: python3 full_pipeline.py <q> <seeds...>
q = upstream signal quality: share of fraud evidence each upstream signal still captures (1.0 = as generated).
"""
import sys, json, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.cluster import KMeans
from xgboost import XGBClassifier
import hgnn as H
from common import fit, val, te

q = float(sys.argv[1]); seeds = [int(s) for s in sys.argv[2:]] or [42]
df = pd.read_pickle("full.pkl")
y = df.is_confirmed_fraud.astype(int)

IDS = ["loan_application_id", "borrower_entity_id", "dsa_id", "fv_agent_id", "ca_auditor_id", "lva_id", "underwriter_id",
       "approver_id", "disbursement_ops_id", "guarantor_id", "primary_mule_account_id", "collections_agent_id"]
TARGET = ["is_confirmed_fraud", "fraud_archetype"]
POST = ["disbursement_utilization_24h_pct", "top_3_counterparty_transfer_pct", "layering_hop_depth_24h", "mule_account_age_days",
        "first_emi_default_flag", "cash_withdrawal_post_disbursement_pct", "new_vendor_addition_24h_count",
        "repayment_account_sweep_flag", "communication_bounce_post_sanction", "fraud_escalation_delay_days"]
MODEL_OUT = ["dsa_high_risk_cluster_pagerank", "collusion_ring_density_index", "gnn_embedding_dim_1", "gnn_embedding_dim_2"]
DECISION = ["sanctioned_amount_inr"]
FEATS = [c for c in df.columns if c not in IDS + TARGET + POST + MODEL_OUT + DECISION]

# columns the generator conditions on the fraud label (notebook Cell 23 list + sourcing channel), restricted to FEATS
COND = [c for c in ["business_vintage_months", "ubo_cibil_score", "gst_vs_bank_turnover_mismatch_pct", "pnl_bank_inflow_variance_pct",
    "gst_filing_regularity_score", "fv_agent_notes_sentiment_score", "bureau_unsecured_exposure_pct", "enquiry_velocity_30d",
    "debt_service_coverage_ratio_dscr", "current_ratio", "debt_to_equity_ratio", "bank_operating_cashflow_ratio",
    "cheque_bounce_inward_12m", "cheque_bounce_outward_12m", "trade_credit_delay_days", "guarantor_cibil_score",
    "doc_visual_tampering_score", "font_layout_inconsistency_score", "bank_statement_editing_flag", "utility_bill_address_match_pct",
    "site_visit_geotag_distance_km", "ca_audit_report_similarity_index", "board_resolution_tampering_flag", "legal_clearance_tat_minutes",
    "lva_fraud_portfolio_density", "dsa_30d_approval_rate", "approval_tat_minutes", "underwriter_override_flag", "off_peak_approval_flag",
    "app_retry_edit_count", "dsa_underwriter_cooccurrence_zscore", "site_photo_exif_delta_hrs", "manual_policy_waiver_count",
    "supervisor_escalation_bypass_flag", "cp_waiver_override_flag", "penny_drop_name_match_score", "net_profit_margin_pct",
    "shared_guarantor_entity_count", "shared_ip_subnet_entity_count", "shared_device_id_entity_count", "shared_address_entity_count",
    "ubo_directorship_cross_count", "ca_shared_entity_portfolio_size", "circular_transaction_ring_score",
    "common_vendor_degree_centrality", "phoenix_entity_similarity_score", "guarantor_cross_link_count",
    "pincode_fraud_risk_index", "gst_registration_age_months", "sourcing_channel", "tax_return_itr_mismatch_flag", "bureau_oldest_tradeline_months"] if c in FEATS]

# ---- signal-quality degradation: each fraud-conditioned value is, with prob 1-q, replaced by a draw from fit clean rows
X = df[FEATS].copy()
rng = np.random.default_rng(2026)
clean_fit = df.loc[fit][y.loc[fit] == 0]
if q < 1:
    for c in COND:
        miss = rng.random(len(df)) > q
        X.loc[miss, c] = rng.choice(clean_fit[c].values, size=int(miss.sum()))

cat = [c for c in FEATS if not pd.api.types.is_numeric_dtype(X[c])]
num = [c for c in FEATS if c not in cat]
Xn = X[num].astype(float)
mu, sd = Xn.loc[fit].mean(), Xn.loc[fit].std().replace(0, 1)
Xn = (Xn - mu) / sd
Xc = pd.get_dummies(X[cat].astype(str)).astype(float)
Xall = pd.concat([Xn, Xc], axis=1)


def pick_thr(pv, yv):
    best = None
    for t in np.unique(pv):
        pr = pv >= t; tp = (pr & (yv == 1)).sum(); fp = (pr & (yv == 0)).sum(); fn = (~pr & (yv == 1)).sum()
        f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0
        if best is None or (f1, -pr.sum()) > best[0]: best = ((f1, -pr.sum()), t)
    return best[1]


def metrics(pv, pt):
    yv, yt = y.loc[val].values, y.loc[te].values
    t = pick_thr(pv, yv); pr = pt >= t
    tp = int((pr & (yt == 1)).sum()); fp = int((pr & (yt == 0)).sum()); fn = int((~pr & (yt == 1)).sum())
    arch = df.loc[te].fraud_archetype.values
    by = {a: int((pr & (yt == 1) & (arch == a)).sum()) for a in ["Collusive_Ring", "Synthetic_Shell", "Bust_Out"]}
    return dict(test_prauc=float(average_precision_score(yt, pt)), test_roc=float(roc_auc_score(yt, pt)),
                tp=tp, fp=fp, f1=2 * tp / (2 * tp + fp + fn), by_arch=by), pr


out = dict(q=q, n_features=len(FEATS), n_cond=len(COND), n_inputs=Xall.shape[1], models={})
yf = y.loc[fit].values
# tabular baselines (application features only, no graph)
lr = LogisticRegression(class_weight="balanced", max_iter=3000, C=0.5).fit(Xall.loc[fit], yf)
out["models"]["Logistic Regression"] = metrics(lr.predict_proba(Xall.loc[val])[:, 1], lr.predict_proba(Xall.loc[te])[:, 1])[0]
xg = XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.9, colsample_bytree=0.8,
                   scale_pos_weight=(yf == 0).sum() / yf.sum(), eval_metric="aucpr", random_state=42, n_jobs=4)
xg.fit(Xall.loc[fit], yf)
out["models"]["XGBoost (application only)"] = metrics(xg.predict_proba(Xall.loc[val])[:, 1], xg.predict_proba(Xall.loc[te])[:, 1])[0]

# ---- HGNN with the full application feature set
H.x_app = torch.tensor(Xall.loc[H.order].values, dtype=torch.float32)


def ring_link(h, flags):
    E = h["app"].numpy(); E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
    km = KMeans(n_clusters=8, n_init=10, random_state=0).fit(E[:H.nF])
    st = pd.DataFrame({"c": km.labels_, "y": yf}).groupby("c")["y"].agg(["size", "sum"]); st["rate"] = st["sum"] / st["size"]
    rings = st[(st["size"] >= 10) & (st.rate >= 0.5)].index.tolist()
    lt = km.predict(E[H.nF + H.nV:]); yt = y.loc[te].values; arch = df.loc[te].fraud_archetype.values
    att = np.isin(lt, rings)
    mem = set()
    for col in H.STRICT:
        if col == "borrower_entity_id": continue
        s = pd.DataFrame({"a": df.loc[fit, col].astype(str).values, "in": np.isin(km.labels_, rings)})
        g = s.groupby("a")["in"].agg(["size", "sum"]); mem |= set(g[(g["size"] >= 3) & (g["sum"] / g["size"] >= 0.5)].index)
    return dict(linked={a: int((att & (yt == 1) & (arch == a)).sum()) for a in ["Collusive_Ring", "Synthetic_Shell", "Bust_Out"]},
                clean_linked=int((att & (yt == 0)).sum()), ring_members=sorted(mem),
                members_planted=int(sum(m in H.PLANT for m in mem)), members_other=sorted(m for m in mem if m not in H.PLANT))


runs = []
for s in seeds:
    m, p, h, best, ep = H.train(s)
    r, flags = metrics(p[H.nF:H.nF + H.nV], p[H.nF + H.nV:])
    r["seed"] = s; r["best_epoch"] = ep
    r["rings"] = ring_link(h, flags)
    runs.append(r); print("seed", s, round(r["test_prauc"], 4), r["tp"], r["fp"], r["by_arch"], r["rings"]["linked"], r["rings"]["clean_linked"], flush=True)
out["models"]["Heterogeneous GNN"] = runs
json.dump(out, open(f"full_q{q}.json", "w"), indent=1, default=str)
for k, v in out["models"].items():
    if isinstance(v, dict): print(k, round(v["test_prauc"], 4), v["tp"], v["fp"], v["by_arch"])
print("features", len(FEATS), "conditioned", len(COND), "inputs", Xall.shape[1])
