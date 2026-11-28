import numpy as np
import pandas as pd

# Set seed for exact reproducibility
np.random.seed(42)

N_SAMPLES = 10000
N_FRAUD = 120  # 1.2% fraud rate
N_CLEAN = N_SAMPLES - N_FRAUD

# ---------------------------------------------------------
# 1. Target & Archetype Assignment
# ---------------------------------------------------------
fraud_flags = np.array([0] * N_CLEAN + [1] * N_FRAUD)

# Archetype distribution among fraud cases:
# Collusive_Ring: 50, Synthetic_Shell: 40, Bust_Out: 30
archetypes = ["Clean"] * N_CLEAN + ["Collusive_Ring"] * 50 + ["Synthetic_Shell"] * 40 + ["Bust_Out"] * 30

# Shuffle indices synchronously
shuffle_idx = np.random.permutation(N_SAMPLES)
is_fraud = fraud_flags[shuffle_idx]
fraud_archetype = np.array(archetypes)[shuffle_idx]

# Helper boolean masks
is_f = (is_fraud == 1)
is_clean = (is_fraud == 0)
is_collusive = (fraud_archetype == "Collusive_Ring")
is_synthetic = (fraud_archetype == "Synthetic_Shell")
is_bustout = (fraud_archetype == "Bust_Out")

data = {}

# ---------------------------------------------------------
# 2. Identifiers & Demographics
# ---------------------------------------------------------
data['loan_application_id'] = [f"APP_{100000 + i}" for i in range(N_SAMPLES)]
data['borrower_entity_id'] = [f"ENT_{500000 + np.random.randint(100000, 900000)}" for _ in range(N_SAMPLES)]
data['constitution_type'] = np.random.choice(["Proprietorship", "PVT_Ltd", "Partnership_LLP"], size=N_SAMPLES, p=[0.58, 0.28, 0.14])
data['city_tier'] = np.random.choice(["Tier_1", "Tier_2", "Tier_3_4"], size=N_SAMPLES, p=[0.52, 0.32, 0.16])

# Tier 3/4 higher risk
pincode_risk = np.random.beta(a=2, b=8, size=N_SAMPLES)
pincode_risk[data['city_tier'] == "Tier_3_4"] += 0.15
data['pincode_fraud_risk_index'] = np.clip(np.round(pincode_risk, 4), 0.0, 1.0)

# Vintage: Fraud entities tend to be younger
vintage = np.random.randint(12, 180, size=N_SAMPLES)
vintage[is_synthetic | is_bustout] = np.random.randint(3, 18, size=np.sum(is_synthetic | is_bustout))
data['business_vintage_months'] = vintage

data['industry_sector'] = np.random.choice(["Trading", "Services", "Manufacturing", "Construction"], size=N_SAMPLES, p=[0.35, 0.30, 0.25, 0.10])
data['registered_office_type'] = np.random.choice(["Owned", "Rented", "Virtual_Coworking"], size=N_SAMPLES, p=[0.40, 0.50, 0.10])
data['ubo_age'] = np.random.randint(22, 68, size=N_SAMPLES)

# CIBIL promoter score
cibil = np.random.normal(745, 40, size=N_SAMPLES).astype(int)
cibil[is_f] = np.random.normal(650, 60, size=np.sum(is_f)).astype(int)
data['ubo_cibil_score'] = np.clip(cibil, 300, 900)

gst_age = vintage + np.random.randint(-6, 6, size=N_SAMPLES)
data['gst_registration_age_months'] = np.clip(gst_age, 1, 200)
data['udyam_registration_flag'] = np.random.choice([1, 0], size=N_SAMPLES, p=[0.78, 0.22])

# ---------------------------------------------------------
# 3. Anonymized Actor Mapping Across Entire Loan Lifecycle
# ---------------------------------------------------------
data['sourcing_channel'] = np.random.choice(["Direct_Sales_Agent", "Digital_Direct", "Bank_Branch"], size=N_SAMPLES, p=[0.62, 0.26, 0.12])
sourcing = np.array(data['sourcing_channel'])
sourcing[is_collusive] = "Direct_Sales_Agent"
data['sourcing_channel'] = sourcing

# Collusive cases pull from concentrated pools to simulate active rings
data['dsa_id'] = [f"DSA_{np.random.randint(101, 106) if is_c else np.random.randint(100, 900)}" for is_c in is_collusive]
data['fv_agent_id'] = [f"FVA_{np.random.randint(11, 15) if is_c else np.random.randint(10, 200)}" for is_c in is_collusive]
data['ca_auditor_id'] = [f"CA_{np.random.randint(1, 4) if is_c or is_s else np.random.randint(10, 500)}" for is_c, is_s in zip(is_collusive, is_synthetic)]
data['lva_id'] = [f"LVA_{np.random.randint(1, 4) if is_c else np.random.randint(10, 150)}" for is_c in is_collusive]
data['underwriter_id'] = [f"UW_{np.random.randint(11, 14) if is_c else np.random.randint(10, 100)}" for is_c in is_collusive]
data['approver_id'] = [f"APPR_{np.random.randint(1, 3) if is_c else np.random.randint(10, 50)}" for is_c in is_collusive]
data['disbursement_ops_id'] = [f"OPS_{np.random.randint(1, 3) if is_c else np.random.randint(10, 80)}" for is_c in is_collusive]
data['guarantor_id'] = [f"GUAR_{np.random.randint(1, 5) if is_c or is_s else np.random.randint(100, 2000)}" for is_c, is_s in zip(is_collusive, is_synthetic)]
data['primary_mule_account_id'] = [f"MULE_{np.random.randint(1, 6) if is_f else np.random.randint(1000, 99999)}" for is_f in is_f]
data['collections_agent_id'] = [f"COLL_{np.random.randint(1, 4) if is_c else np.random.randint(10, 120)}" for is_c in is_collusive]

# ---------------------------------------------------------
# 4. KYB, Legal & Document Authenticity Signals
# ---------------------------------------------------------
gst_bank_mismatch = np.random.exponential(scale=4.0, size=N_SAMPLES)
gst_bank_mismatch[is_f] = np.random.normal(42.0, 12.0, size=np.sum(is_f))
data['gst_vs_bank_turnover_mismatch_pct'] = np.round(np.clip(gst_bank_mismatch, 0.0, 100.0), 2)

pnl_variance = np.random.exponential(scale=5.0, size=N_SAMPLES)
pnl_variance[is_f] = np.random.normal(45.0, 10.0, size=np.sum(is_f))
data['pnl_bank_inflow_variance_pct'] = np.round(np.clip(pnl_variance, 0.0, 100.0), 2)

doc_tamper = np.random.beta(a=1, b=20, size=N_SAMPLES)
doc_tamper[is_synthetic | is_collusive] = np.random.beta(a=8, b=2, size=np.sum(is_synthetic | is_collusive))
data['doc_visual_tampering_score'] = np.round(doc_tamper, 4)

font_inconsistent = np.random.beta(a=1, b=15, size=N_SAMPLES)
font_inconsistent[is_synthetic] = np.random.beta(a=7, b=3, size=np.sum(is_synthetic))
data['font_layout_inconsistency_score'] = np.round(font_inconsistent, 4)

data['bank_statement_pdf_producer'] = np.random.choice(["Bank_Native", "Adobe_User", "iLovePDF_Canva"], size=N_SAMPLES, p=[0.82, 0.12, 0.06])
pdf_editing = np.random.choice([0, 1], size=N_SAMPLES, p=[0.96, 0.04])
pdf_editing[is_synthetic] = np.random.choice([0, 1], size=np.sum(is_synthetic), p=[0.20, 0.80])
data['bank_statement_editing_flag'] = pdf_editing

gst_regularity = np.random.beta(a=10, b=2, size=N_SAMPLES)
gst_regularity[is_f] = np.random.beta(a=2, b=8, size=np.sum(is_f))
data['gst_filing_regularity_score'] = np.round(gst_regularity, 4)

itr_mismatch = np.random.choice([0, 1], size=N_SAMPLES, p=[0.97, 0.03])
itr_mismatch[is_f] = np.random.choice([0, 1], size=np.sum(is_f), p=[0.50, 0.50])
data['tax_return_itr_mismatch_flag'] = itr_mismatch

utility_match = np.random.normal(92.0, 5.0, size=N_SAMPLES)
utility_match[is_synthetic] = np.random.normal(55.0, 15.0, size=np.sum(is_synthetic))
data['utility_bill_address_match_pct'] = np.round(np.clip(utility_match, 0.0, 100.0), 2)

geotag_dist = np.random.exponential(scale=0.3, size=N_SAMPLES)
geotag_dist[is_collusive] = np.random.normal(8.5, 2.5, size=np.sum(is_collusive))
data['site_visit_geotag_distance_km'] = np.round(np.clip(geotag_dist, 0.0, 30.0), 2)

fv_sentiment = np.random.normal(0.65, 0.15, size=N_SAMPLES)
fv_sentiment[is_f] = np.random.normal(-0.15, 0.30, size=np.sum(is_f))
data['fv_agent_notes_sentiment_score'] = np.round(np.clip(fv_sentiment, -1.0, 1.0), 3)

data['ca_auditor_status'] = np.random.choice(["Valid_ICAI", "Flagged_Suspended"], size=N_SAMPLES, p=[0.95, 0.05])
ca_sim = np.random.beta(a=1, b=10, size=N_SAMPLES)
ca_sim[is_collusive | is_synthetic] = np.random.beta(a=9, b=2, size=np.sum(is_collusive | is_synthetic))
data['ca_audit_report_similarity_index'] = np.round(ca_sim, 4)

board_tamper = np.random.choice([0, 1], size=N_SAMPLES, p=[0.98, 0.02])
board_tamper[is_f] = np.random.choice([0, 1], size=np.sum(is_f), p=[0.65, 0.35])
data['board_resolution_tampering_flag'] = board_tamper

data['pan_aadhaar_seeding_status'] = np.random.choice(["Seeded", "Unseeded"], size=N_SAMPLES, p=[0.92, 0.08])

# Legal Verification Agent (LVA) features
lva_tat = np.random.normal(1440, 300, size=N_SAMPLES)  # Clean ~24 hrs
lva_tat[is_collusive] = np.random.normal(120, 30, size=np.sum(is_collusive))  # Rushed ~2 hrs
data['legal_clearance_tat_minutes'] = np.round(np.clip(lva_tat, 15, 4320), 1)

lva_density = np.random.beta(a=1, b=30, size=N_SAMPLES)
lva_density[is_collusive] = np.random.beta(a=7, b=3, size=np.sum(is_collusive))
data['lva_fraud_portfolio_density'] = np.round(lva_density, 4)

# ---------------------------------------------------------
# 5. Operational Telemetry & Insider Collusion
# ---------------------------------------------------------
data['dsa_vintage_months'] = np.random.randint(3, 120, size=N_SAMPLES)

dsa_appr = np.random.normal(0.28, 0.08, size=N_SAMPLES)
dsa_appr[is_collusive] = np.random.normal(0.72, 0.10, size=np.sum(is_collusive))
data['dsa_30d_approval_rate'] = np.round(np.clip(dsa_appr, 0.05, 0.95), 3)

data['underwriter_tenure_months'] = np.random.randint(6, 180, size=N_SAMPLES)

tat = np.random.normal(2160, 400, size=N_SAMPLES)  # Median ~36 hrs
tat[is_collusive] = np.random.normal(180, 45, size=np.sum(is_collusive))  # Rushed ~3 hrs
data['approval_tat_minutes'] = np.round(np.clip(tat, 15, 5000), 1)

uw_override = np.random.choice([0, 1], size=N_SAMPLES, p=[0.94, 0.06])
uw_override[is_collusive] = np.random.choice([0, 1], size=np.sum(is_collusive), p=[0.30, 0.70])
data['underwriter_override_flag'] = uw_override

off_peak = np.random.choice([0, 1], size=N_SAMPLES, p=[0.97, 0.03])
off_peak[is_collusive] = np.random.choice([0, 1], size=np.sum(is_collusive), p=[0.50, 0.50])
data['off_peak_approval_flag'] = off_peak

edits = np.random.poisson(lam=1.2, size=N_SAMPLES)
edits[is_synthetic] = np.random.poisson(lam=6.5, size=np.sum(is_synthetic))
data['app_retry_edit_count'] = edits

cooccur_z = np.random.normal(0.0, 1.0, size=N_SAMPLES)
cooccur_z[is_collusive] = np.random.normal(4.2, 0.8, size=np.sum(is_collusive))
data['dsa_underwriter_cooccurrence_zscore'] = np.round(cooccur_z, 2)

exif_delta = np.random.exponential(scale=0.5, size=N_SAMPLES)
exif_delta[is_collusive] = np.random.normal(18.2, 4.0, size=np.sum(is_collusive))
data['site_photo_exif_delta_hrs'] = np.round(np.clip(exif_delta, 0.0, 72.0), 2)

data['manual_policy_waiver_count'] = np.random.poisson(lam=0.2, size=N_SAMPLES)
data['manual_policy_waiver_count'][is_collusive] = np.random.poisson(lam=2.8, size=np.sum(is_collusive))

escalation_bypass = np.random.choice([0, 1], size=N_SAMPLES, p=[0.98, 0.02])
escalation_bypass[is_collusive] = np.random.choice([0, 1], size=np.sum(is_collusive), p=[0.40, 0.60])
data['supervisor_escalation_bypass_flag'] = escalation_bypass

# Back-Office Ops Features
cp_override = np.random.choice([0, 1], size=N_SAMPLES, p=[0.97, 0.03])
cp_override[is_collusive] = np.random.choice([0, 1], size=np.sum(is_collusive), p=[0.25, 0.75])
data['cp_waiver_override_flag'] = cp_override

penny_drop = np.random.normal(98.0, 2.0, size=N_SAMPLES)
penny_drop[is_collusive | is_synthetic] = np.random.normal(62.0, 15.0, size=np.sum(is_collusive | is_synthetic))
data['penny_drop_name_match_score'] = np.round(np.clip(penny_drop, 0.0, 100.0), 2)

# ---------------------------------------------------------
# 6. Commercial Bureau, Financial Ratios & Guarantors
# ---------------------------------------------------------
data['cibil_cmr_rank'] = np.random.choice(["CMR_1_3", "CMR_4_6", "CMR_7_10"], size=N_SAMPLES, p=[0.35, 0.45, 0.20])
data['bureau_total_active_lines'] = np.random.poisson(lam=4.0, size=N_SAMPLES) + 1

unsec_exp = np.random.beta(a=3, b=5, size=N_SAMPLES)
unsec_exp[is_f] = np.random.beta(a=7, b=2, size=np.sum(is_f))
data['bureau_unsecured_exposure_pct'] = np.round(unsec_exp * 100, 2)

enq_vel = np.random.poisson(lam=1.0, size=N_SAMPLES)
enq_vel[is_f] = np.random.poisson(lam=7.2, size=np.sum(is_f))
data['enquiry_velocity_30d'] = enq_vel

data['dpd_30_plus_12m_count'] = np.random.poisson(lam=0.3, size=N_SAMPLES)

dscr = np.random.normal(1.65, 0.30, size=N_SAMPLES)
dscr[is_f] = np.random.normal(0.82, 0.20, size=np.sum(is_f))
data['debt_service_coverage_ratio_dscr'] = np.round(np.clip(dscr, 0.1, 5.0), 2)

curr_ratio = np.random.normal(1.35, 0.25, size=N_SAMPLES)
curr_ratio[is_f] = np.random.normal(0.75, 0.15, size=np.sum(is_f))
data['current_ratio'] = np.round(np.clip(curr_ratio, 0.1, 4.0), 2)

de_ratio = np.random.normal(1.8, 0.5, size=N_SAMPLES)
de_ratio[is_f] = np.random.normal(5.4, 1.2, size=np.sum(is_f))
data['debt_to_equity_ratio'] = np.round(np.clip(de_ratio, 0.1, 15.0), 2)

net_margin = np.random.normal(6.5, 2.0, size=N_SAMPLES)
net_margin[is_synthetic] = np.random.normal(18.2, 3.0, size=np.sum(is_synthetic))  # Artificially inflated P&L
data['net_profit_margin_pct'] = np.round(net_margin, 2)

ocf_ratio = np.random.normal(0.28, 0.10, size=N_SAMPLES)
ocf_ratio[is_f] = np.random.normal(-0.05, 0.08, size=np.sum(is_f))
data['bank_operating_cashflow_ratio'] = np.round(ocf_ratio, 3)

data['cheque_bounce_inward_12m'] = np.random.poisson(lam=0.4, size=N_SAMPLES)
data['cheque_bounce_inward_12m'][is_f] = np.random.poisson(lam=4.2, size=np.sum(is_f))

data['cheque_bounce_outward_12m'] = np.random.poisson(lam=0.2, size=N_SAMPLES)
data['cheque_bounce_outward_12m'][is_f] = np.random.poisson(lam=3.1, size=np.sum(is_f))

data['bureau_oldest_tradeline_months'] = vintage + np.random.randint(0, 24, size=N_SAMPLES)
data['trade_credit_delay_days'] = np.random.poisson(lam=12, size=N_SAMPLES)
data['trade_credit_delay_days'][is_f] = np.random.poisson(lam=68, size=np.sum(is_f))

data['max_dpd_ever'] = np.random.choice([0, 30, 60, 90, 180], size=N_SAMPLES, p=[0.85, 0.08, 0.04, 0.02, 0.01])

# Guarantor features
guar_cibil = np.random.normal(760, 35, size=N_SAMPLES).astype(int)
guar_cibil[is_f] = np.random.normal(640, 70, size=np.sum(is_f)).astype(int)
data['guarantor_cibil_score'] = np.clip(guar_cibil, 300, 900)

data['shared_guarantor_entity_count'] = np.random.poisson(lam=0.1, size=N_SAMPLES) + 1
data['shared_guarantor_entity_count'][is_collusive | is_synthetic] = np.random.poisson(lam=4.5, size=np.sum(is_collusive | is_synthetic)) + 1

# ---------------------------------------------------------
#MISSING
# ---------------------------------------------------------
ip_count = np.random.poisson(lam=0.1, size=N_SAMPLES) + 1
ip_count[is_synthetic | is_collusive] = np.random.poisson(lam=5.4, size=np.sum(is_synthetic | is_collusive)) + 1
data['shared_ip_subnet_entity_count'] = ip_count

dev_count = np.random.poisson(lam=0.02, size=N_SAMPLES) + 1
dev_count[is_collusive] = np.random.poisson(lam=2.8, size=np.sum(is_collusive)) + 1
data['shared_device_id_entity_count'] = dev_count

addr_count = np.random.poisson(lam=0.2, size=N_SAMPLES) + 1
addr_count[is_synthetic] = np.random.poisson(lam=4.1, size=np.sum(is_synthetic)) + 1
data['shared_address_entity_count'] = addr_count

ubo_cross = np.random.poisson(lam=0.4, size=N_SAMPLES) + 1
ubo_cross[is_collusive] = np.random.poisson(lam=3.8, size=np.sum(is_collusive)) + 1
data['ubo_directorship_cross_count'] = ubo_cross

ca_portfolio = np.random.poisson(lam=3.2, size=N_SAMPLES) + 1
ca_portfolio[is_collusive | is_synthetic] = np.random.poisson(lam=27.5, size=np.sum(is_collusive | is_synthetic)) + 1
data['ca_shared_entity_portfolio_size'] = ca_portfolio

pr_score = np.random.exponential(scale=0.001, size=N_SAMPLES)
pr_score[is_f] = np.random.beta(a=5, b=2, size=np.sum(is_f)) * 0.08
data['dsa_high_risk_cluster_pagerank'] = np.round(pr_score, 5)

ring_score = np.random.beta(a=1, b=25, size=N_SAMPLES)
ring_score[is_collusive] = np.random.beta(a=8, b=2, size=np.sum(is_collusive))
data['circular_transaction_ring_score'] = np.round(ring_score, 4)

vendor_deg = np.random.beta(a=1, b=15, size=N_SAMPLES)
vendor_deg[is_collusive] = np.random.beta(a=6, b=3, size=np.sum(is_collusive))
data['common_vendor_degree_centrality'] = np.round(vendor_deg, 4)

phoenix_score = np.random.beta(a=1, b=30, size=N_SAMPLES)
phoenix_score[is_synthetic] = np.random.beta(a=7, b=3, size=np.sum(is_synthetic))
data['phoenix_entity_similarity_score'] = np.round(phoenix_score, 4)

data['guarantor_cross_link_count'] = np.random.poisson(lam=0.2, size=N_SAMPLES)
data['guarantor_cross_link_count'][is_collusive] = np.random.poisson(lam=3.1, size=np.sum(is_collusive))

# Latent Graph GNN Embeddings
data['gnn_embedding_dim_1'] = np.round(np.random.normal(0, 0.5, size=N_SAMPLES), 4)
data['gnn_embedding_dim_2'] = np.round(np.random.normal(0, 0.5, size=N_SAMPLES), 4)

density_idx = np.random.beta(a=1, b=20, size=N_SAMPLES)
density_idx[is_collusive] = np.random.beta(a=7, b=2, size=np.sum(is_collusive))
data['collusion_ring_density_index'] = np.round(density_idx, 4)

# ---------------------------------------------------------
#MISSING
# ---------------------------------------------------------
sanctioned = np.random.lognormal(mean=14.5, sigma=0.6, size=N_SAMPLES)  # Avg ~₹25.5L
data['sanctioned_amount_inr'] = np.round(sanctioned / 1000) * 1000

util_24h = np.random.normal(22.0, 10.0, size=N_SAMPLES)
util_24h[is_bustout | is_collusive] = np.random.normal(94.0, 4.0, size=np.sum(is_bustout | is_collusive))
data['disbursement_utilization_24h_pct'] = np.clip(np.round(util_24h, 2), 0.0, 100.0)

counterparty_conc = np.random.normal(35.0, 12.0, size=N_SAMPLES)
counterparty_conc[is_f] = np.random.normal(88.0, 6.0, size=np.sum(is_f))
data['top_3_counterparty_transfer_pct'] = np.clip(np.round(counterparty_conc, 2), 0.0, 100.0)

# Mule Layering features
mule_hops = np.random.poisson(lam=0.2, size=N_SAMPLES) + 1
mule_hops[is_f] = np.random.poisson(lam=3.2, size=np.sum(is_f)) + 1
data['layering_hop_depth_24h'] = mule_hops

mule_age = np.random.randint(180, 1800, size=N_SAMPLES)
mule_age[is_f] = np.random.randint(5, 45, size=np.sum(is_f))
data['mule_account_age_days'] = mule_age

femi_def = np.random.choice([0, 1], size=N_SAMPLES, p=[0.992, 0.008])
femi_def[is_bustout] = np.random.choice([0, 1], size=np.sum(is_bustout), p=[0.10, 0.90])
data['first_emi_default_flag'] = femi_def

cash_draw = np.random.normal(4.0, 2.0, size=N_SAMPLES)
cash_draw[is_bustout] = np.random.normal(41.0, 8.0, size=np.sum(is_bustout))
data['cash_withdrawal_post_disbursement_pct'] = np.clip(np.round(cash_draw, 2), 0.0, 100.0)

data['new_vendor_addition_24h_count'] = np.random.poisson(lam=0.3, size=N_SAMPLES)
data['new_vendor_addition_24h_count'][is_bustout] = np.random.poisson(lam=3.4, size=np.sum(is_bustout))

sweep_flag = np.random.choice([0, 1], size=N_SAMPLES, p=[0.98, 0.02])
sweep_flag[is_bustout | is_collusive] = np.random.choice([0, 1], size=np.sum(is_bustout | is_collusive), p=[0.20, 0.80])
data['repayment_account_sweep_flag'] = sweep_flag

comm_bounce = np.random.choice([0, 1], size=N_SAMPLES, p=[0.995, 0.005])
comm_bounce[is_synthetic] = np.random.choice([0, 1], size=np.sum(is_synthetic), p=[0.40, 0.60])
data['communication_bounce_post_sanction'] = comm_bounce

# Early Collections recovery delay
escalation_delay = np.random.poisson(lam=3.0, size=N_SAMPLES)  # Clean ~3 days
escalation_delay[is_collusive] = np.random.poisson(lam=78.0, size=np.sum(is_collusive))  # Collusive ~78 days delay
data['fraud_escalation_delay_days'] = escalation_delay

# Target Variables
data['is_confirmed_fraud'] = is_fraud
data['fraud_archetype'] = fraud_archetype

# ---------------------------------------------------------
#MISSING
#MISSING
#MISSING
#MISSING
#MISSING
#MISSING
print("="*70)
print("\nTarget Fraud Distribution:")
print(df['is_confirmed_fraud'].value_counts(normalize=True) * 100)
print("\nFraud Archetype Breakdown:")
print(df['fraud_archetype'].value_counts())

# Save to CSV
#MISSING
#MISSING