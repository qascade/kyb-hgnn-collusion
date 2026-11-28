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
data['is_confirmed_fraud']=is_fraud
data['fraud_archetype']=fraud_archetype
df=pd.DataFrame(data)
df.to_pickle("ids.pkl")
