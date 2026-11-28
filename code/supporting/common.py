import pandas as pd, numpy as np
from sklearn.model_selection import train_test_split
df=pd.read_pickle("ids.pkl")
y=df.is_confirmed_fraud.astype(int)
Xd=pd.DataFrame(index=df.index)
tr,te=train_test_split(df.index.to_numpy(),test_size=0.2,random_state=42,stratify=y)
# reproduce the notebook: split on X_dev with index preserved
Xtr=pd.DataFrame({"i":tr},index=tr)
fit,val=train_test_split(Xtr.index.to_numpy(),test_size=0.2,random_state=42,stratify=y.loc[tr])
ROLES=["borrower_entity_id","dsa_id","fv_agent_id","ca_auditor_id","lva_id","underwriter_id","approver_id","disbursement_ops_id","guarantor_id","primary_mule_account_id","collections_agent_id"]
