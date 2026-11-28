# KYB Fraud and Collusion Networks with a Heterogeneous GNN

CS 725 Foundations of Machine Learning, IIT Bombay

**Team:** Ansh Panchal · Shreepad Murthy · Vipul Yadav · Shubh Karman Singh

For every new business-loan application, one heterogeneous graph neural network (HGNN) gives two answers:

1. **Classification:** a fraud probability, and an alert if it is above a threshold chosen on validation data.
2. **Attribution:** the collusion ring the application is linked to, and the people (auditors, approvers and so on) behind the alert.

All data is synthetic. The output is meant to support an analyst's review, not to make lending decisions.

## Repository layout

```
code/
  KYB_HGNN_Collusion_Model.ipynb   Final notebook: data, split, graph, HGNN, rings, experiments (outputs saved)
  gen_full.py                      Seeded data generator (10,000 applications x 96 columns)
  supporting/
    actor_analysis.py              Earlier counting analysis; source of the per-actor lookup baseline (PR-AUC 0.918)
    common.py, gen_ids.py          Helpers needed by actor_analysis.py
presentation/
  KYB_HGNN_Collusion_Study_v3.pptx Final deck
guides/
  KYB_HGNN_Study_Guide.pdf/.tex    Full study guide: data, statistics, graphs, model, training, rings, results
  KYB_Slide5_Data_Flow_Guide.pdf/.tex  Slide 5 (end-to-end flow) mapped to notebook cells, with speaking notes
report/
  KYB_FML_Report_LaTeX_Source.pdf  Course report (describes the earlier GraphSAGE stage; see below)
```

The earlier GraphSAGE work, old decks, old guides and the original proposal documents are on the
[`archive/graphsage`](../../tree/archive/graphsage) branch.

## How it works

```
Training (fit data only)
  gen_full.py data -> remove leaking columns -> split 6,400 / 1,600 / 2,000
  -> heterogeneous graph (applications + 9 actor roles, 18 relation types)
  -> train HGNN on fit labels (best epoch by validation PR-AUC)
  -> k-means on fit-application embeddings; mostly-fraud clusters = rings

Inference (each new application, no retraining)
  attach to known actors (receives messages, sends none)
  -> one forward pass -> fraud score vs threshold  +  nearest ring centre
  -> analyst risk card
```

- **Graph:** nodes are applications and nine actor roles (borrower, DSA, field agent, CA auditor, legal agent,
  underwriter, approver, disbursement ops, collections). Guarantor and mule-account links are excluded (strict setting).
- **Model:** each relation has its own `SAGEConv`; messages are summed with `HeteroConv`. Applications start from
  15 encoded attributes; actors start from a learned 16-number ID embedding plus log(1 + degree). Two layers, hidden size 32,
  dropout 0.3, about 214,000 parameters.
- **Training:** class-weighted binary cross-entropy (fraud weight about 82), Adam (lr 0.005, weight decay 1e-4),
  early stopping on validation PR-AUC (patience 60).

## Results (test set: 2,000 applications, 24 frauds)

**Experiment A, base run** (only 6 application attributes, which carry no fraud signal; 5 seeds):

| Metric | Value |
|---|---|
| Test PR-AUC, mean (range) | 0.857 (0.764 to 0.919) |
| Seed 42: frauds caught / false alarms | 22 of 24 / 6 |
| Ring members found | 13, all from the generator's fraud-only actor pools |
| Test frauds linked to a ring | Collusive Ring 15/15, Synthetic Shell 6/7, Bust Out 0/2 |
| Clean applications linked to a ring | 3 of 1,976 |

**Experiment B, signal quality sweep** (52 label-dependent upstream signals weakened on purpose; test PR-AUC):

| Signal quality | Logistic regression | XGBoost | HGNN (mean of 3 seeds) |
|---|---|---|---|
| 100% | 1.000 | 1.000 | 1.000 |
| 50% | 0.998 | 0.959 | 0.996 |
| 25% | 0.900 | 0.933 | 0.945 |
| 10% | 0.544 | 0.363 | 0.847 |
| 0% | 0.017 | 0.016 | 0.753 |

Chance level on this test set is 0.012.

## Running it

```bash
pip install numpy pandas scikit-learn xgboost matplotlib torch torch_geometric
cd code
jupyter notebook KYB_HGNN_Collusion_Model.ipynb
```

The notebook regenerates the data by running `gen_full.py` (seed 42), so no data file is needed. Set
`BASE_SEEDS = [42]` and `SWEEP_SEEDS = [42]` in the first cell for a quick run.

To reproduce the lookup baseline (also needs `scipy` and `networkx`): `cd code/supporting && python gen_ids.py && python actor_analysis.py`.

## Limitations

- **Synthetic data.** The generator gives some actor IDs (CA auditors, legal agents, approvers, disbursement ops,
  collections) only to fraud cases. A plain per-actor fraud-count lookup reaches test PR-AUC 0.918, so much of the
  graph signal is these planted IDs.
- **Small test set.** 24 frauds: one case changes recall by about 4 points, and results vary across seeds.
- **Known people only.** Actors not seen in training have no node, and no test held out whole actors or rings.
- **Bust Out fraud** links to other frauds only through mule accounts, which are excluded, so it is not detected.
- **Signal quality is simulated**, not measured from real upstream systems.

## Note on the report

The course report describes the earlier stage of the project: an application-level GraphSAGE model
(test PR-AUC 0.762, 17 of 24 frauds caught with 1 false alarm). The heterogeneous GNN in this repository is the
follow-up work; the report's future-work section names heterogeneous relation types as the next step.
