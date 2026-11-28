# Archive: earlier stages of the KYB fraud project

This branch keeps the earlier work. The final heterogeneous GNN study is on [`main`](../../tree/main).

## Contents

```
graphsage/
  1st Lecture.ipynb            Original experiment notebook: tabular baselines, FP-Growth, Louvain,
                               graph-feature XGBoost and the application-level GraphSAGE (test PR-AUC 0.762)
  graphsage_results.md         Results write-up for that notebook
decks/
  CS_725_KYB_Final_Deck.pptx   Mid-semester deck (GraphSAGE)
  KYB_Fraud_Collusion_Deck.pptx  Intermediate deck
  slidev/slides.md             Slidev draft of a simplified GraphSAGE deck
guides/
  KYB_Study_Guide.pdf/.tex     Study guide for the GraphSAGE stage
  KYB_Code_Walkthrough.pdf/.tex  Walkthrough of 1st Lecture.ipynb
proposal_docs/                 Original proposal, project summary, data description and data schema.
                               These predate the final data and do not match it (for example, they
                               describe 80 variables; the final generator writes 96 columns).
hgnn_scripts/                  Script versions of the HGNN work that the final notebook on main replaced:
  hgnn/                        Model, five-seed runs, ring discovery, figures (with saved results)
  full_pipeline/               Signal-quality sweep (with saved results per level)
  actor_analysis_outputs/      Saved outputs of code/supporting/actor_analysis.py on main
  gen_full_partial.py          Partial copy of the generator
```

## Why this work was superseded

The GraphSAGE model joined applications that shared any person and gave one score per application. The final model on
`main` keeps each person as a node of their own type, learns separate weights for each relation, and also links each new
application to a discovered collusion ring.
