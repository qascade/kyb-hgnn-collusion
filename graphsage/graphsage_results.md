# Results, Discussion, Limitations and Conclusion

## 1. Results

### 1.1 Experimental setup

The project developed a multimodal Know Your Business (KYB) fraud detection pipeline using a synthetic dataset of 10,000 business-loan applications. The dataset contains 120 confirmed fraud cases and 9,880 non-fraud cases, corresponding to a fraud prevalence of 1.2%.

The data was divided into fitting, validation, and held-out test subsets. The fitting subset contained 6,400 applications, including 77 fraud cases; the validation subset contained 1,600 applications, including 19 fraud cases; and the test subset contained 2,000 applications, including 24 fraud cases.

The experiments covered five conventional tabular classifiers: Logistic Regression, Decision Tree, RBF Support Vector Machine (SVM), XGBoost, and CatBoost. In addition, FP-Growth association-rule mining, conventional graph-feature classification, and GraphSAGE graph neural networks were evaluated.

Fourteen pre-sanction application features were used for the main tabular baseline. Graph experiments represented applications as nodes connected through shared participant identifiers. Primary mule-account and guarantor relationships were excluded from the strict graph models because an identifier audit revealed unusually strong associations between these identifiers and the synthetic fraud labels.

Decision thresholds were selected using validation data by maximizing the F1-score, with ties resolved in favour of fewer alerts. The thresholds were then fixed for test evaluation.

### 1.2 Held-out test performance

The final test results show that GraphSAGE and graph-feature XGBoost performed substantially better than the tabular-only classifiers on this synthetic benchmark.

| Model | PR-AUC | ROC-AUC | Precision | Recall | F1-score | TP | FP | FN | Alerts |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GraphSAGE, excluding mule and guarantor links | **0.7620** | **0.9292** | **0.9444** | 0.7083 | **0.8095** | 17 | 1 | 7 | 18 |
| Graph-feature XGBoost, excluding mule and guarantor links | 0.6672 | 0.8924 | 0.9333 | 0.5833 | 0.7179 | 14 | 1 | 10 | 15 |
| Logistic Regression | 0.0185 | 0.6233 | 0.0089 | 0.1250 | 0.0166 | 3 | 335 | 21 | 338 |
| CatBoost | 0.0161 | 0.5225 | 0.0000 | 0.0000 | 0.0000 | 0 | 25 | 24 | 25 |
| Application-only XGBoost | 0.0144 | 0.4903 | 0.0152 | 0.1250 | 0.0271 | 3 | 194 | 21 | 197 |
| FP-Growth, corrected encoding | 0.0136 | 0.5544 | 0.0182 | 0.5000 | 0.0350 | 12 | 649 | 12 | 661 |
| Decision Tree | 0.0118 | 0.4586 | 0.0112 | 0.7083 | 0.0220 | 17 | 1,504 | 7 | 1,521 |
| RBF SVM | 0.0094 | 0.3697 | 0.0094 | 0.1250 | 0.0175 | 3 | 315 | 21 | 318 |

*Table 1. Held-out test performance at decision thresholds selected using validation data. The revised FP-Growth row uses corrected numerical discretization.*

GraphSAGE detected 17 of the 24 fraud cases, producing one false positive and seven false negatives. Its precision was 94.44%, recall was 70.83%, and F1-score was 0.8095. It generated 18 alerts in total.

Graph-feature XGBoost detected 14 fraud cases with one false positive, producing an F1-score of 0.7179. GraphSAGE therefore detected three additional fraud cases while maintaining the same number of false positives on this test set.

The application-only models performed poorly. Their PR-AUC values ranged from 0.0094 to 0.0185, close to the 1.2% test fraud prevalence. This indicates that the selected application attributes, under the tested model settings, provided limited discrimination on the held-out data.

### 1.3 Corrected FP-Growth experiment

An audit of the initial FP-Growth implementation identified a numerical discretization defect. In the original transaction representation, the binary `udyam_registration_flag` was collapsed into one transaction item, and `max_dpd_ever` was also represented by a single item despite having five distinct values in the fitting data.

The transaction construction was corrected. Low-cardinality numerical variables were represented by their exact observed values, while higher-cardinality numerical features used quantile bins learned from fitting data only. Association rules were then mined again from fitting applications, and the scoring threshold was selected using validation data.

The corrected FP-Growth experiment produced the following held-out test results:

| Metric | Corrected FP-Growth |
|---|---:|
| PR-AUC | 0.0136 |
| ROC-AUC | 0.5544 |
| Precision | 1.82% |
| Recall | 50.00% |
| F1-score | 0.0350 |
| True positives | 12 |
| False positives | 649 |
| False negatives | 12 |
| Total alerts | 661 |

The corrected version detected 12 of 24 fraud cases, but generated 649 false-positive alerts. It improved the operating point compared with the original implementation by reducing the number of alerts and increasing F1-score from 0.0254 to 0.0350. However, its PR-AUC was 0.0136, slightly below the original run's 0.0144, and its ROC-AUC remained close to random discrimination.

These results show that correcting the encoding improved the integrity of the experiment but did not make FP-Growth an effective standalone fraud detector under the chosen rule-scoring procedure. The corrected result is the one that should be used in the main results table; the original result should remain documented as an earlier, defective experiment.

The corrected experiment is an audit-driven re-evaluation on the same test set, rather than an entirely independent confirmatory test. Its results should therefore be interpreted with that limitation in mind.

### 1.4 Network analysis and feature ablation

The initial application network contained 10,000 nodes and 187,615 edges after high-degree entity filtering. Louvain community detection on the graph excluding mule-account links identified 89 communities with modularity of 0.5352, indicating noticeable community structure.

Community structure alone, however, does not establish that the detected groups represent genuine fraud rings. The communities were constructed from shared-identifier relationships, so their fraud enrichment must be interpreted alongside the synthetic data-generation process.

Network-feature ablation showed that relational information carried substantial predictive signal. In the prospective-style validation experiment, XGBoost using only the 14 application features achieved PR-AUC of 0.0181, compared with 0.8763 after adding fit-only graph features.

The identifier audit revealed a serious concern involving guarantors: four identifiers, `GUAR_1` through `GUAR_4`, accounted for 51 fraud cases in the fitting subset, and all applications associated with those four identifiers in that subset were labelled as fraud. This pattern may reflect an artefact of the synthetic generator rather than a realistic fraud relationship.

The strict graph experiments consequently excluded both primary mule-account and guarantor relationships. Under the fit-only graph evaluation, removing these relationship types reduced validation PR-AUC for graph-feature XGBoost from 0.8781 to 0.4521. This demonstrates that the removed relationships carried substantial predictive information. It also reinforces the importance of investigating identifier-driven shortcuts before interpreting model performance as evidence of generalizable fraud intelligence.

Strict GraphSAGE used the same exclusions. Its checkpoint was selected using validation PR-AUC, reaching 0.6204 at epoch 357. It then achieved PR-AUC of 0.7620 on the held-out test set.

### 1.5 Uncertainty analysis

Because the test set contains only 24 fraud cases, bootstrap confidence intervals were calculated to quantify sampling uncertainty. The intervals below use 1,000 stratified bootstrap resamples, with decision thresholds held fixed.

| Test metric | GraphSAGE | Graph-feature XGBoost |
|---|---:|---:|
| PR-AUC, 95% interval | 0.599–0.916 | 0.475–0.841 |
| ROC-AUC, 95% interval | 0.860–0.991 | 0.803–0.972 |
| Precision, 95% interval | 0.833–1.000 | 0.809–1.000 |
| Recall, 95% interval | 0.541–0.875 | 0.375–0.751 |
| F1-score, 95% interval | 0.667–0.933 | 0.529–0.857 |

A paired bootstrap comparison using 2,000 resamples estimated the PR-AUC difference between GraphSAGE and graph-feature XGBoost at 0.0948, with a 95% interval of 0.0070–0.2035. The ROC-AUC difference was 0.0369, with a 95% interval of 0.0004–0.0850. Both intervals narrowly excluded zero.

The paired F1-score difference was 0.0916, with a 95% interval of −0.0500 to 0.2538. The evidence therefore favours GraphSAGE for ranking performance in this test set, while its F1-score advantage over graph-feature XGBoost remains uncertain.

These intervals quantify sampling variability under the selected bootstrap procedure. They do not correct synthetic-data bias or guarantee performance on real business-loan applications.

## 2. Discussion

### 2.1 Why graph-based approaches performed better

The principal empirical finding is that graph-based methods substantially outperformed the tabular-only classifiers on this synthetic dataset.

The tabular classifiers treated applications as individual observations represented by their pre-sanction attributes. Graph models also incorporated connections between applications sharing entities such as DSAs, auditors, underwriters, guarantors, and other participants.

This relational representation can capture patterns that are difficult to express through the attributes of an individual application. Several applications may have similar financial characteristics yet differ in how they connect to the wider participant network.

The results support the usefulness of relational information in this benchmark. Nevertheless, the magnitude of the difference should not be interpreted as proof that graph neural networks will always outperform conventional classifiers. The observed advantage depends on the generated data, identifier assignments, split strategy, graph-construction rules, and model settings.

### 2.2 GraphSAGE versus graph-feature XGBoost

GraphSAGE achieved the highest held-out test PR-AUC and F1-score among the evaluated approaches. Its PR-AUC of 0.7620 exceeded the 0.6672 achieved by graph-feature XGBoost.

The paired bootstrap favoured GraphSAGE for PR-AUC and ROC-AUC, though both estimated differences were relatively small at the lower ends of their confidence intervals. The F1-score difference was not clearly established because its interval included zero.

These results suggest that learning representations from graph neighbourhoods may be beneficial compared with using only manually engineered graph statistics. This conclusion remains specific to the implemented models and evaluation protocol; broader experiments are required before claiming general superiority.

### 2.3 Why FP-Growth remained weak

FP-Growth mines frequent itemsets rather than directly optimizing a supervised classification objective. Association rules can identify recurring combinations of features and help analysts explore patterns, but frequent or high-lift patterns do not automatically provide accurate application-level fraud predictions.

The corrected transaction encoding preserved distinctions that had been lost in the original implementation. Nevertheless, the corrected rule-scoring method achieved PR-AUC of 0.0136 and F1-score of 0.0350 on the test set, with 661 alerts and 649 false positives.

This outcome is consistent with a method that has limited ability to rank rare fraud cases from the discretized application attributes under the chosen scoring procedure. FP-Growth is therefore better positioned here as an interpretable association-mining baseline, rather than as a replacement for supervised or graph-based fraud classification.

The correction also illustrates why implementation audits are essential. An encoding defect should be resolved before model performance is interpreted; at the same time, fixing a defect does not guarantee that the underlying method will become competitive.

### 2.4 The importance of leakage audits

The participant-ID audit substantially influenced the interpretation of the graph results. Certain guarantor identifiers were strongly associated with the synthetic fraud labels, and removing guarantor relationships reduced graph-feature XGBoost performance substantially.

Although the strict experiments excluded mule-account and guarantor relationships, other identifiers may still encode characteristics of the data-generation process. This means strong performance could partly reflect synthetic shortcuts rather than robust patterns that would remain predictive in real lending operations.

The project therefore distinguishes the exploratory results from the stricter graph experiments. The strict results should be emphasized, and even those should be presented as performance on the synthetic benchmark rather than proof of real-world effectiveness.

## 3. Limitations

### 3.1 Synthetic data and identifier-induced bias

The dataset is synthetic, and some participant identifiers exhibit strong associations with the fraud labels. Even after removing mule-account and guarantor relationships, other identifiers may still encode information from the generation process.

Consequently, the reported performance may overestimate what would be achieved on independently collected real-world data. The experiments demonstrate model performance on this synthetic benchmark, not operational effectiveness in a lending institution.

### 3.2 Small fraud sample

The test set contains only 24 fraud cases. A small number of changed predictions can substantially affect precision, recall, and F1-score. The bootstrap intervals are therefore important, but they do not eliminate the limitations of a small positive class.

A larger test set containing more independently generated or real fraud cases would provide a stronger basis for evaluating performance.

### 3.3 Graph-construction assumptions

The graph represents applications connected through shared participant identifiers. It is not a transaction-level graph containing complete sequences of transfers or account activity.

The analysis therefore examines relationships among applications rather than tracing actual movements of funds. The selected identifier types and high-degree filtering rules also influence the resulting graph, its communities, and model predictions.

### 3.4 Validation-based selection and repeated test evaluation

Decision thresholds and the strict GraphSAGE checkpoint were selected using validation data. The test set was then used for final evaluation.

However, after the FP-Growth encoding defect was identified, the corrected implementation was evaluated on the same test set used for the original experiment. This was an audit-driven correction, not a change selected to maximize test performance, but the revised FP-Growth result is not an independent second confirmation. A fresh, untouched holdout would be needed for a new confirmatory estimate.

### 3.5 No temporal evaluation

The data does not provide a complete sequence of transactions or events for modelling. The experiments therefore do not establish whether the models would detect evolving fraud strategies or maintain performance as new entities and relationships emerge.

A prospective deployment would need a point-in-time data pipeline and a time-based evaluation reflecting when information becomes available.

## 4. Conclusion

This project developed and evaluated a multimodal KYB fraud intelligence pipeline combining tabular machine learning, association-rule mining, network analytics, graph-feature classification, and GraphSAGE graph neural networks.

On the synthetic benchmark, graph-based approaches substantially outperformed the evaluated tabular-only classifiers. Strict GraphSAGE, trained without primary mule-account and guarantor relationships and evaluated using a fit-only reference graph, achieved test PR-AUC of 0.7620, ROC-AUC of 0.9292, precision of 0.9444, recall of 0.7083, and F1-score of 0.8095. It detected 17 of 24 fraud cases with one false-positive alert.

Graph-feature XGBoost was the second-best method, achieving PR-AUC of 0.6672 and F1-score of 0.7179. Paired bootstrap results favoured GraphSAGE for PR-AUC and ROC-AUC, while the F1-score difference remained uncertain.

The corrected FP-Growth experiment achieved test PR-AUC of 0.0136 and F1-score of 0.0350. It remained weak as a standalone fraud detector, despite correcting the initial discretization defect. Its value in this project is primarily as an interpretable association-mining baseline.

The leakage audit was a central project finding. It showed that strong predictive performance can arise from artefacts of synthetic identifier assignments. Removing suspected shortcut relationships reduced performance, although significant relational signal remained in the stricter experiments.

Overall, the results support the potential value of graph-based fraud intelligence when applications share informative entities. They also demonstrate the importance of careful preprocessing audits, realistic graph-construction rules, validation-based threshold selection, and held-out evaluation.

The next step is to test the pipeline on a larger, independently generated or real-world dataset using point-in-time features and carefully controlled temporal or group-based splits. Until such validation is completed, GraphSAGE should be described as the best-performing model **on this synthetic benchmark**, rather than as a proven real-world fraud detection solution.
