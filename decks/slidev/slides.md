---
theme: default
title: Finding Loan Fraud Through Shared Connections
info: CS 725 Foundations of Machine Learning, IIT Bombay
class: text-center
mdc: true
---

# Finding Loan Fraud Through Shared Connections

A graph-based way to flag suspicious business-loan applications

<br>

Ansh Panchal · Shreepad Murthy · Vipul Yadav · Shubh Karman Singh

CS 725 Foundations of Machine Learning, IIT Bombay

---

# The problem

When a business applies for a loan, the bank checks that one application on its own: the company, its owner, its documents and its credit history.

Fraud in business lending is often a group effort. A loan agent, a field inspector, an auditor and an approver can work together on several applications. Each application can look fine on its own. The warning sign is that the same people keep appearing together.

```mermaid {scale: 0.8}
flowchart LR
    A["Application A<br/>(looks normal)"] --- CA(("Same<br/>auditor"))
    B["Application B<br/>(looks normal)"] --- CA
    B --- AP(("Same<br/>approver"))
    C["Application C<br/>(looks normal)"] --- AP
```

**Our question:** if we look at how applications are connected through the people who handled them, can we spot fraud that a single application hides?

---

# What we wanted to build

We wanted a tool that gives a bank's fraud team a short list of applications worth checking, together with the reason each one was flagged. It does not approve or reject loans by itself.

```mermaid {scale: 0.85}
flowchart LR
    IN["New loan application<br/>(business details and the<br/>people who handled it)"] --> M["Our model"]
    H["Past applications<br/>with known outcomes"] --> M
    M --> S["Fraud risk score"]
    S --> L["Review list for the<br/>fraud team, with the<br/>linked applications"]
```

---

# The data we worked with

Real fraud data is confidential, so we generated a realistic synthetic dataset of business loans.

<div class="grid grid-cols-2 gap-8">
<div>

- 10,000 loan applications
- 120 of them are fraud, which is only 1.2%
- Each application has about 80 details about the business, plus the identity of every person who handled it, such as the loan agent, the auditor and the approver

Because fraud is so rare, a model that calls everything "clean" would be 98.8% accurate and still useless. That is why we judge models by how well they rank fraud cases above clean ones, and by how many false alarms they raise.

</div>
<div>

```mermaid
pie showData
    title The 120 fraud cases by type
    "Collusion rings" : 50
    "Fake shell companies" : 40
    "Borrow-and-vanish" : 30
```

</div>
</div>

---

# Cleaning the data: what the model was allowed to see

Our first models scored a perfect 100%. That was a warning, not a success. Many columns had been generated directly from the fraud label, and some described what happened after the money was paid out. Those columns gave the answer away.

```mermaid {scale: 0.75}
flowchart LR
    ALL["All 96 columns"] --> R1["Removed: columns built<br/>from the fraud label (49)"]
    ALL --> R2["Removed: information only known<br/>after the loan is paid out (10)"]
    ALL --> R3["Removed: the loan amount,<br/>which is set at approval (1)"]
    ALL --> K1["Kept as model inputs:<br/>14 basic business and<br/>credit-history details"]
    ALL --> K2["Kept only for linking:<br/>who handled each application<br/>(11 types of people)"]
```

We kept the identities of the people only to connect applications to each other. The model never reads a person's ID as a feature.

---

# How the project flows

We split the data once and kept the test set untouched until the very end.

```mermaid {scale: 0.7}
flowchart TB
    D["10,000 applications"] --> SP["Split into three parts"]
    SP --> TR["Training: 6,400<br/>(77 frauds)"]
    SP --> VA["Validation: 1,600<br/>(19 frauds)"]
    SP --> TE["Test: 2,000<br/>(24 frauds)"]
    TR --> P1["Path 1: look at each<br/>application on its own"]
    TR --> P2["Path 2: also look at the<br/>applications it is connected to"]
    P1 --> TH["Use validation data to choose<br/>each model's alert cut-off"]
    P2 --> TH
    TH --> EV["Score the test set once<br/>and report the results"]
    TE --> EV
```

---

# Step 1: models that look at one application at a time

We first tried standard models that see one application at a time: logistic regression, a decision tree, a support vector machine, XGBoost and CatBoost.

They performed little better than random guessing. On our ranking score, random guessing gets about 0.012, and the best of these models got 0.019.

| Model | Ranking score | Frauds caught (of 24) | False alarms |
|---|---|---|---|
| Logistic regression | 0.019 | 3 | 335 |
| XGBoost | 0.014 | 3 | 194 |
| Decision tree | 0.012 | 17 | 1,504 |

The decision tree caught more frauds only because it flagged three quarters of all applications. The basic business details on their own do not separate fraud from clean loans.

---

# Step 2: turning applications into a network

We connected two applications whenever they shared a person, for example the same auditor or the same loan agent.

```mermaid {scale: 0.8}
flowchart LR
    subgraph Past["Past applications"]
        P1["Application 1"] --- P2["Application 2"]
        P2 --- P3["Application 3"]
        P1 --- P3
    end
    N["New application"] -.-> P2
    N -.-> P3
```

We followed three rules to keep the test fair:

1. People who handle more than 30 applications, such as a busy approver, do not create links, because they connect almost everyone.
2. A new application can link only to past applications, never to other new ones.
3. We removed two kinds of links (mule bank accounts and guarantors) after we found that the data generator had given certain accounts only to fraud cases. Those links made fraud too easy to spot.

---

# How GraphSAGE scores an application

GraphSAGE is a graph neural network. It decides how risky an application is by looking at the application itself and at the applications around it.

```mermaid {scale: 0.75}
flowchart LR
    A["The application's<br/>own details"] --> L1["Step 1: combine them with<br/>the details of directly<br/>linked applications"]
    L1 --> L2["Step 2: add information from<br/>applications two links away"]
    L2 --> SC["Fraud risk score<br/>between 0 and 1"]
    SC --> F{"Above the<br/>cut-off?"}
    F -- Yes --> R["Send to the<br/>fraud team"]
    F -- No --> OK["No alert"]
```

We trained it on the training applications only. We kept the version that ranked fraud best on the validation set, and we chose the alert cut-off on the validation set too.

---

# GraphSAGE results on the test set

The test set has 2,000 applications, of which 24 are fraud.

<div class="grid grid-cols-2 gap-8">
<div>

- GraphSAGE caught **17 of the 24 frauds** and raised **only 1 false alarm**.
- Its ranking score was **0.76**, against 0.019 for the best model that looks at one application at a time.
- A simpler model that was given network counts by hand (XGBoost with graph features) scored 0.67 and caught 14 frauds.
- Because the test set has only 24 frauds, we estimated the uncertainty. GraphSAGE's ranking score plausibly lies between 0.60 and 0.92.

</div>
<div>

| Model | Ranking score | Frauds caught | False alarms |
|---|---|---|---|
| **GraphSAGE** | **0.76** | **17** | **1** |
| XGBoost with graph features | 0.67 | 14 | 1 |
| Best single-application model | 0.019 | 3 | 335 |

</div>
</div>

---

# What came out

For each new application, the system produces three things:

1. A fraud risk score.
2. An alert if the score is above the cut-off.
3. The past applications it is linked to, and the type of person that links them, so an analyst can see why it was flagged.

<div class="grid grid-cols-2 gap-8">
<div>

**If the fraud team can review 40 applications (2%):**

- GraphSAGE's top 40 contained 18 of the 24 frauds.
- XGBoost with graph features found 16.
- The single-application models found at most 1.

</div>
<div>

**Money involved:**

The 18 applications GraphSAGE flagged had about ₹4.08 crore sanctioned. The 17 real frauds among them account for about ₹3.92 crore. This is the amount at stake, not money we proved was saved.

</div>
</div>

---

# What the results do and do not show

- **The data is synthetic.** The generator gave some auditors, legal agents and approvers only to fraud cases. We removed mule-account and guarantor links, but these other links are still in the model, so part of its success comes from patterns the generator planted.
- **The test set is small.** With only 24 frauds, one changed prediction moves recall by about 4 percentage points.
- **We did not test over time.** A real system would need to be tested on applications that arrive after the training period.

The results show that connections between applications carry far more signal than the applications' own details on this dataset. They do not yet prove that the method will work on real bank data.

---

# Conclusion and next steps

**Conclusion:** looking at the people an application shares with other applications turned a model that was barely better than guessing into one that caught 17 of 24 frauds with a single false alarm.

**Next steps:**

1. Test the model on people it has never seen, so it cannot rely on recognising specific auditors or approvers.
2. Remove every link type that the generator reserved for fraud and measure what signal remains.
3. Validate on real, permissioned bank data and test on applications in time order.

---
layout: center
class: text-center
---

# Thank you

Questions and discussion
