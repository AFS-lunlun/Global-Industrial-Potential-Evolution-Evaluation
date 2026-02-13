🛠️ Installation
1. Environment Setup
It is recommended to use conda for environment management:
  2. Running the Pipeline
Follow the logical sequence of the research:
  Model Training & Comparison:
  Explainability Analysis:
  Global Projection:
  Policy Intervention Simulation:
  📊 Methodology Highlights
MC Dropout: Implements approximate Bayesian inference to generate predictive distributions rather than point estimates.
Group Shuffle Split: Implements an entity-based (Country-level) split to ensure the model generalizes to "unseen" economies, preventing temporal leakage.
Gravity Center Analysis: Quantifies the geographic shift of global industrial potential weighted by the predicted IP Index.