# Citation Bank

This file records the main citation choices behind the final report rewrite. It is not meant to replace the report's reference list. Its purpose is to make the citation logic auditable during final editing and defense preparation.

## Methods And Original Sources

| Topic in report | Why this citation is used | Reference |
|---|---|---|
| Probabilistic graphical modelling / Bayesian reasoning | original canonical BN text | Pearl J. *Probabilistic reasoning in intelligent systems: networks of plausible inference*. San Mateo (CA): Morgan Kaufmann; 1988. |
| Influence-diagram foundations | original influence-diagram formulation | Howard RA, Matheson JE. Influence diagrams. In: *Readings on the Principles and Applications of Decision Analysis*. Vol 2. Menlo Park (CA): Strategic Decisions Group; 1984. |
| Influence-diagram evaluation | algorithmic evaluation reference | Shachter RD. Evaluating influence diagrams. *Oper Res*. 1986;34(6):871-882. doi:10.1287/opre.34.6.871. |
| Influence diagrams in medicine | medical decision-support lineage | Owens DK, Shachter RD, Nease RF Jr. Representation and analysis of medical decision problems with influence diagrams. *Med Decis Making*. 1997;17(3):241-262. doi:10.1177/0272989X9701700301. |
| Dynamic programming | original dynamic-programming foundation | Bellman R. *Dynamic Programming*. Princeton (NJ): Princeton University Press; 1959. |
| MDP/value iteration | canonical MDP text | Puterman ML. *Markov Decision Processes: Discrete Stochastic Dynamic Programming*. New York: John Wiley & Sons; 1994. doi:10.1002/9780470316887. |
| Abstention / reject option | original reject-option reference | Chow CK. On optimum recognition error and reject tradeoff. *IEEE Trans Inf Theory*. 1970;16(1):41-46. doi:10.1109/TIT.1970.1054406. |
| Equality-of-opportunity fairness | original fairness criterion used for headline framing | Hardt M, Price E, Srebro N. Equality of opportunity in supervised learning. In: *Proceedings of the 30th International Conference on Neural Information Processing Systems*; 2016. p. 3323-3331. |
| Split-aware model selection caution | why repeated/disjoint threshold selection is emphasized | Varma S, Simon R. Bias in error estimation when using cross-validation for model selection. *BMC Bioinformatics*. 2006;7:91. doi:10.1186/1471-2105-7-91. |
| Multiple imputation sensitivity framing | why imputation is kept secondary | Rubin DB. *Multiple imputation for nonresponse in surveys*. New York: John Wiley & Sons; 1987. |
| Fairness permutation testing | supplementary inferential layer for fairness | DiCiccio C, Vasudevan S, Basu K, Kenthapadi K, Agarwal D. Evaluating fairness using permutation tests. In: *Proceedings of the 26th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining*; 2020. p. 1467-1477. doi:10.1145/3394486.3403199. |

## Clinical Threshold And Screening Sources

| Topic in report | Why this citation is used | Reference |
|---|---|---|
| Fasting-glucose diagnostic cutoffs | source for 100 and 126 mg/dL boundaries | American Diabetes Association Professional Practice Committee for Diabetes. 2. Diagnosis and classification of diabetes: Standards of Care in Diabetes-2026. *Diabetes Care*. 2026;49(Suppl 1):S27-S49. doi:10.2337/dc26-S002. |
| Screening age around 35 | source for anchoring age bucket boundary | US Preventive Services Task Force. Screening for Prediabetes and Type 2 Diabetes: US Preventive Services Task Force Recommendation Statement. *JAMA*. 2021;326(8):736-743. doi:10.1001/jama.2021.12531. |
| BMI adult classes | source for 25/30/35 cutoffs | Centers for Disease Control and Prevention. Adult BMI Categories [Internet]. Atlanta (GA): CDC; 2024 [cited 2026 Apr 11]. Available from: https://www.cdc.gov/bmi/adult-calculator/bmi-categories.html |
| Diastolic BP staging logic | source for 80/90 mmHg bands | Whelton PK, Carey RM, Aronow WS, Casey DE Jr, Collins KJ, Dennison Himmelfarb C, et al. 2017 ACC/AHA/AAPA/ABC/ACPM/AGS/APhA/ASH/ASPC/NMA/PCNA Guideline for the Prevention, Detection, Evaluation, and Management of High Blood Pressure in Adults. *J Am Coll Cardiol*. 2018;71(19):e127-e248. doi:10.1016/j.jacc.2017.11.006. |
| Global disease burden motivation | concise prevalence source for introduction | International Diabetes Federation. IDF Diabetes Atlas 11th edition [Internet]. Brussels: International Diabetes Federation; 2025 [cited 2026 Apr 11]. Available from: https://diabetesatlas.org/resources/idf-diabetes-atlas-2025/ |

## Dataset Sources

| Dataset in report | Why this citation is used | Reference |
|---|---|---|
| Pima Indians Diabetes | canonical source used for the modeling dataset lineage | Smith JW, Everhart JE, Dickson WC, Knowler WC, Johannes RS. Using the ADAP learning algorithm to forecast the onset of diabetes mellitus. In: *Proceedings of the Symposium on Computer Applications in Medical Care*; 1988. p. 261-265. |
| BRFSS | official source for survey scope and documentation | Centers for Disease Control and Prevention. BRFSS Survey Data & Documentation [Internet]. Atlanta (GA): CDC; 2025 [cited 2026 Apr 11]. Available from: https://www.cdc.gov/brfss/data_documentation/index.htm |
| Mustafa dataset | source for external validation dataset provenance | iammustafatz. Diabetes prediction dataset [Internet]. Kaggle; [cited 2026 Apr 11]. Available from: https://www.kaggle.com/datasets/iammustafatz/diabetes-prediction-dataset |

## Citation Notes For Defense

- The report should describe the primary diagnostic path as a **fitted CPT-style bucketised model** rather than a general structure-learned Bayesian network.
- The coordinator may be described as **influence-diagram-style expected-utility decision selection**, but not as a full influence-diagram solver.
- The MDP can be tied to dynamic-programming and MDP literature, but the report should still say that the current transition and reward tables are project-designed.
- The fairness section should cite equal opportunity / equalized-FNR style reasoning and permutation-test inference, but it should not imply that those papers validate the entire downstream pipeline.
