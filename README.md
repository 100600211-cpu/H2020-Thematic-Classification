# Thematic analysis of H2020 research projects

**Task.** Given the abstract of a research project funded by the European Commission under Horizon 2020, predict its scientific area: its **level-2 EuroSciVoc category** (39 classes) and, as a coarser control, its **level-1 category** (6 classes). The **only model input is the abstract** (`summary`); the EuroSciVoc codes are used to build the label and are never given to the models.

The goal is not the highest accuracy but a **rigorous comparison of how the text is represented and how it is classified**, and a critical analysis of the results.

**Summary of results** (test split, macro-F1 / accuracy, %):

| Configuration | Level 2 (39 classes) | Level 1 (6 classes) |
| :---- | ----: | ----: |
| Majority class | 0.5 / 10.8 | 9.4 / 39.2 |
| TF-IDF \+ logistic regression | 39.0 / 50.8 | 62.9 / 66.7 |
| TF-IDF \+ neural network | 35.3 / 45.6 | 60.8 / 66.8 |
| Word2Vec \+ logistic regression | 30.5 / 45.7 | 58.7 / 64.3 |
| Word2Vec \+ neural network | 31.8 / 43.0 | 61.5 / 65.8 |
| Frozen BERT \+ logistic regression | 29.3 / 45.8 | 59.0 / 65.0 |
| Frozen BERT \+ neural network | 32.1 / 42.8 | 59.2 / 65.5 |
| **Fine-tuned BERT** | **45.2 / 59.8** | **67.4 / 72.6** |

- **Ranking**, supported by paired significance tests (Section 7): fine-tuned BERT \> TF-IDF \> {Word2Vec ≈ frozen BERT} at both levels.  
- **Almost half of the errors predict another real area of the same project**: accepting any area of the project, the fine-tuned BERT is right in 80 % of the cases (Section 8).  
- **Extension**: among four frozen encoders with the same architecture, a scientific *document* encoder (SPECTER2) is the best, whereas a scientific *vocabulary* (SciBERT) or ten times more general text (RoBERTa) do not beat BERT. The choice of encoder moves the result by 1–3 points; fine-tuning, by 13 (Section 9).

**How to run it**: the central notebook `proyecto.ipynb` runs the whole project in order (Section 12).

## Contents

1. [Dataset](#1-dataset) · 2\. [Target variable](#2-target-variable) · 3\. [Exploratory analysis](#3-exploratory-analysis) · 4\. [Experimental protocol](#4-experimental-protocol) · 5\. [Text representations and models](#5-text-representations-and-models) · 6\. [Fine-tuned BERT](#6-fine-tuned-bert) · 7\. [Comparative evaluation](#7-comparative-evaluation) · 8\. [Error analysis](#8-error-analysis) · 9\. [Extension](#9-extension-comparison-of-contextual-embeddings) · 10\. [Conclusions](#10-conclusions) · 11\. [Limitations](#11-limitations) · 12\. [Reproducing the results](#12-reproducing-the-results) · 13\. [External resources and use of AI tools](#13-external-resources-and-use-of-ai-tools)

---

[\#4-experimental-protocol](https://docs.google.com/document/d/1hezDgGUaOOvOWhbQ5PLmL7YUiLfJGFZC/edit#4-experimental-protocol)

## 1\. Dataset

Two files, provided with the assignment and **not committed** (the code reads them from `data/`):

- **`projects.xlsx`**: 35,378 projects × 19 columns. Used: `projectID`, `summary` (model input), `euroSciVocCode` (list of codes, source of the label), and `title`, `startDate`, `coordinatorCountry` for the exploratory analysis. The call columns (`topic`, `masterCall`…) are deliberately excluded: the call topic is often a paraphrase of the area.  
- **`SciVocCodes.xlsx`**: the EuroSciVoc hierarchy (1,013 categories). `full_code` gives the path from the root, e.g. `/23/49/341/325` \= *natural sciences → biological sciences → microbiology → virology*: its first element is the level-1 ancestor and its second element the level-2 ancestor.

The remaining `projects.xlsx` columns provide context or administrative metadata: `title` and `acronym` are used only for examples; `totalCost`, `ecMaxContribution`, `countryContr` and `fundingScheme` are not model inputs; `publicationID` and `patentID` are not used in the basic project. The funding-call fields (`masterCall`, `subCall`, `topic`, `topic_title`, `rcn`) are deliberately excluded because they can reveal the thematic area independently of the abstract.

The 1,013 categories are distributed across the hierarchy as follows:

| Level | Categories | Examples |
| ----: | ----: | :---- |
| 1 | 6 | natural sciences, engineering and technology, humanities |
| 2 | 42 | computer and information sciences, physical sciences, mathematics |
| 3–7 | 965 | virology, robotics, drones, ebola |

Three rows have no numeric `code` and therefore cannot be referenced by a project. One is *other natural sciences*; its `full_code` (`/23/`) is malformed and looks like a root when read literally. This is why a naive count of path lengths can report seven level-1 rows and 41 level-2 rows, even though the usable hierarchy has six level-1 and 42 level-2 categories.

Missing values: `euroSciVocCode` is missing in 3,326 projects (9.4 %); `summary` is never missing, but 25 projects repeat another abstract word for word (follow-up grants; handled in the partition) and 12 abstracts have fewer than 10 words (kept).

For completeness, the missing-value profile of the other metadata columns is:

| Column | Missing values | % |
| :---- | ----: | ----: |
| `euroSciVocCode` | 3,326 | 9.4 |
| `startDate`, `endDate` | 11 | 0.0 |
| `masterCall` | 20,358 | 57.5 |
| `publicationID` | 18,166 | 51.3 |
| `patentID` | 34,499 | 97.5 |

`summary` has no missing values. The 25 duplicated abstracts correspond to 23 distinct texts, and the 12 very short abstracts include title repetitions and placeholders such as `na` or `H2020`.

## 2\. Target variable

Following Section 3 of the assignment (`src/data_prep.py`):

1. Each code of a project is looked up in the hierarchy; it is **valid** if it lies at level 2 or deeper.  
2. The **level-2 label** is the level-2 ancestor of the **first valid code**; the **level-1 label** is its root.  
3. Projects without a valid code are discarded. All the distinct level-2 ancestors of each project are also stored (`all_l2`), to separate label ambiguity from model errors (Section 8).

For example, project *EbolaMoDRAD* has the ordered codes `[155, 56306972, 325, 137, 1609]`. The first code is the first valid one, so its level-2 ancestor (*basic medicine*) becomes the label; the remaining codes are still retained in `all_l2`:

| Code | Path | Level-2 ancestor |
| :---- | :---- | :---- |
| 155 | medical and health sciences / basic medicine / immunology | **basic medicine** (label) |
| 56306972 | medical and health sciences / health sciences / infectious diseases / RNA viruses / ebola | health sciences |
| 325 | natural sciences / biological sciences / microbiology / virology | biological sciences |
| 137 | medical and health sciences / health sciences / public health | health sciences |
| 1609 | natural sciences / biological sciences / biochemistry / biomolecules / nucleic acids | biological sciences |

&nbsp;

|  | Projects | % |
| :---- | ----: | ----: |
| Total | 35,378 | 100.0 |
| Without any EuroSciVoc code | 3,326 | 9.4 |
| With codes, none at level ≥ 2 | 70 | 0.2 |
| **Kept** | **31,982** | **90.4** |

The control value of the assignment (90.31 %) is obtained if only the first code is considered: in 31 projects the first code is a level-1 root and a later code reaches level 2\. We follow the written rule ("the first available category for which a valid 2nd level target can be extracted"), which keeps them.

The kept projects fall into **39 level-2 classes** and **6 level-1 classes**. **Only 32.2 % of the projects have all their codes under a single level-2 area** (47.2 % at level 1), and the label would change for 12.1 % of them with a "most frequent area" rule: these figures match the assignment.

The hierarchy dictionary contains 42 level-2 categories, but only 39 appear as labels in this dataset. The three absent labels are *other natural sciences* (no numeric code), *other agricultural sciences* and *other social sciences*. If the label were the most frequent level-2 ancestor rather than the first valid one (ties broken by order), it would change for 12.1 % of projects; at level 1 the corresponding figure is 11.5 %.

![Number of level-2 areas per project](figures/fig_ambiguity.png)

Two thirds of the projects belong to several areas and the label keeps only one, so **there is a ceiling**: part of any disagreement with the label is due to this arbitrary choice.

## 3\. Exploratory analysis

**Classes** (`src/eda.py`). The level-2 problem is strongly imbalanced: from 3,464 projects (*biological sciences*, 10.8 %) to 9 (*other medical sciences*), a ratio of 385 to 1; seven classes have fewer than 100 projects. At level 1, *natural sciences* has 39.2 % of the projects and *agricultural sciences* 2.0 %.

The five largest level-2 classes cover 40.4 % of the projects. The smallest class has only seven training projects and one test project, so per-class metrics for the rarest categories have high uncertainty. At level 1, *humanities* accounts for 3.6 % of projects.

![Level-2 class distribution](figures/fig_classes_l2.png)

![Level-1 class distribution](figures/fig_classes_l1.png)

**Majority-class baseline** (always the most frequent class of the training split, evaluated on test): level 2, accuracy 0.108 and macro-F1 0.005; level 1, accuracy 0.392 and macro-F1 0.094. The gap between the two metrics shows why accuracy alone is not suitable here.

**Lengths, years and countries.** Abstracts are long and homogeneous (median 276 words, maximum 587); projects started between 2014 and 2023; coordinators come from 57 countries, led by the United Kingdom, Spain, Germany, France and Italy.

The abstract-length interquartile range is 257–289 words. The upper end is constrained by the CORDIS form. The five leading coordinator countries are the United Kingdom (5,027 projects), Spain (3,928), Germany (3,464), France (3,035) and Italy (2,821).

![Abstract length](figures/fig_summary_length.png)

<p>
<img src="figures/fig_projects_per_year.png" width="49%"> <img src="figures/fig_projects_per_country.png" width="49%">
</p>

&nbsp;

**Preliminary text analysis** (training split only). The most frequent terms (*project*, *new*, *research*, *development*…) are boilerplate shared by every area: *project* appears in 61 % of the abstracts. Once they are removed, the most distinctive terms of each level-1 class are clearly different (e.g. *quantum, physics, climate* for natural sciences; *patients, clinical, cancer* for medicine; *history, cultural, language* for humanities), which anticipates that a bag of words will separate the areas well.

With `max_df = 0.5`, the most distinctive terms by level-1 class are:

| Level-1 class | Distinctive terms |
| :---- | :---- |
| Natural sciences | quantum, physics, data, climate, theory, molecular, dna, understanding, species, dynamics |
| Engineering and technology | energy, technology, materials, power, cost, market, technologies, industrial, renewable, solar |
| Medical and health sciences | patients, clinical, cancer, disease, cells, cell, treatment, drug, patient, diseases |
| Social sciences | innovation, policy, social, smes, transport, services, political, management, sme, support |
| Agricultural sciences | food, wood, plant, farming, agriculture, production, farmers, crop, products, agricultural |
| Humanities | history, cultural, historical, language, century, political, linguistic, texts, literary, religious |

Two details are useful when interpreting these lists: *social sciences* is strongly represented by SME-support and innovation-management projects, rather than only sociology; and *political* appears in both social sciences and humanities.

<p>
<img src="figures/fig_top_terms.png" width="49%"> <img src="figures/fig_wordcloud.png" width="49%">
</p>

&nbsp;

## 4\. Experimental protocol

Common to every experiment:

- **One fixed partition** (`splits/splits.csv`, seed 42): 22,387 training (70 %), 4,795 validation (15 %) and 4,800 test (15 %) projects. It is **stratified** by the level-2 label and **grouped by abstract**: the split is drawn over the distinct abstracts, so duplicated abstracts never fall on both sides. Level 1 uses the same partition. There are 31,961 distinct abstracts in the 31,982 labelled projects.  
- **No leakage**: everything learnt from the data (vocabulary, IDF, word vectors, scalers, SVD) is fitted **on the training split only** and applied unchanged to validation and test.  
- **Model selection on validation** with **macro-F1**; the **test split is used once** per model.  
- **Common evaluation** (`src/evaluation_2.py`): every model saves its test predictions (`projectID`, `y_true`, `y_pred`), and all the metrics, intervals and comparisons are computed from them in the same way.  
- **Class numbering** fixed once in `splits/label_maps.json` (`src/make_label_maps.py`).

## 5\. Text representations and models

Each text representation is evaluated using **two different classifiers**, allowing us to compare both the quality of the representations and the learning methods applied to them:

- **Multinomial logistic regression (scikit-learn):** a linear classifier trained on each feature matrix. Its regularisation parameter `C` is selected using validation macro-F1. Class weights are also tested for TF-IDF to address class imbalance.  
- **Neural network (PyTorch):** a feed-forward multilayer perceptron (MLP), implemented in `src/mlp_pipeline.py` and shared across all three representations. The same architecture and training procedure are used for TF-IDF, Word2Vec and contextual embeddings, ensuring a consistent comparison.

### Shared PyTorch neural network

The network follows the approach presented in the course notebook *Deep networks with PyTorch*. It receives one feature vector per abstract and produces one output score for each target class (39 at level 2 or 6 at level 1).

**Architecture.** The network is implemented using `nn.Sequential`, with the following structure:

\[Linear → ReLU → Dropout\] repeated for each hidden layer, then a final Linear layer with one output per class (39 at level 2, 6 at level 1\)

The final linear layer produces one logit per class. The number of hidden layers and their dimensions are selected through hyperparameter search.

**Training procedure.**

| Component | Implementation |
| :---- | :---- |
| Loss function | `nn.CrossEntropyLoss`, using integer class labels |
| Class balancing | Optional class weights, calculated as (`n / (K · n_k)`), to compensate for the imbalance between classes |
| Optimiser | Adam with weight decay for regularisation |
| Batch size | 256 projects |
| Dropout | Applied after each hidden layer to reduce overfitting |
| Maximum epochs | 100 |
| Early stopping | Based on validation macro-F1, with a patience of 8 epochs |
| Best model | The weights of the epoch achieving the highest validation macro-F1 are restored |

During training, `net.train()` enables dropout, while validation and testing use `net.eval()` and `torch.no_grad()` to disable training-specific behaviour.

**Hyperparameter search.** The shared function `run_mlp()` in `src/mlp_pipeline.py` trains and evaluates the network for any input representation. A grid of **48 configurations** is explored, selecting the configuration with the highest validation macro-F1:

| Hyperparameter | Values tested |
| :---- | :---- |
| Hidden layers | `(256,)`, `(512,)`, `(512, 256)` |
| Dropout | 0.3, 0.5 |
| Learning rate | 1e-3, 3e-4 |
| Weight decay | 1e-4, 1e-2 |
| Class weights | Enabled, disabled |

All hyperparameter selection is performed using the validation split. The test set is not used to select configurations.

This shared implementation ensures that differences between representations are not caused by different neural network architectures or training procedures. Only the input representation and the hyperparameters selected on validation change.

### 5.1 TF-IDF

**Preprocessing** (`src/preprocess.py`, spaCy `en_core_web_md`), following the course pipeline: tokenisation, **lemmatisation** and lowercasing, keeping only alphabetic tokens of at least 3 letters that are nouns, verbs, adjectives or proper nouns, and removing stopwords. spaCy learns nothing from our data, so it is applied to all the projects at once.

The main preprocessing decisions are:

| Step | Decision | Reason |
| :---- | :---- | :---- |
| Tokenisation and lemmatisation | Tokens are converted to lowercase lemmas | Inflectional variants such as *cell/cells* share one feature |
| Alphabetic tokens | Numbers, symbols and alphanumeric strings such as `H2020` and `5G` are removed | They do not provide a reliable general topic feature |
| Part of speech | Keep nouns, verbs, adjectives and proper nouns | These categories carry most topical information |
| Stopwords | Remove spaCy's English stopword list | Generic function words are not discriminative |
| Minimum token length | Remove lemmas shorter than three letters | Avoid short residues such as *et* and *al* |

The frequency-based filters are applied by the vectorizer, not by spaCy, because document frequencies must be computed from the training split only.

**Vectorisation** (`src/rep_tfidf.py`): `TfidfVectorizer` fitted on train, with `min_df = 5` (removes typos and one-off terms), `max_df = 0.5` (removes corpus boilerplate), unigrams, `sublinear_tf` and L2 normalisation. The vocabulary goes from 75,151 lemmas to **16,230 terms**: 58,918 are too rare and only 3 too common (*develop*, *new*, *project*). The matrix is kept sparse (0.64 % non-zero entries, median of 106 distinct terms per abstract).

The vectorizer settings are:

| Parameter | Value | Purpose |
| :---- | :---- | :---- |
| Tokenisation | Split on spaces | The text has already been tokenised and lemmatised by spaCy |
| `min_df` | 5 | Remove terms appearing in fewer than five training abstracts |
| `max_df` | 0.5 | Remove terms appearing in more than half of the training abstracts |
| `ngram_range` | `(1, 1)` | Use unigrams only |
| `sublinear_tf` | `True` | Reduce the effect of repeatedly occurring terms |
| `norm` | `L2` | Make vectors comparable across long and short abstracts |

The vocabulary and IDF weights are fitted on the training split (`fit_transform`) and then applied unchanged to validation and test (`transform`). A term occurring only in validation or test has no feature column and is ignored.

| Vocabulary pruning | Terms |
| :---- | ----: |
| Before pruning | 75,151 |
| Removed by `min_df` | 58,918 |
| Removed by `max_df` | 3 (`develop`, `new`, `project`) |
| **Final vocabulary** | **16,230** |

&nbsp;

| Split | Matrix shape | Non-zero entries | Median distinct terms per abstract | Empty abstracts |
| :---- | :---- | ----: | ----: | ----: |
| Training | 22,387 × 16,230 | 0.64 % | 106 | 1 |
| Validation | 4,795 × 16,230 | 0.63 % | 106 | 0 |
| Test | 4,800 × 16,230 | 0.63 % | 106 | 0 |

The exploratory vocabulary in Section 3 is different (21,434 terms) because it uses simpler tokenisation, without lemmatisation or a part-of-speech filter. The most widespread terms that survive `max_df` include *base*, *research*, *aim*, *provide*, *system*, *high*, *technology*, *development*, *study* and *approach*; they have low IDF and are still relatively generic.

![Vocabulary pruning](figures/tfidf_doc_frequency.png)

The curve ranks the 75,151 initial terms from the most to the least frequent; the dashed lines mark `max_df = 0.5` and `min_df = 5`. The plot is consistent with the counts above: `min_df` removes 58,918 terms (**78.4 %** of the initial vocabulary), while `max_df` removes only the three most frequent terms.

![TF-IDF projected on two dimensions](figures/tfidf_svd2d.png)

Each panel highlights one level-1 class in blue and shows the remaining training abstracts in grey. The highlighted points overlap substantially with the background in every panel; the first two components do not produce clear boundaries between the classes. They retain only **1.0 %** of the variance, so this is a coarse visualisation rather than evidence that the classes are (or are not) separable in the full TF-IDF space.

**Logistic regression** (`src/model_tfidf_logreg.py`) on the sparse matrix: grid `C` ∈ {0.3, 1, 3, 10, 30, 100} × class weights {none, balanced}. Chosen: **`C = 3`, balanced** at both levels (validation macro-F1 0.410 at level 2). Class weights add about 0.06 macro-F1; beyond `C = 3` the training score tends to 1 while the validation score falls.

![Validation curve of the TF-IDF logistic regression](results/tfidf/logreg_tfidf_l2_val_curve.png)

The full level-2 validation results (macro-F1 on training is included to reveal overfitting) are:

| C | Balanced: macro-F1 val | Macro-F1 train | Accuracy val | No weights: macro-F1 val | Macro-F1 train | Accuracy val |
| ----: | ----: | ----: | ----: | ----: | ----: | ----: |
| 0.3 | 0.370 | 0.535 | 0.440 | 0.218 | 0.274 | 0.471 |
| 1 | 0.390 | 0.664 | 0.475 | 0.294 | 0.454 | 0.508 |
| **3** | **0.410** | 0.796 | 0.504 | 0.347 | 0.731 | 0.511 |
| 10 | 0.396 | 0.920 | 0.505 | 0.343 | 0.984 | 0.501 |
| 30 | 0.396 | 0.989 | 0.501 | 0.344 | 1.000 | 0.492 |
| 100 | 0.387 | 0.999 | 0.490 | 0.340 | 1.000 | 0.485 |

Class weighting increases the best validation macro-F1 by about 6.3 points (0.410 vs 0.347), at a cost of about 0.7 accuracy points (0.504 vs 0.511). From `C = 10` onwards, the training macro-F1 approaches 1.0 while validation macro-F1 declines, indicating overfitting.

**Neural network** (`src/model_tfidf_mlp.py`). The dense network cannot take the 22,387 × 16,230 matrix efficiently, so it is reduced with a **500-component truncated SVD** fitted on train (it keeps 31.9 % of the variance) and standardised. Chosen at level 2: (512,), dropout 0.5, learning rate 1e-3, class weights, epoch 7\.

The saved `explained_variance_pct` value in `results/tfidf/tfidf_svd500_l2_svd.json` is 31.9203 % (31.92 % to two decimal places). Converting the full TF-IDF matrix to 32-bit dense values would require about 1.45 GB before framework overhead. The SVD and standardisation are fitted on the training split only and applied unchanged to validation and test; the component count was fixed beforehand, not tuned. The selected configuration also uses weight decay 1e-4 and reaches validation macro-F1 0.379 with accuracy 0.455.

The best configuration without class weights reaches validation macro-F1 0.346 and accuracy 0.493. Thus, class weighting improves macro-F1 by about 3.2 points, while reducing accuracy by about 3.8 points. On the test split, the MLP obtains **macro-F1 0.353 and accuracy 0.456** (Section 7.1).

![TF-IDF MLP learning curves](results/tfidf/mlp_tfidf_svd500_l2_curves.png)

The training loss continues to decrease, while the validation loss reaches its minimum around the selected seventh epoch and then starts to rise. This is consistent with overfitting and explains the use of early stopping.

### 5.2 Word2Vec

Each abstract is the **average of the vectors of its words** (`src/rep_word2vec.py`). The input words are the same lemmas as TF-IDF.

- **Trained or pretrained?** Both were compared on validation: skip-gram vectors trained on the training abstracts (dimension 100 or 300, window 5 or 10, `min_count = 5`) and **pretrained GloVe** (`glove-wiki-gigaword-300`). Also the plain mean against a **TF-IDF-weighted mean** (IDF fitted on train).  
- **Out-of-vocabulary words** are skipped (2.5 % of the running words are not in GloVe; about 3 % of the validation and test words are dropped, since words never seen in train have no IDF weight); a document with no known word gets the zero vector (one training abstract).  
- **Chosen: GloVe 300 with the TF-IDF-weighted mean** (validation macro-F1 0.325), although the best trained vectors are only 0.010 below. The document vectors are standardised before the classifiers.

![Choice of the word vectors on validation](figures/w2v_selection.png)

**Logistic regression** (`src/logreg_word2vec.py`) on the standardised document vectors: grid `C` ∈ {0.001, 0.01, 0.1, 1}. Chosen: **`C = 0.1`** at level 2 (validation macro-F1 0.325) and **`C = 1`** at level 1 (validation macro-F1 0.579).

| C | Level 2: macro-F1 val | Level 1: macro-F1 val |
| ----: | ----: | ----: |
| 0.001 | 0.254 | 0.554 |
| 0.01 | 0.301 | 0.570 |
| **0.1** | **0.325** | 0.576 |
| **1** | 0.316 | **0.579** |

At level 2 the validation score peaks at `C = 0.1` and falls at `C = 1`. At level 1 the best value is the largest of the grid, but the curve is almost flat (0.576 → 0.579).

**Neural network** (`src/run_word2vec_mlp.py`), with the shared grid of 48 configurations:

| Level | Hidden layers | Dropout | Learning rate | Weight decay | Class weights | Best epoch | Validation macro-F1 |
| :---- | :---- | ----: | ----: | ----: | :---- | ----: | ----: |
| 2 | (512,) | 0.3 | 3e-4 | 1e-4 | yes | 46 | 0.344 |
| 1 | (512, 256) | 0.5 | 3e-4 | 1e-4 | no | 20 | 0.615 |

![Learning curves of the Word2Vec network](results/word2vec/mlp_w2v_l2_curves.png)

On the test split, Word2Vec obtains macro-F1 **0.305** (logistic regression) and **0.318** (network) at level 2, and **0.587** and **0.615** at level 1 (Section 7.1).


### 5.3 Contextual embeddings: frozen BERT

Unlike TF-IDF and Word2Vec, which do not adapt each word representation to its surrounding context, contextual embeddings depend on the words around them. For example, the word *cell* receives different representations in "cancer cell" and "solar cell".

In this project, we use `bert-base-uncased` to extract contextual embeddings. The model is kept **frozen** and used as a feature extractor (`src/rep_contextual_bert.py`): the raw abstract is tokenised, passed through BERT, and the 768-dimensional vectors of the last hidden layer are pooled into one vector per abstract.

**Length.** BERT accepts at most 512 sub-word (WordPiece) tokens, including the special tokens `[CLS]` and `[SEP]`. Abstracts have a median of 276 words and a maximum of 587 (Section 4.3), so some of them may exceed the limit. The count is computed with the BERT tokenizer in `src/calc_porcent_bert.py`, over the 31,982 projects:

|  | Value |
| :---- | ----: |
| Tokens per abstract: median / 95th percentile / maximum | 366 / 423 / 838 |
| Abstracts longer than 512 tokens | **28** of 31,982 (**0.09 %**) |
| Treatment | **Truncation** to the first 512 tokens |

Truncation is acceptable because it affects a negligible share of the projects, and the first 512 tokens of an abstract still cover most of its content. Chunking the text and averaging the chunks would add complexity for only 28 projects and is unlikely to change the results measurably.

**Pooling.** The token-level output (n\_tokens × 768\) has to be converted into one vector per abstract. Three options were compared:

| Pooling | Definition | Dimension |
| :---- | :---- | ----: |
| `mean` | Average of the token vectors | 768 |
| `max` | Element-wise maximum over tokens | 768 |
| `mean_max` | Concatenation of both | 1536 |

The choice is made **on the validation split only**, using the same classifier for every option (multinomial logistic regression, `C = 1.0`, on standardised features with the scaler fitted on the training split) and macro-F1 as the selection metric. The test split is not used for this decision.

| Pooling | Macro-F1 (validation) | Accuracy (validation) |
| :---- | ----: | ----: |
| **`mean`** | **0.268** | 0.402 |
| `mean_max` | 0.222 | 0.321 |
| `max` | 0.209 | 0.336 |

Chosen pooling: `mean`. It achieves the best validation macro-F1, outperforming `mean_max` by 0.046 and `max` by 0.059.

**Classifiers.** Both classifiers are trained on the standardised embeddings (`src/linearregression_bert.py`, `src/run_bert_mlp.py`):

- **Logistic regression:** `C = 0.01` at level 2 and `C = 0.005` at level 1, selected from the grid {0.0005 … 1}.  
- **Neural network:** at level 2, the selected configuration uses one hidden layer (512 units), dropout 0.3, learning rate 3e-4 and class weights, with early stopping selecting epoch 35\.

![Learning curves of the network on frozen BERT](figures/mlp_bert_mean_l2_curves.png)

The curves show the usual pattern observed across the networks: training loss keeps decreasing while validation loss stops improving. Early stopping selects the epoch with the best validation macro-F1.

## 6\. Fine-tuned BERT

The same `bert-base-uncased`, but now **all its weights are updated** for our task (`src/finetune_bert.py` and `notebooks/finetune_bert.ipynb`, Hugging Face `Trainer`, Colab T4 GPU): a linear layer 768 → K on top of `[CLS]`, raw text truncated to 512 tokens, AdamW with 10 % warm-up and linear decay, weight decay 0.01, batch 16, fp16, seed 42\. After every epoch the validation macro-F1 is computed and the best epoch is kept.

| Run (level 2\) | Learning rate | Epochs | Best epoch | Validation macro-F1 |
| :---- | :---- | ----: | ----: | ----: |
| 1 | 2e-5 | 4 | 4 | 0.390 |
| 2 | 5e-5 | 4 | 4 | 0.454 |
| 3 | **5e-5** | **6** | **6** | **0.471** |

Since the best epoch of runs 1–2 was the last one, run 3 extended training to 6 epochs; from epoch 4 on the curve is flat. Level 1 reuses this configuration (its best epoch is the 3rd). Selecting by validation loss would have kept epoch 3 (macro-F1 0.446 instead of 0.471): the loss grows because the model becomes over-confident in its remaining errors, so the selection criterion is the assignment's metric. Implementation note: with the installed transformers, the automatic reload of the best checkpoint missed the LayerNorm weights, so it is reloaded explicitly and checked on validation.

![Learning curves of the fine-tuned models](figures/finetune_curves.png)

The validation loss stops improving after 2–3 epochs (overfitting, much stronger at level 1), while the validation macro-F1 keeps improving at level 2\. Test results are in Section 7\.

## 7\. Comparative evaluation

`src/compare.py`. Every configuration is evaluated from its saved predictions, on exactly the same 4,800 test projects.

**Metrics.** **Macro-F1** is the main metric: it averages the F1 of all the classes with the same weight, so it collapses when a model ignores the small ones (the baseline has 10.8 % accuracy and 0.5 % macro-F1). Accuracy and weighted F1 are also reported, with **95 % bootstrap intervals** (1,000 resamples of the test projects, the model is not retrained).

### 7.1 Results

| Level 2 | Accuracy \[95 % CI\] | Macro-F1 \[95 % CI\] | Weighted F1 |
| :---- | ----: | ----: | ----: |
| Majority class | 10.8 \[10.0, 11.7\] | 0.5 \[0.5, 0.5\] | 2.1 |
| TF-IDF \+ LogReg | 50.8 \[49.3, 52.2\] | 39.0 \[36.9, 40.8\] | 51.1 |
| TF-IDF \+ MLP | 45.6 \[44.2, 47.1\] | 35.3 \[33.1, 37.0\] | 46.5 |
| Word2Vec \+ LogReg | 45.7 \[44.2, 47.1\] | 30.5 \[28.7, 31.9\] | 44.9 |
| Word2Vec \+ MLP | 43.0 \[41.7, 44.4\] | 31.8 \[30.1, 33.2\] | 43.9 |
| Frozen BERT \+ LogReg | 45.8 \[44.4, 47.3\] | 29.3 \[27.6, 30.8\] | 44.8 |
| Frozen BERT \+ MLP | 42.8 \[41.5, 44.3\] | 32.1 \[30.1, 33.6\] | 43.7 |
| **Fine-tuned BERT** | **59.8** \[58.3, 61.1\] | **45.2** \[42.4, 47.2\] | **59.4** |

Level-1 results (same table, `results/comparison/comparison_l1.csv`) are in the summary at the top and in the figure:

![Comparison of every configuration on the test split](figures/comparison_test.png)

### 7.2 Level 2 versus level 1

Pairwise comparisons use the saved predictions on the same test projects: exact McNemar tests for accuracy and paired bootstrap intervals for macro-F1, with Holm-Bonferroni correction over the 21 model pairs at each level. The labels **signif.** and **n.s.** below refer to these adjusted paired comparisons.

All the configurations were repeated at level 1 (hyperparameters chosen again on validation). Best configuration of each representation:

| Representation | Level 2 macro-F1 (rank) | Δ vs next | Level 1 macro-F1 (rank) | Δ vs next |
| :---- | ----: | :---- | ----: | :---- |
| Fine-tuned BERT | 45.2 (1) | \+6.2 (signif.) | 67.4 (1) | \+4.4 (signif.) |
| TF-IDF (LogReg) | 39.0 (2) | \+6.9 (signif.) | 62.9 (2) | \+1.4 (n.s.) |
| Frozen BERT (MLP) | 32.1 (3) | \+0.3 (n.s.) | 59.2 (4) | — |
| Word2Vec (MLP) | 31.8 (4) | — | 61.5 (3) | \+2.3 (n.s.) |

- **The ranking that the data can support does not change**: fine-tuned BERT \> TF-IDF \> {Word2Vec ≈ frozen BERT}. Word2Vec and frozen BERT swap places, but the difference is not significant at either level.  
- **The distances shrink**: with six classes the general topic is enough and the dense representations capture it; TF-IDF is no longer significantly better than Word2Vec. The specific vocabulary of TF-IDF matters above all to separate *sibling* level-2 areas.  
- **Collapsing** the level-2 predictions to their level-1 parent gives the same level-1 macro-F1 as training on 6 classes (within ±1 point, except Word2Vec \+ MLP, −2.5), and slightly better for the fine-tuned BERT (68.3 vs 67.4): training on the fine classes costs nothing at level 1 (`results/comparison/collapsed_vs_direct_l1.csv`).

## 8\. Error analysis

`src/error_analysis.py` (it extends the preliminary analysis the team made with RoBERTa to every model). Every error is assigned to exactly one type, ambiguity first:

- **ambiguity**: the prediction is **another level-2 area of the project** (`all_l2`), i.e. an error of the single-label simplification, not of the model;  
- **sibling**: not an area of the project, but the same level-1 family as the label;  
- **unrelated**: a different family.

As a reference, the same shares for a **random predictor** drawing classes with the training proportions.

| Level 2 | Accuracy | "Any-area" accuracy | % ambiguity | % sibling | % unrelated |
| :---- | ----: | ----: | ----: | ----: | ----: |
| TF-IDF \+ LogReg | 50.8 | 76.8 | 52.7 | 15.8 | 31.4 |
| TF-IDF \+ MLP | 45.6 | 71.0 | 46.6 | 17.6 | 35.8 |
| Word2Vec \+ LogReg | 45.7 | 70.7 | 46.1 | 18.0 | 35.9 |
| Word2Vec \+ MLP | 43.0 | 67.4 | 42.8 | 18.3 | 38.9 |
| Frozen BERT \+ LogReg | 45.8 | 71.4 | 47.1 | 17.7 | 35.2 |
| Frozen BERT \+ MLP | 42.8 | 67.2 | 42.7 | 19.6 | 37.7 |
| Fine-tuned BERT | 59.8 | **80.0** | 50.4 | 15.3 | 34.3 |
| *Random (train proportions)* | *5.4* | *11.6* | *6.5* | *19.1* | *74.3* |

![Types of error of each configuration](figures/errors_by_type.png)

- **Almost half of the errors are label ambiguity** (43–53 %, against 6.5 % at random). Accepting any area of the project, the fine-tuned BERT goes from 59.8 % to **80.0 %** accuracy: a large part of the "error" is the arbitrariness of keeping one of several genuine areas.  
- **The remaining errors are not random either**: 31–39 % are unrelated, against 74 % at random. The better models make more "reasonable" errors (a larger share of ambiguity).  
- **Accuracy falls with the number of areas of the project**: from 70.1 % (one area) to 46.0 % (four or more) for the fine-tuned BERT (`results/errors/accuracy_by_n_areas_l2.csv`).  
- At level 1 there are no siblings: 59–62 % of the errors predict another family of the project (22.6 % at random).

**Best configuration in detail.** The most frequent confusions of the fine-tuned BERT are between neighbouring disciplines: *clinical medicine → basic medicine* (35 errors), *biological sciences → basic medicine* (34), *computer and information sciences → electrical engineering* (27), *electrical engineering → physical sciences* (25)… In all 15 most frequent pairs, the share of ambiguous errors (24–87 %) is higher than the base rate (the share of all the projects of the true class that also carry the predicted area), usually by far: the model fails precisely on the projects that also belong to the predicted area (`results/errors/top_confusions_finetune_l2.csv`). *Health sciences* (recall 38 %) loses 16 % of its projects to its sibling *basic medicine* and 13 % to *biological sciences*.

![Confusion matrix of the fine-tuned BERT](figures/fig_confusion_matrix.png)

*Confusion matrix of the best configuration on test, row-normalised (% of the true class; cells ≥ 10 % written), with the classes grouped by level-1 family (orange boxes): sibling confusions fall inside the boxes.* Most of the off-diagonal mass is inside the boxes or on a few cross-family pairs of related disciplines (e.g. medicine and biology belong to different families).

## 9\. Extension: comparison of contextual embeddings

`src/extension_encoders.py`, notebook Section 9\. The assignment proposes comparing *"several Transformer models, including domain-specific ones (SciBERT and similar), and the effect of that choice on the final performance"*.

**Question.** Frozen BERT loses against TF-IDF. Would an encoder pretrained on scientific text give better frozen features, and why: its vocabulary, or what it was trained to represent? Four encoders with **the same architecture** (12 layers, 768 dimensions, \~110 M parameters) isolate the pretraining:

| Encoder | Hugging Face model | Pretraining | Isolates |
| :---- | :---- | :---- | :---- |
| BERT | `bert-base-uncased` | general text (\~16 GB) | reference (Section 5.3) |
| RoBERTa | `roberta-base` | general text, \~10× more (\~160 GB) | amount of general text |
| SciBERT | `allenai/scibert_scivocab_uncased` | 1.14 M scientific papers, **scientific vocabulary** | domain and vocabulary |
| SPECTER2 | `allenai/specter2_base` | scientific papers, trained so that **papers that cite each other get close vectors**; same vocabulary as SciBERT | a document-level objective |

**Protocol**: exactly that of frozen BERT, reusing its code: raw text, 512 tokens; pooling chosen on validation among mean, max, mean \+ max and the **first token** (`[CLS]`, the document vector of SPECTER2); logistic regression and network chosen on validation, at both levels; test used once; the same paired tests with Holm (per classifier and level). Frozen BERT with mean pooling is the model of Section 5.3, and the level-2 RoBERTa models are those of the team's first version of this extension.

**Tokenisation.** The scientific vocabulary cuts fewer words into pieces (8.1 % of the words against 9.9 % for BERT and 9.6 % for RoBERTa; e.g. *epigenetic*: 3 pieces in BERT, 1 in SciBERT). SciBERT and SPECTER2 share the vocabulary, so any difference between them comes from the training objective.

**Pooling.** Mean pooling is chosen for all four encoders. The first token is close only for RoBERTa and SPECTER2, whose pretraining puts the meaning of the whole input in it.

![Frozen encoders on the test split](figures/ext_encoders_test.png)

| Test macro-F1 | Level 2, LogReg | Level 2, MLP | Level 1, LogReg | Level 1, MLP |
| :---- | ----: | ----: | ----: | ----: |
| BERT | 29.3 | 32.1 | 59.0 | 59.2 |
| RoBERTa | 30.2 | 30.3 | 59.3 | 60.4 |
| SciBERT | 28.9 | 30.5 | 57.9 | 60.5 |
| **SPECTER2** | **32.0** | **32.5** | **60.8** | **62.4** |
| *Significant after Holm* | SPECTER2 \> BERT, SciBERT | SPECTER2 \> RoBERTa, SciBERT; BERT \> RoBERTa | SPECTER2 \> SciBERT | SPECTER2 \> BERT |

- **A scientific vocabulary is not enough**: SciBERT is never significantly better than BERT.  
- **What helps is the document-level objective**: SPECTER2 is the best in all four settings and significantly better in 6 of its 12 comparisons (3 of 4 against SciBERT, which has the same vocabulary), never worse.  
- **Ten times more general text does not help**: RoBERTa ties with BERT (one significant difference, in favour of BERT).

![F1 by level-1 family](figures/ext_family_f1.png)

**Where does the encoder matter?** The pattern follows the pretraining corpora: the scientific encoders **lose about 9 points in the humanities**, absent from their papers, and SPECTER2 gains 2–3 points in engineering, medicine and agriculture (few classes per family: tendencies, not significant differences).

**Effect on the final performance.** The best frozen configuration of each encoder is 30.3–32.5 macro-F1 at level 2: **choosing the encoder moves the result by 1–3 points, fine-tuning by 13** (45.2), and no frozen encoder reaches TF-IDF (39.0). At level 1, SPECTER2 (62.4) is within 0.5 points of TF-IDF (62.9), and the paired comparison does not show a statistically significant difference.

**Conclusion of the extension.** For frozen features, *what the encoder was trained to represent* (whole documents) matters more than its domain vocabulary or the amount of text; the domain shows where expected (humanities); and the effect is small compared with adapting the encoder to the task. Fine-tuning SPECTER2 instead of BERT would be the natural next step.

## 10\. Conclusions

1. **Fine-tuning a Transformer is clearly the best approach** (45.2 macro-F1 at level 2, 67.4 at level 1), significantly better than everything else. The same BERT, frozen, is one of the weakest representations: the gain comes from adapting the encoder to the task.  
2. **TF-IDF with a logistic regression is a strong, cheap baseline**, second at both levels: the thematic areas have distinctive vocabularies that a bag of words keeps.  
3. **Word2Vec and frozen contextual embeddings are statistically tied**; among frozen encoders, a scientific document encoder (SPECTER2) is the best, by 1–3 points.  
4. **The representation matters more than the classifier.**  
5. **Granularity changes the distances, not the ranking**: with six classes the models get closer and fewer differences are significant; training on 39 classes costs nothing at level 1\.  
6. **The label sets a ceiling**: almost half of the errors predict another genuine area of the project, and the remaining ones concentrate on related disciplines.  
7. **Measuring properly matters more than measuring high**: paired comparisons on the same 4,800 test projects distinguish robust differences from small numerical changes; the swap of Word2Vec and frozen BERT between levels is not statistically significant.

## 11\. Limitations

- **One partition and one seed**: the intervals and tests capture the uncertainty of the test sample, not that of the partition, the initialisation or the hyperparameter search. Choosing the best of many configurations on validation is optimistic (validation scores are higher than test scores), which is why only test figures are compared.  
- **The label** keeps one area out of several and, as the assignment warns, part of the EuroSciVoc codes were suggested by automatic tools from the same texts.  
- **Small classes**: eight classes have fewer than 20 test projects; their F1 is unreliable but weighs 1/39 of the macro-F1. Holm controls false positives within each table of comparisons, not across the whole report.  
- **Limited searches** because of the GPU time: frozen-encoder pooling chosen with one classifier and `C = 1`; 48 network configurations; fine-tuning with two learning rates, up to six epochs and one seed. The TF-IDF network works on a 500-component SVD (32 % of the variance), which may handicap it.  
- **Fine-tuned vs frozen BERT** also differ in pooling (`[CLS]` head vs mean) and classifier, so the gain of fine-tuning includes both.  
- **Truncation** to 512 tokens affects fewer than 0.1 % of the abstracts. GPU computations in half precision give differences in the third decimal when repeated.  
- **Extension**: SPECTER2 is used without its task-specific adapters, and the encoders were compared frozen only.

## 12\. Reproducing the results

```
proyecto.ipynb      central notebook: runs the whole project in order
README.md           this report
requirements.txt
data/               projects.xlsx and SciVocCodes.xlsx (not committed); data/processed/ is generated
splits/             splits.csv (fixed partition) and label_maps.json (class numbering)
src/                one module per step (table below)
notebooks/          finetune_bert.ipynb: the Colab run of the BERT fine-tuning
features/           feature matrices (generated, not committed)
results/            predictions, metrics and tables: tfidf/ word2vec/ bert/ finetune/ comparison/ errors/ extension/
figures/            every figure of this report
```

&nbsp;

| Step | Modules (`src/`) |
| :---- | :---- |
| Label, partition, EDA | `data_prep.py`, `make_label_maps.py`, `eda.py` |
| TF-IDF | `preprocess.py`, `rep_tfidf.py`, `model_tfidf_logreg.py`, `model_tfidf_mlp.py` |
| Word2Vec | `rep_word2vec.py`, `logreg_word2vec.py`, `run_word2vec_mlp.py` |
| Frozen BERT | `calc_porcent_bert.py`, `rep_contextual_bert.py`, `pooling_bert.py`, `linearregression_bert.py`, `run_bert_mlp.py` |
| Fine-tuning | `finetune_bert.py`, `finetune_ci.py`, `plot_finetune_curves.py` |
| Shared | `evaluation_2.py` (metrics, bootstrap, predictions), `mlp_pipeline.py` (PyTorch network) |
| Evaluation | `compare.py`, `error_analysis.py` |
| Extension | `extension_encoders.py` |

**With the central notebook.** Install the requirements (`pip install -r requirements.txt`), put the two Excel files in `data/` and run all the cells of `proyecto.ipynb`. Each stage **loads its results if they exist and computes them only if they are missing**; `RECOMPUTE` (per stage) or `FROM_SCRATCH = True` force recomputation. With the saved results the notebook runs in a few minutes on a CPU. The GPU stages (embedding extraction and fine-tuning) only run when their results are missing and a GPU is available; otherwise they stop with instructions. In Google Colab: upload the project folder to Drive, set `COLAB_DIR` in the first cell, choose a T4 GPU and run all the cells. Recomputing everything from the Excel files takes about 5–7 hours on a T4.

**From the command line**, every module runs on its own from the project folder, e.g. `python src/data_prep.py --data-dir data`, `python src/model_tfidf_logreg.py --level l1`, `python src/compare.py` or `python src/extension_encoders.py --models scibert --analysis`.

## 13\. External resources and use of AI tools

- **Data**: CORDIS H2020 projects (EU Open Data Portal), provided with the assignment.  
- **Pretrained models** (Hugging Face): `bert-base-uncased` (Devlin et al., 2019), `roberta-base` (Liu et al., 2019), `allenai/scibert_scivocab_uncased` (Beltagy et al., 2019), `allenai/specter2_base` (Singh et al., 2023). **Word vectors**: GloVe `glove-wiki-gigaword-300` (Pennington et al., 2014). **spaCy** `en_core_web_md`.  
- **Libraries**: scikit-learn, PyTorch, Hugging Face Transformers and Datasets, gensim, spaCy, pandas, NumPy, SciPy, Matplotlib, wordcloud.  
- The PyTorch network and its training loop follow the course notebook *Deep networks with PyTorch*; the preprocessing follows the course slides *Text Vectorization I* and the appendix of the assignment.  
- **Use of AI tools.**: Generative AI tools (Claude and ChatGPT) were used in this project to generate code and to write certain parts of this README. The team reviewed all AI-generated code and text. In all cases, project decisions were made by the members of the team.

