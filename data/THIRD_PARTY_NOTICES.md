# Third-party dataset notices

## MBPP

The mixed corpus includes the first 650 records, sorted by `task_id`, from
Google Research's Mostly Basic Python Problems dataset. MBPP consists of
crowd-sourced beginner Python problem solutions; these are not claimed to be
student submissions. The dataset card declares CC-BY-4.0. Attribution:
Google Research and Austin et al., *Program Synthesis with Large Language
Models* (2021). Source snapshot:
`google-research/google-research` commit
`f82046ba5aabbbb427dbfd38a254d26bff08b533`, file `mbpp/mbpp.jsonl`.

- Dataset: https://huggingface.co/datasets/Muennighoff/mbpp
- Source: https://github.com/google-research/google-research/tree/master/mbpp
- License: https://creativecommons.org/licenses/by/4.0/
- Paper: https://arxiv.org/abs/2108.07732

## Student Code Similarity & Plagiarism Labels

Version 1 of Ehsan Khani's Kaggle dataset contains 174 Python files and a
labeled pair table. Kaggle dataset metadata declares MIT. The author describes
this as a handmade, manually curated set designed to simulate realistic
student submissions and cheating scenarios; it is **not verified real student
work**. Of the 174 source files, the benchmark includes 173 non-empty code
records and excludes the empty `submission97.py` plus all five unique labeled
pairs that reference it (two positive and three negative). The final corpus
has 287 pair labels across both sources. Identical duplicate pair rows are
deduplicated and contradictory labels are rejected. Attribution: Ehsan Khani.

- Dataset: https://www.kaggle.com/datasets/ehsankhani/student-code-similarity-and-plagiarism-labels
- Public source mirror: https://github.com/ehsankhani/cheating_detector
- License metadata: MIT, as declared on the Kaggle dataset page

The downloader uses the Kaggle dataset's versioned download endpoint, not the
GitHub mirror's files as an independent license grant. The mirror has no
repository-level `LICENSE`; do not infer a separate license for unrelated
repository contents.

## FalconCode access status

FalconCode is a large corpus of actual anonymized university-course submissions,
but its Hugging Face dataset is gated and requires the user to accept its
conditions and request access. This project does not attempt to bypass that
gate or request access on anyone's behalf. Once authorized, a user may export
an approved subset into the documented JSONL schema and retain the dataset's
own access and redistribution restrictions; do not publish gated code.
# Embedding cache

`mixed-corpus.embeddings.npy` is derived from the corpus records listed below
using Microsoft CodeBERT. The source attribution and licence notices below
also apply to the underlying data; review the model's applicable terms before
redistribution.

