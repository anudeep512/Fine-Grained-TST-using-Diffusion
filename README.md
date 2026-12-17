# Fine-Grained-TST-using-Diffusion

This project aims to solve the fine-grained style transfer problem in the domain of NLP.

Code for reproducing the results in [Fine-grained Text Style Transfer with Diffusion-Based
Language Models](https://arxiv.org/abs/2305.19512). The majority of the code is taken or adapted
from the [DiffuSeq repository](https://github.com/Shark-NLP/DiffuSeq) — see that repo for
environment configuration and package installation instructions.

## Layout

| Path | Contents |
|---|---|
| `code/` | Model, training, sampling and evaluation code (DiffuSeq-derived) |
| `datasets/` | Processed [StylePTB](https://github.com/lvyiwei1/StylePTB) splits, one directory per transfer |
| `results/` | Hypothesis/reference outputs used for metric evaluation, plus scratch notes |
| `presentations/` | Project presentations |
| `refs/` | Third-party reference papers — not ours, see [`refs/README.md`](refs/README.md) |
| `Report.pdf` | Project report |
| `main.ipynb`, `dump.py`, `tsne.py` | Exploratory and analysis helpers |
| `requirements.txt`, `requirements-original.txt` | Pinned environment |

Each `datasets/` subdirectory is either a single style transfer (such as `VEM` for verb emphasis),
the combined dataset for multitask training (`multitask`), or a compositional transfer (such as
`Tense + PP Removal`). Every split holds `train.jsonl`, `valid.jsonl`, and `test.jsonl`.

## Training

Go into the scripts directory:

```bash
cd code/scripts
```

In `train.sh`, set `data_dir` to the dataset you want (for example, verb emphasis uses
`../../datasets/VEM`). Also set `dataset` and `notes` to the desired dataset name. Then start
training:

```bash
bash train.sh
```

Checkpoints appear under `diffusiom_models/`.

## Inference

Edit `run_decode.sh` to include your dataset and the checkpoint you want, then:

```bash
bash run_decode.sh
```

Output lands under `generation_outputs/`.

## Evaluation

Use `tohypref.py` to convert an output json under `generation_outputs/` into hypothesis and
reference files. Then evaluate with [nlgeval](https://github.com/Maluuba/nlg-eval):

```bash
nlg-eval --hypothesis results/hyp.txt --references results/ref.txt
```

The `results/` directory in this repo contains the hypothesis/reference pairs from the runs
reported in `Report.pdf`:
`hyp-5500-10.txt` / `ref-5500-10.txt` and `hyp-5500-50.txt` / `ref-5500-50.txt`.

## License

See `LICENSE`.
