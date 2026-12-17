# Reference papers

Third-party publications used as background for this project. **These PDFs are not authored by
this repository's maintainer and are not covered by this repository's `LICENSE`.** All rights
remain with the original authors and publishers. They are collected here for private reference
only; prefer the official links below when citing or redistributing.

| File | Paper | Authors | Venue | Official copy |
|---|---|---|---|---|
| `diffuseq.pdf` | DiffuSeq: Sequence to Sequence Text Generation with Diffusion Models | Shansan Gong, Mukai Li, Jiangtao Feng, Zhiyuan Liu, Lingpeng Kong | ICLR 2023 | <https://openreview.net/forum?id=jSeQEykFJc> |
| `ddim.pdf` | Denoising Diffusion Implicit Models | Jiaming Song, Chenlin Meng, Stefano Ermon | ICLR 2021 | <https://arxiv.org/abs/2010.02502> |
| `fine-grained-tst.pdf` | Fine-grained Text Style Transfer with Diffusion-Based Language Models | Yiwei Lyu, Tiange Luo, et al. | ACL 2023 Workshop (arXiv 2305.19512) | <https://arxiv.org/abs/2305.19512> |
| `cross-attention.pdf` | Fine-Grained **Image** Style Transfer with Visual Transformers | Jianbo Wang, Huan Yang, Jianlong Fu, Toshihiko Yamasaki | ACM MM 2022 (arXiv 2210.05171) | <https://arxiv.org/abs/2210.05171> |

## Note on filenames

`cross-attention.pdf` is named for the mechanism it was filed under, but its actual content is
**"Fine-Grained Image Style Transfer with Visual Transformers"** — an *image* style transfer paper
using visual transformers, not a text-only cross-attention reference. The filename was kept to
preserve the original collection's naming; the table above is authoritative.

If you want image files served efficiently from git, consider `git lfs track 'refs/*.pdf'`.
