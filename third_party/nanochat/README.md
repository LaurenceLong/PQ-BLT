# Nanochat support code

Source: https://github.com/karpathy/nanochat

Upstream revision: `92d63d4e8bb4df75c3b71618f31ddde2378b2bcd`.

The vendored support modules retain the upstream MIT license. Python formatting
differs from upstream. The only AST-level change in these support modules is
`nanochat/dataset.py`: `HF_ENDPOINT` and `NANOCHAT_DATASET_BASE_URL` environment
variables can override the dataset download endpoint. Defaults retain the
upstream dataset URL. Exact distributed file hashes are recorded in FILES.json.

The separate official CORE sources at `cd_blt/resources/official/` are exact
upstream bytes from the same revision, with their own copy of the MIT notice.
Their SHA-256 hashes are:

| Source | SHA-256 |
| --- | --- |
| `core_eval.py` | `9303997ff17fa48ad5e5730f33b7e79a687cc2a1fdad928666bb63dc3514c51d` |
| `base_eval.py` | `644083a99ded710f677b25168ca76fd0416dc7ef3890d346a72f76a20bb522fe` |

Flash Linear Attention is installed as an external dependency. It is not
vendored here: https://github.com/fla-org/flash-linear-attention
