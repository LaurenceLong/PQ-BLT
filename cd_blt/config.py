"""Model dimensions, symbols and training-objective constants."""

from nanochat.tokenizer import SPECIAL_TOKENS

NATIVE_NAMES = tuple(SPECIAL_TOKENS)
BASE_VOCAB = 256 + len(NATIVE_NAMES)
EOB = BASE_VOCAB
LM_VOCAB = BASE_VOCAB + 1
BOS = 256 + NATIVE_NAMES.index("<|bos|>")
STOP_IDS = {BOS, 256 + NATIVE_NAMES.index("<|assistant_end|>")}
MAX_BLOCK_BYTES = 16
BYTE_WIDTH = 48
HISTORY_WIDTH = 256
LATENT_WIDTH = 768


# Fixed discounted policy and call-rate recipe.

POLICY_DISCOUNT_GAMMA = 0.99

TARGET_MAIN_RATE = 0.14286146479880446

RATE_BIAS_GAIN = 1.0

DECODER_DEPTH = 16

from .settings import TOKEN_MIXING_LAYERS
