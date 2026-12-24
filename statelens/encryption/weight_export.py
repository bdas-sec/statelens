"""Export PyTorch weights to binary format for C++ HE inference."""

import os
import struct
import numpy as np
import torch


def save_tensor_bin(data, path: str):
    """Save a tensor as raw float64 binary.

    Format: int64(ndim) + int64[ndim](shape) + float64[prod(shape)](data)
    """
    if torch.is_tensor(data):
        arr = data.detach().numpy().astype(np.float64)
    else:
        arr = np.asarray(data, dtype=np.float64)

    with open(path, "wb") as f:
        f.write(struct.pack("q", len(arr.shape)))
        for d in arr.shape:
            f.write(struct.pack("q", d))
        f.write(arr.tobytes())


def save_sample_bin(sample, path: str):
    """Save a single sample as flat float64 binary.

    Format: int64(n) + float64[n](data)
    """
    if torch.is_tensor(sample):
        arr = sample.detach().numpy().astype(np.float64).flatten()
    else:
        arr = np.asarray(sample, dtype=np.float64).flatten()

    with open(path, "wb") as f:
        f.write(struct.pack("q", len(arr)))
        f.write(arr.tobytes())


def export_simple_weights(classifier, norm_mean, norm_std, out_dir: str):
    """Export HEFriendlyClassifier weights for C++ binary."""
    os.makedirs(out_dir, exist_ok=True)
    save_tensor_bin(classifier.projector.weight, f"{out_dir}/fc0_weight.bin")
    save_tensor_bin(classifier.projector.bias, f"{out_dir}/fc0_bias.bin")
    save_tensor_bin(classifier.fc1.weight, f"{out_dir}/fc1_weight.bin")
    save_tensor_bin(classifier.fc1.bias, f"{out_dir}/fc1_bias.bin")
    save_tensor_bin(classifier.fc2.weight, f"{out_dir}/fc2_weight.bin")
    save_tensor_bin(classifier.fc2.bias, f"{out_dir}/fc2_bias.bin")
    save_tensor_bin(norm_mean, f"{out_dir}/norm_mean.bin")
    save_tensor_bin(norm_std, f"{out_dir}/norm_std.bin")


def export_attention_weights(classifier, out_dir: str):
    """Export SquaredAttentionClassifier weights for C++ binary."""
    os.makedirs(out_dir, exist_ok=True)
    save_tensor_bin(classifier.projector.weight, f"{out_dir}/proj_weight.bin")
    save_tensor_bin(classifier.projector.bias, f"{out_dir}/proj_bias.bin")
    save_tensor_bin(classifier.pos_embed.weight, f"{out_dir}/pos_embed.bin")
    save_tensor_bin(classifier.wq.weight, f"{out_dir}/wq_weight.bin")
    save_tensor_bin(classifier.wk.weight, f"{out_dir}/wk_weight.bin")
    save_tensor_bin(classifier.wv.weight, f"{out_dir}/wv_weight.bin")
    save_tensor_bin(classifier.wq.bias, f"{out_dir}/bq.bin")
    save_tensor_bin(classifier.wk.bias, f"{out_dir}/bk.bin")
    save_tensor_bin(classifier.wv.bias, f"{out_dir}/bv.bin")
    save_tensor_bin(classifier.wo.weight, f"{out_dir}/wo_weight.bin")
    save_tensor_bin(classifier.wo.bias, f"{out_dir}/bo.bin")
    save_tensor_bin(classifier.fc1.weight, f"{out_dir}/fc1_weight.bin")
    save_tensor_bin(classifier.fc1.bias, f"{out_dir}/fc1_bias.bin")
    save_tensor_bin(classifier.fc2.weight, f"{out_dir}/fc2_weight.bin")
    save_tensor_bin(classifier.fc2.bias, f"{out_dir}/fc2_bias.bin")
