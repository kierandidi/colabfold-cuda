#!/usr/bin/env python3
"""MarinFold's weights for the native port (mfold/, cf-mfold), in the model.idx/model.bin format the ports read.

    pip install torch numpy safetensors huggingface_hub
    python3 dev/tools/export_mfold.py [<out dir>] [--weights=<checkpoint dir>] [--model=<nickname>]

<out dir> defaults to weights/mfold/ at the top of the checkout, where cf-mfold looks. The checkpoint
(buckets/open-athena/MarinFold on Hugging Face, ~5.9 GB of float32) is downloaded into <checkpoint dir>
(default ~/.cache/localfold/mfold-checkpoint) if it is not there already. The export is ~5.9 GB of float32.

The model is Qwen3 1.47B (vocab 2845, hidden 2048, 24 layers, 32 query heads over 8 key/value heads, head 64,
SwiGLU 8192, RMSNorm eps 1e-5, untied lm_head) speaking MarinFold's contacts-v1 document format. Four conversions
happen here and nowhere else:
  - every linear is written input-major ([in][out]), ef2's gemm being Y[rows,out] = X[rows,in] Wt[in,out];
    torch's nn.Linear.weight is [out][in];
  - q, k and v are concatenated along output columns into one [2048][3072] matrix, so the projection is one GEMM
    (plm/esmc.cuh's qkv does the same). Query columns come first, then key, then value;
  - gate_proj and up_proj are concatenated into one [2048][16384], gate first: ef2's swigluK gates the FIRST half
    (silu(h[:F]) h[F:]) and Qwen3's MLP is down(silu(gate(x)) up(x)), so no swap is needed;
  - the embedding stays [vocab][hidden] (it is gathered, not multiplied) and lm_head is transposed to
    [hidden][vocab] (it is multiplied).

🔴 TWO THINGS THAT ARE SILENT IF THEY ARE WRONG, both recorded as metadata here so the port cannot guess:
  - Qwen3 applies a per-head RMSNorm to q and to k over head_dim=64, BEFORE the rotation, which Llama does not.
    Their scales are mfold/blocks/<l>/qNorm and kNorm.
  - the rotation is llama3-scaled at theta 500000, not plain theta 10000. marinfold/inference/_config.py measures
    a checkpoint loaded with the plain rotation at 3.179 nats/token against 2.414 - it does not error, it is just
    worse. meta/ropeTheta, ropeFactor, ropeLowFreq, ropeHighFreq and ropeOrigMax carry the config's own values.

Entries (f/ prefix, as ef2's F() reads them):
  mfold/embed [2845][2048], mfold/finalNorm [2048], mfold/lmHead [2048][2845]
  mfold/blocks/<l>/attnNorm [2048], qkv [2048][3072], qNorm [64], kNorm [64], attnOut [2048][2048],
                   ffnNorm [2048], mlpUp [2048][16384], mlpDown [8192][2048]
  meta: layers, hidden, heads, kvHeads, headDim, inter, vocab, rmsEps, ropeTheta, ropeFactor, ropeLowFreq,
        ropeHighFreq, ropeOrigMax, ctx
  meta/tok/...: the token ids the port needs - frame (contactsV1, beginSequence, beginStatements, contact, end,
        nTerm, cTerm, unk), pos0 (the id of <p0>; <pN> is pos0 + N) and aa/<one letter> for the 20 amino acids.
        Read from the checkpoint's own tokenizer.json, never assumed: a later checkpoint may append to the vocab.
"""
import glob, json, os, re, sys
import numpy as np

args = [x for x in sys.argv[1:] if not x.startswith("--")]
opts = dict(x[2:].split("=", 1) for x in sys.argv[1:] if x.startswith("--") and "=" in x)
HERE = os.path.dirname(os.path.abspath(__file__))
out_dir = args[0] if args else os.path.join(HERE, "..", "..", "weights", "mfold")
src = os.path.expanduser(opts.get("weights", "~/.cache/localfold/mfold-checkpoint"))
nickname = opts.get("model", "contacts-v1-exp277-m2-p06-full-epoch-1.5B")
REPO, PREFIX = "buckets/open-athena/MarinFold", "checkpoints/%s/hf" % nickname

# the amino acids in the vocabulary's order (contacts_v1/vocab.py AMINO_ACIDS), one letter -> three
AA = {"A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS", "Q": "GLN", "E": "GLU", "G": "GLY",
      "H": "HIS", "I": "ILE", "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE", "P": "PRO", "S": "SER",
      "T": "THR", "W": "TRP", "Y": "TYR", "V": "VAL"}
FRAME = {"contactsV1": "<contacts-v1>", "beginSequence": "<begin_sequence>", "beginStatements": "<begin_statements>",
         "contact": "<contact>", "end": "<end>", "nTerm": "<n-term>", "cTerm": "<c-term>", "unk": "<UNK>"}


def find_checkpoint(path):
    """<path> itself if it holds the checkpoint, else download the HF bucket folder into it."""
    if glob.glob(os.path.join(path, "*.safetensors")):
        return path
    from huggingface_hub import list_bucket_tree, sync_bucket      # (a bucket is not a model repo: snapshot_download refuses its name)
    # (MarinFold publishes a checkpoint as hf/step-<N>/: the newest alone is fetched)
    files = list_bucket_tree(REPO.split("/", 1)[1], PREFIX, recursive=True)
    steps = [n for f in files for n in re.findall(r"/hf/step-(\d+)/", f.path)]
    folder = "%s/step-%s" % (PREFIX, max(steps, key=int)) if steps else PREFIX
    print("downloading %s/%s -> %s" % (REPO, folder, path), flush=True)
    sub = os.path.join(path, folder)
    os.makedirs(sub, exist_ok=True)
    sync_bucket("hf://%s/%s" % (REPO, folder), sub)
    return sub


def read_tensors(path):
    from safetensors.numpy import load_file
    t = {}
    for f in sorted(glob.glob(os.path.join(path, "*.safetensors"))):
        t.update(load_file(f))
    if not t:
        raise SystemExit("no *.safetensors in %s" % path)
    return t


def token_ids(path):
    """the ids the port needs, out of the checkpoint's own tokenizer.json (a WordLevel vocabulary, no merges)"""
    tj = os.path.join(path, "tokenizer.json")
    if not os.path.exists(tj):
        raise SystemExit("no tokenizer.json in %s" % path)
    spec = json.load(open(tj))
    if spec["model"]["type"] != "WordLevel":
        raise SystemExit("tokenizer is %s, not WordLevel - the port's encoder assumes one token a word"
                         % spec["model"]["type"])
    vocab = spec["model"]["vocab"]
    ids = {}
    for key, token in FRAME.items():
        if token not in vocab:
            raise SystemExit("%s missing from the vocabulary" % token)
        ids["tok/" + key] = vocab[token]
    for one, three in AA.items():
        ids["tok/aa/" + one] = vocab["<%s>" % three]
    ids["tok/pos0"] = vocab["<p0>"]
    # <pN> must be one contiguous run, or the port cannot address a position as pos0 + N
    n = 0
    while "<p%d>" % n in vocab:
        if vocab["<p%d>" % n] != ids["tok/pos0"] + n:
            raise SystemExit("<p%d> is id %d, not %d: the position tokens are not contiguous"
                             % (n, vocab["<p%d>" % n], ids["tok/pos0"] + n))
        n += 1
    ids["tok/posCount"] = n
    print("tokens: %d positions from id %d, <end> %d" % (n, ids["tok/pos0"], ids["tok/end"]))
    return ids


def rope_meta(cfg):
    """theta and the llama3 scaling, from the checkpoint's own config - never defaulted"""
    scaling = cfg.get("rope_scaling") or cfg.get("rope_parameters") or {}      # (transformers 5 writes only the second)
    kind = scaling.get("rope_type", scaling.get("type", "default"))
    if kind not in ("default", "llama3"):
        raise SystemExit("rope_type %r is not one the port implements (default, llama3)" % kind)
    return {"ropeTheta": float(scaling.get("rope_theta") or cfg["rope_theta"]),
            "ropeFactor": float(scaling.get("factor", 1.0)) if kind == "llama3" else 1.0,
            "ropeLowFreq": float(scaling.get("low_freq_factor", 1.0)) if kind == "llama3" else 0.0,
            "ropeHighFreq": float(scaling.get("high_freq_factor", 4.0)) if kind == "llama3" else 0.0,
            "ropeOrigMax": float(scaling.get("original_max_position_embeddings",
                                             cfg["max_position_embeddings"])) if kind == "llama3" else 0.0}


def main():
    path = find_checkpoint(src)
    cfg = json.load(open(os.path.join(path, "config.json")))
    if cfg["architectures"] != ["Qwen3ForCausalLM"]:
        raise SystemExit("architecture %r is not Qwen3ForCausalLM" % (cfg["architectures"],))
    if cfg.get("tie_word_embeddings"):
        raise SystemExit("tied embeddings: the port reads a separate lm_head")
    if any(t != "full_attention" for t in cfg.get("layer_types", ["full_attention"])):
        raise SystemExit("sliding-window layers: the port's attention is full")
    T = read_tensors(path)
    L, C, I = cfg["num_hidden_layers"], cfg["hidden_size"], cfg["intermediate_size"]
    HD, HQ, HKV = cfg["head_dim"], cfg["num_attention_heads"], cfg["num_key_value_heads"]

    def t(name):      # torch [out][in] -> [in][out], the layout ef2's gemm reads
        return np.ascontiguousarray(T[name].T, dtype=np.float32)

    def v(name):
        return np.ascontiguousarray(T[name], dtype=np.float32)

    entries = [("f/mfold/embed", v("model.embed_tokens.weight")),
               ("f/mfold/finalNorm", v("model.norm.weight")),
               ("f/mfold/lmHead", t("lm_head.weight"))]
    for l in range(L):
        b, p = "f/mfold/blocks/%d/" % l, "model.layers.%d." % l
        # q | k | v side by side: one [C][HQ*HD + 2*HKV*HD] GEMM a block
        qkv = np.concatenate([t(p + "self_attn.q_proj.weight"), t(p + "self_attn.k_proj.weight"),
                              t(p + "self_attn.v_proj.weight")], axis=1)
        # gate | up side by side, gate first: swigluK gates the first half
        mlp = np.concatenate([t(p + "mlp.gate_proj.weight"), t(p + "mlp.up_proj.weight")], axis=1)
        entries += [(b + "attnNorm", v(p + "input_layernorm.weight")),
                    (b + "qkv", qkv),
                    (b + "qNorm", v(p + "self_attn.q_norm.weight")),
                    (b + "kNorm", v(p + "self_attn.k_norm.weight")),
                    (b + "attnOut", t(p + "self_attn.o_proj.weight")),
                    (b + "ffnNorm", v(p + "post_attention_layernorm.weight")),
                    (b + "mlpUp", mlp),
                    (b + "mlpDown", t(p + "mlp.down_proj.weight"))]

    meta = {"layers": L, "hidden": C, "heads": HQ, "kvHeads": HKV, "headDim": HD, "inter": I,
            "vocab": cfg["vocab_size"], "ctx": cfg["max_position_embeddings"],
            "rmsEps": float(cfg["rms_norm_eps"])}
    meta.update(rope_meta(cfg))
    meta.update(token_ids(path))

    os.makedirs(out_dir, exist_ok=True)
    lines, total = [], 0
    with open(os.path.join(out_dir, "model.bin"), "wb") as f:
        for name, arr in entries:
            lines.append("t %s %d %d" % (name, f.tell() // 4, arr.size))
            for k, dim in enumerate(arr.shape):
                lines.append("m %s#%d %d" % (name, k, dim))
            lines.append("m %s#r %d" % (name, arr.ndim))
            f.write(arr.tobytes())
            total += arr.size
        size = f.tell()
    lines += ["m meta/%s %r" % (k, x) for k, x in meta.items()]
    with open(os.path.join(out_dir, "model.idx"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote %s: %d tensors, %.3f G parameters, %.2f GB"
          % (out_dir, len(entries), total / 1e9, size / 1e9))


if __name__ == "__main__":
    main()
