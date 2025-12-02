import os
import json
import math
import argparse
from pathlib import Path
from typing import List, Tuple, Dict, Optional

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover - tqdm is optional
    tqdm = None


# -------------------------------
# Utilities
# -------------------------------

def read_labels(labels_path: Path) -> List[Tuple[str, str]]:
    pairs = []
    with open(labels_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            # split on first tab
            if "\t" in line:
                name, text = line.split("\t", 1)
            else:
                # fallback: split on first whitespace
                parts = line.split(maxsplit=1)
                if len(parts) < 2:
                    continue
                name, text = parts[0], parts[1]
            pairs.append((name, text))
    return pairs


def derive_charset(pairs: List[Tuple[str, str]]) -> List[str]:
    s = set()
    for _, t in pairs:
        s.update(list(t))
    charset = sorted(s)
    return charset


def load_or_build_charset(data_dir: Path, pairs: List[Tuple[str, str]]) -> List[str]:
    ctxt = data_dir / "charset.txt"
    cjson = data_dir / "charset.json"
    if ctxt.exists():
        chars = [line.rstrip("\n") for line in open(ctxt, "r", encoding="utf-8")]
        return chars
    if cjson.exists():
        with open(cjson, "r", encoding="utf-8") as f:
            j = json.load(f)
            if isinstance(j, dict) and "characters" in j:
                return list(j["characters"])
            elif isinstance(j, list):
                return list(j)
    return derive_charset(pairs)


def ensure_output_charset(out_dir: Path, charset: List[str], blank_last: bool) -> Tuple[List[str], int]:
    """Ensure charset files exist in out_dir and return (charset_used, blank_index)."""
    used = list(charset)
    if blank_last:
        # DO NOT embed blank in charset.txt used by decoders that expect only visible symbols.
        blank_index = len(used)
    else:
        # Common default blank = 0; in that case you may prefer to leave charset untouched.
        blank_index = 0

    # Write files for inference tooling
    (out_dir / "charset.txt").write_text("\n".join(used), encoding="utf-8")
    (out_dir / "charset.json").write_text(
        json.dumps({"characters": used}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return used, blank_index


def save_config(out_dir: Path, cfg: Dict):
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")


# -------------------------------
# Dataset
# -------------------------------

class OCRDataset(Dataset):
    def __init__(
        self,
        data_dir: Path,
        pairs: List[Tuple[str, str]],
        charset: List[str],
        img_dir_name: str = "images",
        height: int = 32,
        max_width: int = 512,
        channels: int = 1
    ):
        self.data_dir = data_dir
        self.img_dir = data_dir / img_dir_name
        self.pairs = pairs
        self.charset = charset
        self.char2idx = {c: i for i, c in enumerate(self.charset)}
        self.height = height
        self.max_width = max_width
        self.channels = channels

    def __len__(self):
        return len(self.pairs)

    def _encode_text(self, text: str) -> List[int]:
        return [self.char2idx[c] for c in text if c in self.char2idx]

    def _load_image(self, p: Path) -> Image.Image:
        img = Image.open(p).convert("L")   # grayscale
        return img

    def _resize_keep_ar(self, img: Image.Image) -> Image.Image:
        # resize to fixed height; preserve aspect; clamp/pad width
        w, h = img.size
        if h != self.height:
            new_w = max(1, int(round(w * (self.height / h))))
            img = img.resize((new_w, self.height), Image.BILINEAR)
        return img

    def _pad_width(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        w_clamped = min(self.max_width, w)
        if w != w_clamped:
            img = img.resize((w_clamped, h), Image.BILINEAR)
            w = w_clamped
        if w < self.max_width:
            pad = Image.new("L", (self.max_width, h), 0)
            pad.paste(img, (0, 0))
            img = pad
        return img

    def __getitem__(self, idx):
        name, text = self.pairs[idx]
        img_path = self.img_dir / name
        img = self._load_image(img_path)
        img = self._resize_keep_ar(img)
        img = self._pad_width(img)

        # to tensor [C,H,W], normalized to [0,1], optionally replicate to 3-ch
        arr = np.array(img, dtype=np.float32) / 255.0
        if self.channels == 1:
            tensor = torch.from_numpy(arr).unsqueeze(0)               # [1,H,W]
        else:
            tensor = torch.from_numpy(np.stack([arr, arr, arr], 0))   # [3,H,W]

        target = torch.tensor(self._encode_text(text), dtype=torch.long)
        # Effective sequence length after conv stacks will be derived from width; here we carry width
        width = img.size[0]
        return tensor, target, width, text


class CTCCollate:
    def __init__(self, blank_index: int, max_width: int):
        self.blank_index = blank_index
        self.max_width = max_width

    def __call__(self, batch):
        imgs, tgts, widths, raw = zip(*batch)
        imgs = torch.stack(imgs, 0)  # [B,C,H,W], already padded to max width
        # Targets for CTC
        flat_targets = torch.cat(tgts)
        target_lengths = torch.tensor([len(t) for t in tgts], dtype=torch.long)
        # Input lengths in "time steps" are derived after the conv feature extractor.
        # We'll compute this inside the train loop from the model's conv shrinkage ratio.
        sample = {
            "images": imgs,
            "targets": flat_targets,
            "target_lengths": target_lengths,
            "raw_texts": raw
        }
        return sample


# -------------------------------
# Model (CRNN)
# -------------------------------

class SqueezeHeight(nn.Module):
    """Average over the height dimension while keeping width unchanged."""
    def forward(self, x):
        # x: [B,C,H,W] -> average along H but keep singleton dim for ONNX export
        return x.mean(dim=2, keepdim=True)


class ConvBackbone(nn.Module):
    """Small CRNN-like conv stack that reduces H to 1 via height averaging."""
    def __init__(self, in_ch: int):
        super().__init__()
        c = in_ch
        self.features = nn.Sequential(
            nn.Conv2d(c, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.ReLU(True),
            nn.MaxPool2d(2, 2),  # H/2, W/2

            nn.Conv2d(64, 128, 3, 1, 1), nn.BatchNorm2d(128), nn.ReLU(True),
            nn.MaxPool2d(2, 2),  # H/4, W/4

            nn.Conv2d(128, 256, 3, 1, 1), nn.BatchNorm2d(256), nn.ReLU(True),

            nn.Conv2d(256, 256, 3, 1, 1), nn.BatchNorm2d(256), nn.ReLU(True),
            nn.MaxPool2d(kernel_size=(2,1), stride=(2,1)),  # H/8, W/4

            nn.Conv2d(256, 512, 3, 1, 1), nn.BatchNorm2d(512), nn.ReLU(True),

            nn.Conv2d(512, 512, 3, 1, 1), nn.BatchNorm2d(512), nn.ReLU(True),
            nn.MaxPool2d(kernel_size=(2,1), stride=(2,1)),  # H/16, W/4

            # squeeze height to 1 (mean over height is ONNX friendly)
            SqueezeHeight()
        )

    def forward(self, x):
        # x: [B,C,H,W] -> [B,512,1,Wx]
        return self.features(x)


class CRNN(nn.Module):
    def __init__(self, in_ch: int, num_classes: int, lstm_h: int = 256, lstm_layers: int = 2):
        super().__init__()
        self.backbone = ConvBackbone(in_ch)
        self.proj = nn.Conv2d(512, 256, 1, 1, 0)
        self.bi_lstm = nn.LSTM(
            input_size=256,
            hidden_size=lstm_h,
            num_layers=lstm_layers,
            bidirectional=True,
            batch_first=False
        )
        self.classifier = nn.Linear(lstm_h * 2, num_classes)

    def forward(self, x):
        # x: [B,C,H,W]
        feat = self.backbone(x)        # [B,512,1,W']
        feat = self.proj(feat)         # [B,256,1,W']
        feat = feat.squeeze(2)         # [B,256,W']
        feat = feat.permute(2, 0, 1)   # [W',B,256]  (time, batch, feat)
        seq, _ = self.bi_lstm(feat)    # [W',B,2*h]
        logits = self.classifier(seq)  # [W',B,num_classes]
        return logits

    @staticmethod
    def conv_time_downsample(input_width: int) -> int:
        # Given the conv stack above:
        # W -> /2 (pool) -> /2 (pool) -> /1 (no pool) -> /1 -> /1 (pool (2,1)) -> /1 -> /1 (pool (2,1)) -> same
        # So overall width downsample is 4 (two 2x2 pools).
        return math.ceil(input_width / 4)


# -------------------------------
# Training / Evaluation
# -------------------------------

def greedy_ctc_decode(logits: torch.Tensor, blank: int) -> List[List[int]]:
    # logits: [T,B,C]
    probs = logits.detach().softmax(-1)
    idx = probs.argmax(-1)  # [T,B]
    idx = idx.cpu().numpy().tolist()
    # Collapse repeats and remove blanks per sequence
    out = []
    T, B = len(idx), len(idx[0])
    for b in range(B):
        prev = None
        seq = []
        for t in range(T):
            v = idx[t][b]
            if v == blank:
                prev = None
                continue
            if v == prev:
                continue
            seq.append(v)
            prev = v
        out.append(seq)
    return out


def idxs_to_text(idxs: List[int], charset: List[str]) -> str:
    return "".join(charset[i] for i in idxs if 0 <= i < len(charset))


def split_train_val(pairs: List[Tuple[str,str]], val_frac: float = 0.05, seed: int = 42):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(pairs))
    rng.shuffle(idx)
    n_val = max(1, int(len(pairs) * val_frac))
    val_idx = set(idx[:n_val].tolist())
    train, val = [], []
    for i, p in enumerate(pairs):
        (val if i in val_idx else train).append(p)
    return train, val


def train_one_epoch(model, loader, optimizer, ctc_loss, device, blank_index, epoch_idx: int, total_epochs: int):
    model.train()
    total_loss = 0.0
    iterator = tqdm(loader, desc=f"Epoch {epoch_idx}/{total_epochs}", leave=False) if tqdm else loader
    for batch in iterator:
        imgs = batch["images"].to(device)                  # [B,C,H,W]
        targets = batch["targets"].to(device)              # [sumL]
        target_lengths = batch["target_lengths"].to(device)

        B, C, H, W = imgs.shape
        logits = model(imgs)                               # [T,B,C]
        T = logits.shape[0]
        # input lengths per sample = T (all equal after padding)
        input_lengths = torch.full((B,), T, dtype=torch.long, device=device)

        logp = logits.log_softmax(-1)
        loss = ctc_loss(logp, targets, input_lengths, target_lengths)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()

        total_loss += loss.item()
        if tqdm and hasattr(iterator, "set_postfix"):
            iterator.set_postfix(loss=f"{loss.item():.4f}")

    if tqdm and hasattr(iterator, "close"):
        iterator.close()
    return total_loss / max(1, len(loader))

def cer(pred: str, gt: str) -> float:
    # Levenshtein distance / |gt|
    m, n = len(gt), len(pred)
    dp = list(range(n+1))
    for i in range(1, m+1):
        prev, dp[0] = dp[0], i
        for j in range(1, n+1):
            cur = dp[j]
            cost = 0 if gt[i-1] == pred[j-1] else 1
            dp[j] = min(dp[j]+1, dp[j-1]+1, prev+cost)
            prev = cur
    return dp[n] / max(1, m)

@torch.no_grad()
def evaluate(model, loader, device, blank_index, charset):
    model.eval()
    tot, exact = 0, 0
    cer_sum = 0.0
    for batch in loader:
        imgs = batch["images"].to(device)
        logits = model(imgs)
        pred_ids = greedy_ctc_decode(logits, blank_index)
        for i, ids in enumerate(pred_ids):
            pred = idxs_to_text(ids, charset).strip()
            gt = batch["raw_texts"][i].strip()
            if pred == gt:
                exact += 1
            cer_sum += cer(pred, gt)
            tot += 1
    return exact / max(1, tot), 1 - cer_sum / max(1, tot)


# -------------------------------
# Main
# -------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="dataset", help="Dataset root containing images/ and labels.txt")
    ap.add_argument("--labels", default="labels.txt", help="Relative path to labels file inside data-dir")
    ap.add_argument("--output", default="out", help="Output directory for ONNX and artifacts")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--height", type=int, default=32)
    ap.add_argument("--max-width", type=int, default=512)
    ap.add_argument("--channels", type=int, default=1, choices=[1,3])
    ap.add_argument("--blank-last", type=str, default="true",
                    help="true|false; if true, CTC blank index=len(charset)")
    ap.add_argument("--num-workers", type=int, default=0)
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    labels_path = data_dir / args.labels
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    pairs = read_labels(labels_path)
    if not pairs:
        raise SystemExit(f"No label pairs found in {labels_path}")

    charset = load_or_build_charset(data_dir, pairs)
    blank_last = str(args.blank_last).lower() in ("1", "true", "yes", "y")
    charset_used, blank_index = ensure_output_charset(out_dir, charset, blank_last)

    # Save training config for reproducibility
    save_config(out_dir, {
        "height": args.height,
        "max_width": args.max_width,
        "channels": args.channels,
        "blank_last": blank_last,
        "blank_index": blank_index,
        "num_classes": len(charset_used) + (1 if blank_last else 0),
        "lr": args.lr,
        "epochs": args.epochs,
        "batch_size": args.batch_size
    })

    # Split
    train_pairs, val_pairs = split_train_val(pairs, val_frac=0.05)

    # Datasets / loaders
    train_ds = OCRDataset(
        data_dir, train_pairs, charset_used,
        height=args.height, max_width=args.max_width, channels=args.channels
    )
    val_ds = OCRDataset(
        data_dir, val_pairs, charset_used,
        height=args.height, max_width=args.max_width, channels=args.channels
    )

    collate = CTCCollate(blank_index=blank_index, max_width=args.max_width)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, collate_fn=collate, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, collate_fn=collate, pin_memory=True)

    # Model / optim
    num_classes = len(charset_used) + (1 if blank_last else 0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = CRNN(in_ch=args.channels, num_classes=num_classes).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr)
    ctc_loss = nn.CTCLoss(blank=blank_index, zero_infinity=True)

    best_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        tr_loss = train_one_epoch(model, train_loader, optimizer, ctc_loss, device, blank_index, epoch, args.epochs)
        val_acc, val_char_acc = evaluate(model, val_loader, device, blank_index, charset_used)
        print(f"Epoch {epoch:02d}/{args.epochs}  loss={tr_loss:.4f}  val_acc={val_acc*100:.2f}% char_acc={val_char_acc*100:.2f}%")
        if val_acc >= best_acc:
            best_acc = val_acc
            # Save a PyTorch checkpoint too (optional)
            torch.save({"model": model.state_dict(),
                        "charset": charset_used,
                        "blank_index": blank_index}, out_dir / "best.pt")

    # ---------------- Export to ONNX ----------------
    model.eval()
    dummy = torch.randn(1, args.channels, args.height, args.max_width, device=device)

    onnx_path = out_dir / "model.onnx"
    # Dynamic axes: batch dimension and WIDTH (last spatial) become dynamic
    dynamic_axes = {
        "images": {0: "batch", 2: "height", 3: "width"},
        "logits": {0: "batch", 1: "time"}  # time steps vary with width after convs
    }

    class Wrapper(nn.Module):
        # Make a named input/output module for cleaner ONNX graph
        def __init__(self, m: CRNN):
            super().__init__()
            self.m = m
        def forward(self, images):
            # Returns logits [B,T,C] for broader inference compatibility
            return self.m(images).permute(1, 0, 2)

    wrapper = Wrapper(model)

    torch.onnx.export(
        wrapper,
        dummy,
        str(onnx_path),
        input_names=["images"],
        output_names=["logits"],
        dynamic_axes=dynamic_axes,
        opset_version=13,
        do_constant_folding=True
    )

    print(f"\nOK. Exported ONNX to: {onnx_path}")
    print(f"   Charset size: {len(charset_used)} (+ blank at index {blank_index})")
    print(f"   Config saved to: {out_dir/'config.json'}")
    print("   Tip: Use CTC greedy/beam decoding with the same charset and blank index during inference.")


if __name__ == "__main__":
    main()
