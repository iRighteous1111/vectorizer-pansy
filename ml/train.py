"""Train VectorCleanNet on procedural flat graphics and export ONNX + VCW + parity fixture."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import onnx
import onnxruntime as ort

from data_gen import ML_GENERATOR_ID, ML_TRAIN_SEED, build_validation_set, degrade_patch, generate_clean_patch
from model import VectorCleanNet, count_parameters, export_vcw

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = REPO_ROOT / "models"


def sobel_edges(x: torch.Tensor) -> torch.Tensor:
    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=x.device).view(1, 1, 3, 3)
    ky = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], device=x.device).view(1, 1, 3, 3)
    kx = kx.repeat(3, 1, 1, 1)
    ky = ky.repeat(3, 1, 1, 1)
    gx = F.conv2d(x, kx, padding=1, groups=3)
    gy = F.conv2d(x, ky, padding=1, groups=3)
    return torch.sqrt(gx * gx + gy * gy + 1e-6)


def flat_tv_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    dx_t = torch.abs(target[:, :, :, 1:] - target[:, :, :, :-1])
    dy_t = torch.abs(target[:, :, 1:, :] - target[:, :, :-1, :])
    mask_x = (dx_t < 0.015).float()
    mask_y = (dy_t < 0.015).float()
    dx_p = torch.abs(pred[:, :, :, 1:] - pred[:, :, :, :-1])
    dy_p = torch.abs(pred[:, :, 1:, :] - pred[:, :, :-1, :])
    return (dx_p * mask_x).mean() + (dy_p * mask_y).mean()


def psnr_batch(pred: torch.Tensor, target: torch.Tensor) -> float:
    mse = torch.mean((pred - target) ** 2, dim=(1, 2, 3)).clamp(min=1e-10)
    psnrs = 10.0 * torch.log10(1.0 / mse)
    return float(psnrs.mean().item())


def make_batch(rng: np.random.Generator, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    degs = []
    cleans = []
    for _ in range(batch_size):
        clean = generate_clean_patch(rng, 128)
        deg, _ = degrade_patch(clean, rng)
        cleans.append(np.transpose(clean, (2, 0, 1)).astype(np.float32) / 255.0)
        degs.append(np.transpose(deg, (2, 0, 1)).astype(np.float32) / 255.0)
    return torch.from_numpy(np.stack(degs)), torch.from_numpy(np.stack(cleans))


def evaluate(model: VectorCleanNet, val_deg: torch.Tensor, val_clean: torch.Tensor, val_is_clean: np.ndarray, device: torch.device) -> tuple[float, float, float]:
    model.eval()
    with torch.no_grad():
        x = val_deg.to(device)
        y = val_clean.to(device)
        preds = []
        for i in range(0, x.shape[0], 16):
            preds.append(model(x[i : i + 16]))
        pred = torch.cat(preds, dim=0)
        deg_mask = ~torch.from_numpy(val_is_clean).to(device)
        clean_mask = torch.from_numpy(val_is_clean).to(device)
        in_psnr = psnr_batch(x[deg_mask], y[deg_mask])
        out_psnr = psnr_batch(pred[deg_mask], y[deg_mask])
        clean_psnr = psnr_batch(pred[clean_mask], y[clean_mask]) if clean_mask.any() else 99.0
    model.train()
    return in_psnr, out_psnr - in_psnr, clean_psnr


def main() -> None:
    torch.manual_seed(ML_TRAIN_SEED & 0xFFFF_FFFF)
    np.random.seed(ML_TRAIN_SEED & 0xFFFF_FFFF)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_cuda = device.type == "cuda"
    steps = 2500 if is_cuda else 600
    batch_size = 24 if is_cuda else 16

    model = VectorCleanNet().to(device)
    print(f"[ml] generator={ML_GENERATOR_ID} device={device} params={count_parameters(model)} steps={steps} batch={batch_size}")

    val_deg_np, val_clean_np, val_is_clean = build_validation_set(128, ML_TRAIN_SEED + 777)
    val_deg = torch.from_numpy(val_deg_np)
    val_clean = torch.from_numpy(val_clean_np)

    rng = np.random.default_rng(ML_TRAIN_SEED)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-5)

    best_score = -1e9
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        deg_cpu, clean_cpu = make_batch(rng, batch_size)
        deg = deg_cpu.to(device)
        clean = clean_cpu.to(device)

        pred = model(deg)
        l1 = F.l1_loss(pred, clean)
        edge_l1 = F.l1_loss(sobel_edges(pred), sobel_edges(clean))
        tv = flat_tv_loss(pred, clean)
        loss = l1 + 0.25 * edge_l1 + 0.05 * tv

        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

        if step == 1 or step % 250 == 0 or step == steps:
            in_psnr, gain, clean_psnr = evaluate(model, val_deg, val_clean, val_is_clean, device)
            elapsed = time.perf_counter() - t0
            print(
                f"step {step:4d}/{steps} | loss={loss.item():.4f} | val_in={in_psnr:.2f}dB | gain={gain:+.2f}dB | clean_id={clean_psnr:.2f}dB | {elapsed:.1f}s"
            )
            # Combined checkpoint criterion respecting both restoration gain and clean identity
            score = gain + 0.15 * min(clean_psnr, 48.0)
            if score > best_score and clean_psnr >= 41.0:
                best_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model = model.cpu().eval()
    in_psnr, gain, clean_psnr = evaluate(model, val_deg, val_clean, val_is_clean, torch.device("cpu"))
    print(f"[ml] final best model: val_in={in_psnr:.2f}dB gain={gain:+.2f}dB clean_id={clean_psnr:.2f}dB")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    onnx_path = MODELS_DIR / "vector_clean_v1.onnx"
    vcw_path = MODELS_DIR / "vector_clean_v1.vcw"
    fixture_path = MODELS_DIR / "parity_fixture.json"

    dummy = torch.zeros(1, 3, 128, 128, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {2: "height", 3: "width"}, "output": {2: "height", 3: "width"}},
        opset_version=17,
        dynamo=False,
    )
    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)

    export_vcw(model, vcw_path)

    # Parity verification + fixture generation using onnxruntime
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    fix_rng = np.random.default_rng(ML_TRAIN_SEED + 9001)
    patch128 = generate_clean_patch(fix_rng, 128)
    deg128, _ = degrade_patch(patch128, fix_rng)
    crop16 = deg128[48:64, 48:64, :]
    inp = np.transpose(crop16, (2, 0, 1)).astype(np.float32)[None, ...] / 255.0
    with torch.no_grad():
        torch_out = model(torch.from_numpy(inp)).numpy()
    ort_out = sess.run(["output"], {"input": inp})[0]
    max_diff = float(np.max(np.abs(torch_out - ort_out)))
    print(f"[ml] onnx vs torch max_abs_diff={max_diff:.6e} vcw_bytes={vcw_path.stat().st_size} onnx_bytes={onnx_path.stat().st_size}")
    assert max_diff < 1e-4, f"ONNX parity diff too large: {max_diff}"

    fixture = {
        "width": 16,
        "height": 16,
        "input_chw": inp[0].reshape(-1).tolist(),
        "output_chw": ort_out[0].reshape(-1).tolist(),
    }
    fixture_path.write_text(json.dumps(fixture), encoding="utf-8")
    print(f"[ml] wrote {onnx_path}, {vcw_path}, {fixture_path}")


if __name__ == "__main__":
    main()
