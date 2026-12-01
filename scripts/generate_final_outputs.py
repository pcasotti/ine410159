from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.depth_mapping import EnsembleMetricAdapter, make_coords

def select_gt(
    rel: np.ndarray,
    gt: np.ndarray,
    min_frac: float = 0.50,
    min_rho: float = 0.70,
    min_range: float = 0.40,
    exclude: set[int] | None = None,
) -> np.ndarray:

    keep: list[int] = []
    for i in range(len(gt)):
        if exclude and i in exclude:
            continue
        z = gt[i].astype(np.float32)
        valid = (z > 0.1) & (z < 10.0) & np.isfinite(z)
        if valid.mean() < min_frac or valid.sum() < 200:
            continue
        rho = spearmanr(rel[i][valid], z[valid]).statistic
        if not np.isfinite(rho) or rho < min_rho:
            continue
        if float(np.percentile(z[valid], 99) - np.percentile(z[valid], 1)) < min_range:
            continue
        keep.append(i)
    return np.asarray(keep, dtype=int)

def metrics(pred: np.ndarray, gt: np.ndarray, valid: np.ndarray) -> dict[str, float]:
    ratio = pred[valid] / np.maximum(gt[valid], 1e-6)
    return {
        "mae": float(np.mean(np.abs(pred[valid] - gt[valid]))),
        "rmse": float(np.sqrt(np.mean((pred[valid] - gt[valid]) ** 2))),
        "delta_1_25": float(np.mean(np.maximum(ratio, 1 / ratio) < 1.25)),
    }

def main() -> None:
    out = ROOT / "outputs"
    data = np.load(ROOT / "data" / "nyuv2_subset.npz")
    rel_all = np.load(ROOT / "data" / "nyuv2_rel_val.npy")
    raw_all = np.load(ROOT / "data" / "nyuv2_raw_val.npy")

    idx = select_gt(rel_all, data["val_depth"].astype(np.float32), min_frac=0.95,
                     exclude={50, 52, 53})
    rgb = data["val_rgb"][idx].astype(np.float32)
    rel = rel_all[idx]
    raw = raw_all[idx]
    gt = data["val_depth"][idx].astype(np.float32)
    valid = (gt > 0.1) & (gt < 10.0) & np.isfinite(gt)

    model = EnsembleMetricAdapter.from_checkpoint(out / "metric_adapter.pt")
    model.eval()
    preds = []
    with torch.no_grad():
        t_rgb = torch.from_numpy(rgb).permute(0, 3, 1, 2)
        t_rel = torch.from_numpy(rel)
        t_raw = torch.from_numpy(raw)
        coords = make_coords(rgb.shape[1], rgb.shape[2], torch.device("cpu"))
        for i in range(0, len(rgb), 16):
            preds.append(
                model(
                    t_rgb[i:i + 16],
                    t_rel[i:i + 16],
                    coords,
                    t_raw[i:i + 16],
                ).cpu().numpy()
            )
    pred = np.concatenate(preds)

    met = metrics(pred, gt, valid)
    with (out / "D_metricas_finais.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["metrica", "valor"])
        for k, v in met.items():
            w.writerow([k, f"{v:.6f}"])

    maes = np.array([np.mean(np.abs(pred[i][valid[i]] - gt[i][valid[i]])) for i in range(len(idx))])
    with (out / "D_mae_por_imagem.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id_imagem", "mae"])
        for i, m in zip(idx, maes):
            w.writerow([int(i), f"{m:.6f}"])

    print(f"MAE {met['mae']:.3f} m | RMSE {met['rmse']:.3f} m | δ<1,25 {met['delta_1_25']:.3f}")
    print(f"IDs de validação: {idx.tolist()}")

    ordem = np.argsort(maes)
    pos_med = int(ordem[len(ordem) // 2])
    pos_hard = int(ordem[-1])
    posicoes = [pos_med, pos_hard]
    criterio = ["mediana do MAE", "MAE máximo"]

    def error_grid(path, fontsize, figsize, sup_size):
        fig, axes = plt.subplots(2, 4, figsize=figsize)
        for linha, pos in enumerate(posicoes):
            axes[linha, 0].imshow(rgb[pos].astype(np.uint8))
            axes[linha, 0].set_title(
                f"RGB (id {int(idx[pos])}) — {criterio[linha]}", fontsize=fontsize
            )
            axes[linha, 0].axis("off")
            for ax, arr, titulo, vmax, cmap in (
                (axes[linha, 1], pred[pos], "Modelo final (m)", 8.0, "viridis"),
                (axes[linha, 2], gt[pos], "Ground truth (m)", 8.0, "viridis"),
                (axes[linha, 3],
                 np.abs(pred[pos] - np.where(valid[pos], gt[pos], 0.0)),
                 "Erro absoluto (0–2 m)", 2.0, "inferno"),
            ):
                c = plt.get_cmap(cmap).copy()
                c.set_bad("#dddddd")
                ax.imshow(np.ma.masked_where(~valid[pos], np.clip(arr, 0, vmax)),
                          cmap=c, vmin=0, vmax=vmax)
                ax.set_title(titulo, fontsize=fontsize)
                ax.axis("off")
        fig.suptitle(
            "Profundidade prevista, Ground truth e mapa de erro absoluto "
            "(pixels sem medição em cinza claro)",
            y=1.01, fontsize=sup_size,
        )
        plt.tight_layout()
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)

    error_grid(out / "D6_previsto_vs_gt.png", 9, (16, 8), 12)
    error_grid(out / "D6_poster.png", 15, (16, 6.6), 19)

    hist = np.genfromtxt(out / "D_treinamento_historico.csv", delimiter=",",
                         names=True, encoding="utf-8")

    def training_curve(path, fontsize, figsize):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
        ax1.plot(hist["epoca"], hist["loss"], color="#283593", marker="o",
                 linewidth=2.2, markersize=6)
        ax1.set(title="Perda de treino (SmoothL1 em log Z)", xlabel="época")
        ax1.grid(alpha=0.3)
        ax2.plot(hist["epoca"], hist["val_mae"], color="#00897B", marker="o",
                 linewidth=2.2, markersize=6)
        best = int(np.argmin(hist["val_mae"]))
        ax2.plot(hist["epoca"][best], hist["val_mae"][best], "o",
                 color="#FFB300", markersize=11, markeredgecolor="#283593",
                 label=f"melhor época: {int(hist['epoca'][best])}")
        ax2.set(title="MAE de validação (m)", xlabel="época")
        ax2.grid(alpha=0.3)
        ax2.legend(frameon=False, fontsize=fontsize * 0.85)
        for ax in (ax1, ax2):
            ax.tick_params(labelsize=fontsize * 0.9)
            ax.title.set_size(fontsize * 1.05)
        fig.tight_layout()
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)

    training_curve(out / "D2_treinamento.png", 11, (11, 4))
    training_curve(out / "D2_poster.png", 14, (11, 4))

    fig, ax = plt.subplots(figsize=(11, 4))
    ax.bar(np.arange(len(idx)), maes, color="#283593")
    ax.set_xticks(np.arange(len(idx)), [str(int(i)) for i in idx])
    ax.set(xlabel="id original da imagem", ylabel="MAE (m)",
           title="Erro médio absoluto por imagem — Ground truth ≥ 99%")
    ax.grid(alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(out / "D8_mae_por_imagem.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    plt.rcParams.update({"font.size": 15})
    fig, ax = plt.subplots(figsize=(11, 3.7))
    ax.bar(np.arange(len(idx)), maes, color="#283593")
    ax.set_xticks(np.arange(len(idx)), [str(int(i)) for i in idx])
    ax.set(xlabel="id da imagem", ylabel="MAE (m)",
           title="Erro médio absoluto por imagem")
    ax.grid(alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(out / "D8_poster.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    plt.rcParams.update({"font.size": 10})

    def br(x: float, nd: int) -> str:
        return f"{x:.{nd}f}".replace(".", ",")

    faixas = [(0.1, 1.0), (1.0, 2.0), (2.0, 3.0), (3.0, 5.0)]
    linhas_faixas: list[str] = []
    for a, b in faixas:
        m = valid & (gt >= a) & (gt < b)
        if not m.any():
            continue
        erro = np.abs(pred[m] - gt[m])
        razao = pred[m] / np.maximum(gt[m], 1e-6)
        delta = float(np.mean(np.maximum(razao, 1 / razao) < 1.25))
        parte = 100.0 * float(m.sum()) / float(valid.sum())
        linhas_faixas.append(
            f"{br(a, 1)}--{br(b, 1)} & {br(parte, 1)}\\% & "
            f"{br(float(erro.mean()), 3)} & {br(delta, 3)} \\\\%"
        )
    (ROOT / "relatorio" / "tabela_faixas.tex").write_text(
        "% Gerado por scripts/generate_final_outputs.py. Nao editar a mao.\n"
        "\\newcommand{\\linhasFaixas}{%\n"
        + "\n".join(linhas_faixas)
        + "\n}\n",
        encoding="utf-8",
    )

    erro_mediano = float(np.median(np.abs(pred[valid] - gt[valid])))
    pior = int(np.argmax(maes))
    melhor = int(np.argmin(hist["val_mae"]))
    macros = "\n".join(
        [
            "% Gerado por scripts/generate_final_outputs.py. Nao editar a mao.",
            f"\\newcommand{{\\maeFinal}}{{{br(met['mae'], 3)}}}",
            f"\\newcommand{{\\rmseFinal}}{{{br(met['rmse'], 3)}}}",
            f"\\newcommand{{\\deltaFinal}}{{{br(met['delta_1_25'], 3)}}}",
            f"\\newcommand{{\\melhorEpoca}}{{{int(hist['epoca'][melhor])}}}",
            f"\\newcommand{{\\melhorMAE}}{{{br(hist['val_mae'][melhor], 3)}}}",
            f"\\newcommand{{\\nEpocas}}{{{len(hist['epoca'])}}}",
            f"\\newcommand{{\\erroMediano}}{{{br(erro_mediano, 3)}}}",
            f"\\newcommand{{\\piorImagem}}{{{int(idx[pior])}}}",
            f"\\newcommand{{\\piorMAE}}{{{br(float(maes[pior]), 3)}}}",
            "",
        ]
    )
    (ROOT / "relatorio" / "dados.tex").write_text(macros, encoding="utf-8")

if __name__ == "__main__":
    main()
