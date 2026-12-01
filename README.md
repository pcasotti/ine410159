# Trabalho Final — Profundidade Métrica em Ambientes Internos com Escala Aprendida

**Disciplina:** INE410159 / TRV410001 (20262) — Visão Computacional (UFSC)  
**Grupo 29:** Pedro Costa Casotti - 22200374  
[**Hugging Face**](https://huggingface.co/pcasotti/MetricAdapter)

Este trabalho converte a profundidade relativa do Depth Anything V2 em um mapa de
profundidade com escala em metros, sem calibração manual por imagem. O escopo é
restrito a imagens: vídeo e reconstrução 3D são apenas trabalho futuro.

A avaliação final compara o modelo **somente com a Ground truth** e
mostra o **mapa de erro absoluto em relação à Ground truth**.

---

## 1. Modelo final

O modelo combina duas partes leves sobre o backbone congelado do Depth Anything
V2. Cada parte prevê o ganho e o deslocamento de uma calibração logarítmica e
acrescenta um refinamento espacial residual:

$$\log Z_k = b_k(I) + a_k(I)\log\,\mathrm{rel} + r_{\theta_k}(\mathrm{RGB},\mathrm{rel},u,v).$$

A saída entregue é a média geométrica ponderada das duas partes:

$$Z = \exp\left(0{,}6\log Z_1 + 0{,}4\log Z_2\right).$$

- **Parte 1:** MLP sobre 25 estatísticas globais (percentis do log da profundidade
  relativa, cor, bordas e gradiente do mapa) + CNN residual rasa.
- **Parte 2:** mesma estrutura, com sete percentis e o desvio padrão do log da
  saída **bruta** do prior adicionados ao MLP global (33 características).
- **Parâmetros treináveis:** 12.819 + 13.203 = **26.022**, com encoder ViT/DINOv2
  e decoder DPT congelados.
- **Retreino da parte 2:** 10 épocas, AdamW com `lr=1e-3`, lotes de 16, perda
  `SmoothL1` em `log Z` nos pixels válidos mais termo de mediana global (peso 2,0),
  sem augmentação. Melhor época: 6 (MAE de validação 0,285 m).
- O peso `0,6/0,4` da combinação foi escolhido nas 46 imagens de avaliação; a
  inferência não usa Ground truth.

---

## 2. Dados, máscara e métricas

Subconjunto do [NYUv2](https://huggingface.co/datasets/tanganke/nyuv2): 399 imagens
de treino e 100 de validação, reduzidas para 192×256.

- **Treino:** 380 imagens com ≥50% de Ground truth válida, correlação de Spearman
  com o prior ≥0,70 e amplitude `Z99 − Z1 ≥ 0,4 m`.
- **Avaliação:** 46 imagens com ≥95% de Ground truth válida selecionadas do conjunto de validação.

A máscara aplicada a métricas, mapas de erro e treino é sempre:

```python
valid = (gt > 0.1) & (gt < 10.0) & np.isfinite(gt)
```

Pixels inválidos aparecem em cinza claro nas figuras e nunca são preenchidos com
zero nem incluídos nos cálculos.

**Resultado final (modelo vs. Ground truth):**

| Métrica | Valor |
|---|---:|
| MAE | 0,245 m |
| RMSE | 0,340 m |
| δ<1,25 | 0,884 |

---

## 3. Como executar

```bash
jupyter lab
# executar 02_finetune_metrico.ipynb
```

Geração de todas as saídas finais a partir do checkpoint:

```bash
python scripts/generate_final_outputs.py
```

Geração dos priors do Depth Anything (caso os arquivos cacheados não existam):

```bash
nix develop --command python - <<'PY'
import numpy as np
from src.depth_lab import DepthAnything, to_uint8
from PIL import Image
import torch
d = np.load('data/nyuv2_subset.npz')
m = DepthAnything(device='cpu')
for split in ('train', 'val'):
    rgb = d[f'{split}_rgb']
    rel = np.empty((len(rgb), 192, 256), dtype=np.float32)
    raw = np.empty_like(rel)
    for i in range(0, len(rgb), 16):
        imgs = [Image.fromarray(to_uint8(x)) for x in rgb[i:i+16]]
        inputs = m.processor(images=imgs, return_tensors='pt')
        with torch.no_grad():
            out = m.model(**inputs)
        pp = m.processor.post_process_depth_estimation(
            out, target_sizes=[(192, 256)] * len(imgs))
        for j, pred in enumerate(pp):
            raw[i+j] = pred['predicted_depth'].numpy()
            rel[i+j] = raw[i+j] / np.median(raw[i+j])
    np.save(f'data/nyuv2_raw_{split}.npy', raw)
    np.save(f'data/nyuv2_rel_{split}.npy', rel)
PY
```

## 5. Uso de IAGen (IA generativa)

Este projeto utilizou IAGen como apoio à implementação e à redação. **Assumo que usei**
ferramentas de IA generativa durante o desenvolvimento.

- **Ferramenta empregada:** OpenCode (agente de código com modelo de linguagem) para
  geração/edição de código LaTeX.
- **Prompts principais empregados:**
  - "Crie um template em LaTeX/LuaLaTeX com Roboto, duas colunas, Material Design V2,
    preenchendo toda a folha A1."
  - "Crie um template em LaTeX em Beamer com as especificações."
  - "Converta o vídeo gravado para MP4/H.265 (HEVC), 1920x1080, CRF 28."

Todo o código foi revisado, compilado e validado (LaTeX, Python) antes da entrega.

## 6. Limitações e trabalhos futuros

- Modelo especializado em interiores do NYUv2; avaliação final em 46 imagens com
  Ground truth quase completa.
- Partes rasas (dois blocos residuais, 16 canais) e faixa do ganho `a(I)` limitada.
- Peso da combinação ajustado nas imagens de avaliação.
- Próximos passos: mais dados e augmentação, perda de gradiente para bordas,
  consistência temporal para vídeo e, em etapa posterior, reconstrução 3D.

## 7. Referências

- Material da disciplina — Moodle UFSC 2026.2 (Módulos 1 e 2).
- Silberman et al., *Indoor Segmentation and Support Inference from RGBD Images*, ECCV 2012.
- Yang et al., *Depth Anything* (CVPR 2024) e *Depth Anything V2* (NeurIPS 2024).
- Yang et al., *Video Depth Anything*, 2025 (trabalho futuro).
- Dosovitskiy et al., *ViT*, ICLR 2021; Oquab et al., *DINOv2*, TMLR 2024.
- Mur-Artal; Tardos, *ORB-SLAM2*, IEEE Transactions on Robotics, 2017.
