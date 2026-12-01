{
  description = "Visao Computacional - profundidade, fine-tuning metrico e mapeamento 3D";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs = { self, nixpkgs, flake-utils }:
    flake-utils.lib.eachDefaultSystem (system:
      let
        pkgs = import nixpkgs {
          inherit system;
          config.allowUnfree = true;
        };

        # Ambiente Python completo: Jupyter + CV classica + Deep Learning.
        # torchWithoutCuda mantem o ambiente leve em maquinas sem GPU;
        # troque por `torch` se quiser usar CUDA (com driver CUDA disponivel).
        pythonEnv = pkgs.jupyter.withPackages (ps: with ps; [
          numpy
          scipy
          pandas
          matplotlib
          pillow
          opencv4
          scikit-image
          tqdm
          pyarrow

          torchWithoutCuda
          torchvision
          transformers
          huggingface-hub
          safetensors
          timm
          accelerate

          ipykernel
          ipywidgets
          jupyterlab
          notebook
          nbformat
          nbconvert
        ]);
      in
      {
        packages.default = pythonEnv;

        devShells.default = pkgs.mkShell {
          name = "visao-profundidade";

          packages = [
            pythonEnv
            pkgs.git
            # TeX Live com os pacotes usados no poster A1: tcolorbox/tikz
            # (cartoes e elementos graficos), fontspec (Roboto em LuaLaTeX),
            # xcolor, caption, microtype, booktabs e dependencias.
            (pkgs.texlive.combine {
              inherit (pkgs.texlive)
                scheme-basic tcolorbox pgf xcolor fontspec caption microtype
                enumitem booktabs environ trimspaces pdfcol listings tikzfill
                babel-portuges hyphen-portuguese
                beamer translator etoolbox;
            })
          ];

          shellHook = ''
            # Tudo fica dentro do projeto: nao suja $HOME e funciona em laboratorio.
            export JUPYTER_PATH="$PWD/.jupyter:$JUPYTER_PATH"
            export HF_HOME="$PWD/.cache/huggingface"
            export XDG_CACHE_HOME="$PWD/.cache"
            export MPLCONFIGDIR="$PWD/.cache/matplotlib"
            mkdir -p "$JUPYTER_PATH" "$HF_HOME" "$MPLCONFIGDIR" "$PWD/outputs"

            # Registra um kernel local (nao global) para o notebook abrir com Python correto.
            ${pythonEnv}/bin/python -m ipykernel install \
              --prefix "$PWD/.jupyter" \
              --name python3 \
              --display-name "Python 3 (Visao - Profundidade)" >/dev/null 2>&1 || true

            echo ""
            echo "=== Ambiente: Visao Computacional / Percepcao de Profundidade ==="
            echo "Python: $(${pythonEnv}/bin/python --version 2>&1)"
            echo "Jupyter: jupyter lab"
            echo "Cache HF: $HF_HOME"
            echo ""
          '';
        };
      });
}
