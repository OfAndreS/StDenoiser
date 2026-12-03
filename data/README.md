# Projeto A3 — Audio Denoiser (CETUC)

Implementação de um modelo U-Net 2D no domínio STFT (`STFTUNetDenoiser`) para redução de ruído em fala em português (dataset CETUC), preparado tanto para execução **local** quanto para **Slurm / NPAD (UFRN)**.

## Estrutura

- `a3_denoiser.ipynb`: Notebook interativo para uso local (EDA, treino, avaliação e reprodução de áudios).
- `src/`: Módulos do pipeline (`extract.py`, `noise.py`, `dataset.py`, `model.py`, `losses.py`, `metrics.py`, `plots.py`) + ponto de entrada CLI (`train.py` e `__main__.py`).
- `run_gpu.sh`: Script Slurm para treino + avaliação na partição `gpu-4-a100` do NPAD.
- `eval_gpu.sh`: Script Slurm rápido (~4–6 min em GPU) apenas para reavaliar um `best_model.pth` já salvo (`--eval-only --eval-batch-size 1`).
- `GUIA_DEMO_STREAMLIT.md`: Guia de exportação para apresentação e recomendações para a demo ao vivo em Streamlit.
- `results/` e `erros/`: Diretórios de logs (`r<jobid>.out` e `e<jobid>.err`) exigidos pelo Slurm.

---

## 1. Execução Local

### Via Notebook
Abra `a3_denoiser.ipynb` com seu ambiente PyTorch.
> **Dica (GPU com 8 GB de VRAM, ex. RTX 4060):** caso ocorra `OutOfMemoryError` com `BATCH_SIZE = 32`, reduza para `BATCH_SIZE = 16` (ou `8`).

### Via Script CLI
```bash
# Validação rápida (modo sample)
python -m src --data-mode sample --batch-size 16 --epochs 8

# Treino com acumulação de gradientes (simula batch=32 usando menos VRAM)
python -m src --data-mode sample --batch-size 8 --grad-accum-steps 4

# Ver todas as opções disponíveis
python -m src --help
```

---

## 2. Execução no NPAD (UFRN) via Slurm

Todos os comandos de envio (`upload`) e recebimento (`download`) abaixo devem ser executados **dentro de `Project_A3/`** na sua máquina local.

1. **Enviar o projeto completo** (primeira vez ou quando houver dados novos — ignora caches pesados, extrações e saídas):
   ```bash
   rsync -avhP --exclude='.git/' --exclude='data/cetuc/.git/' --exclude='data/cetuc_sample/' --exclude='data/cetuc_medium/' --exclude='data/cetuc_full/' --exclude='data/cifar-10*' --exclude='output/' --exclude='results/' --exclude='erros/' --exclude='__pycache__/' ./ super-pc:~/Sync/Project_A3/
   ```
   **Ou enviar apenas código, scripts e documentação** (atualização rápida sem re-escanear `data/`):
   ```bash
   rsync -avhP --exclude='__pycache__/' src/ super-pc:~/Sync/Project_A3/src/
   rsync -avhP run_gpu.sh eval_gpu.sh README.md GUIA_DEMO_STREAMLIT.md super-pc:~/Sync/Project_A3/
   ```
2. No NPAD (`ssh super-pc`), entre na pasta do projeto e ative seu ambiente Conda:
   ```bash
   cd ~/Sync/Project_A3
   conda activate PyTorch
   ```
   *(Se o ambiente ainda não tiver `matplotlib`, `tqdm`, `pystoi` ou `pesq`, instale no nó de login com `pip install matplotlib tqdm pystoi pesq`. Por padrão os scripts usam `CONDA_ENV=PyTorch`.)*
3. Faça um teste rápido no modo `sample` antes de rodar um treino maior:
   ```bash
   DATA_MODE=sample EPOCHS=3 sbatch --export=ALL run_gpu.sh
   ```
4. Submeta o treino padrão (`medium`: todos os 101 locutores, 200 amostras cada, 20 épocas na A100):
   ```bash
   sbatch run_gpu.sh
   ```
   *(Para usar todos os 1.000 áudios por locutor: `DATA_MODE=full EPOCHS=15 sbatch --export=ALL run_gpu.sh`. Para outro ambiente Conda: `CONDA_ENV=DeepPyTorch sbatch --export=ALL run_gpu.sh`. Para apenas reavaliar um checkpoint já treinado sem retreinar: `sbatch eval_gpu.sh` — se `gpu-4-a100` estiver ocupada, use outra fila GPU como `sbatch --partition=gpu-8-v100 eval_gpu.sh`.)*
5. Acompanhe o andamento:
   ```bash
   squeue -u $USER
   tail -f results/r<JOB_ID>.out
   ```

---

## 3. Baixar os resultados após a execução

Na sua **máquina local**, estando **dentro de `Project_A3/`**:

- **Baixar todas as saídas** (todos os modos em `output/`):
  ```bash
  rsync -avhP super-pc:~/Sync/Project_A3/output/ ./output/
  ```
- **Baixar tudo do modo `medium`** (pesos `best_model.pth`, métricas com `STOI`/`PESQ`, gráficos `00`–`07` e áudios `.wav`):
  ```bash
  mkdir -p ./output/medium && rsync -avhP super-pc:~/Sync/Project_A3/output/medium/ ./output/medium/
  ```
- **Baixar apenas métricas, figuras (`00`–`07`) e áudios do `medium` (sem rebaixar `best_model.pth`)** — ideal após reexecutar `eval_gpu.sh`:
  ```bash
  mkdir -p ./output/medium && rsync -avhP --exclude='best_model.pth' super-pc:~/Sync/Project_A3/output/medium/ ./output/medium/
  ```
- **Baixar apenas os pesos do treino `medium`** (ou `full`):
  ```bash
  mkdir -p ./output/medium && rsync -avhP super-pc:~/Sync/Project_A3/output/medium/best_model.pth ./output/medium/
  ```
- **Baixar também os logs do Slurm** (`results/` e `erros/`):
  ```bash
  rsync -avhP super-pc:~/Sync/Project_A3/results/ ./results/
  rsync -avhP super-pc:~/Sync/Project_A3/erros/ ./erros/
  ```

> Para exportar apenas os arquivos da apresentação (figuras, áudios, métricas e pacote da demo em Streamlit) para outra pasta, veja [GUIA_DEMO_STREAMLIT.md](GUIA_DEMO_STREAMLIT.md).

## Saídas geradas

Em `output/<data_mode>/`:
- `best_model.pth`: Pesos do melhor modelo segundo SI-SDR de validação (compatível com o notebook local).
- `run_config.json`: Hiperparâmetros e metadados da execução (incluindo `SLURM_JOB_ID`).
- `history.csv`, `test_summary.json`, `snr_sweep.csv`, `test_per_sample.csv`: Métricas de treino e teste.
- `figures/`: Gráficos `00_architecture_diagram.png`, `01_eda_overview.png` até `07_sisdr_scatter.png`.
- `audio_samples/`: Arquivos `.wav` (`clean`, `noisy`, `denoised`) para inspeção auditiva após o job terminar.

---

## 4. Resultados Obtidos (`medium` — Treino A100 / Avaliação V100)

Configuração: 101 locutores disjuntos (`81 train / 10 dev / 10 test`, 200 amostras por locutor = 20.200 áudios a 16 kHz), `STFTUNetDenoiser` (7.762.465 parâmetros), 20 épocas (`batch_size=32`, `lr=1e-3`, SNR de treino 0–20 dB) na NVIDIA A100 80 GB e avaliação em áudios completos com `eval_batch_size=1` (incluindo métricas perceptuais `STOI` e `PESQ` com amostragem uniforme em todos os 10 locutores de teste).

### Resumo Geral no Conjunto de Teste (`n = 2.000`; `STOI`/`PESQ` em `n = 240` balanceado)

| Métrica | Ruidoso (Antes) | Denoised (Depois) | Ganho (Δ) |
| :--- | :---: | :---: | :---: |
| **SI-SDR (dB)** ↑ | 9,94 | **20,09** | **+10,16 dB** |
| **SNR (dB)** ↑ | 9,97 | **19,48** | **+9,51 dB** |
| **LSD (dB)** ↓ | 1,80 | **0,72** | **-1,08 dB** |
| **STOI (0–1)** ↑ | 0,825 | **0,885** | **+0,060** |
| **PESQ (-0,5 a 4,5)** ↑ | 1,90 | **3,23** | **+1,34** |

*(Validação na época 20: `val SI-SDR = 20,75 dB`, `Δ = +10,64 dB`. No conjunto de teste, **2.000/2.000 amostras (100,0%)** apresentaram melhoria de SI-SDR.)*

### Varredura por SNR Fixo (`test`)

| SNR de Entrada | SI-SDR (dB) ↑ | LSD (dB) ↓ | STOI ↑ | PESQ ↑ |
| :---: | :---: | :---: | :---: | :---: |
| **0 dB** | -0,03 → **14,38** (+14,42) | 2,49 → **0,88** | 0,715 → **0,819** (+0,103) | 1,63 → **2,45** (+0,82) |
| **5 dB** | 4,97 → **17,22** (+12,25) | 2,12 → **0,79** | 0,787 → **0,865** (+0,079) | 1,83 → **2,89** (+1,06) |
| **10 dB** | 9,97 → **20,06** (+10,09) | 1,78 → **0,71** | 0,846 → **0,899** (+0,054) | 2,01 → **3,33** (+1,31) |
| **15 dB** | 14,97 → **22,99** (+8,02) | 1,46 → **0,64** | 0,891 → **0,923** (+0,032) | 2,25 → **3,72** (+1,47) |

### Desempenho por Tipo de Ruído e Gênero (`test`)

| Grupo | Amostras | ΔSI-SDR (dB) | ΔSNR (dB) | ΔLSD (dB) | STOI (Antes → Depois) | PESQ (Antes → Depois) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`brown`** | 474 | +15,13 | +12,99 | -0,05 | 0,977 → **0,979** | 4,17 → **4,37** (+0,20) |
| **`hum`** | 528 | +9,51 | +9,50 | -1,22 | 0,846 → **0,900** | 1,50 → **3,29** (+1,80) |
| **`white`** | 520 | +9,04 | +9,10 | -1,73 | 0,750 → **0,831** | 1,22 → **2,86** (+1,64) |
| **`pink`** | 478 | +7,16 | +6,52 | -1,25 | 0,777 → **0,862** | 1,32 → **2,76** (+1,44) |
| **Feminino (F)** | 1.000 | +11,00 | +10,43 | -1,06 | 0,837 → **0,885** | 1,98 → **3,37** (+1,39) |
| **Masculino (M)** | 1.000 | +9,32 | +8,59 | -1,10 | 0,813 → **0,884** | 1,82 → **3,10** (+1,28) |
