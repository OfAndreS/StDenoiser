# Guia de Exportação e Execução ao Vivo (Streamlit) — Projeto A3

Este guia reúne a estrutura recomendada para exportar os artefatos da apresentação e as orientações práticas para executar o modelo `STFTUNetDenoiser` ao vivo via **Streamlit** durante a apresentação.

---

## 1. Estrutura Recomendada para Exportação

Para preparar os slides e levar a demonstração sem carregar os ~15 GB do dataset (`data/`) nem logs antigos do Slurm, exporte apenas os artefatos essenciais (~35 MB no total com o modelo, ou ~5 MB sem o modelo):

```text
apresentacao_a3/
├── GUIA_DEMO_STREAMLIT.md   # Este guia
├── figuras/                 # output/medium/figures/*.png (00 a 07)
├── audios/                  # output/medium/audio_samples/*.wav (clean, noisy, denoised)
├── metricas/                # test_summary.json, snr_sweep.csv, history.csv, run_config.json
└── demo_streamlit/          # (Opcional, para levar a demo para outro computador)
    ├── best_model.pth       # output/medium/best_model.pth (~30 MB)
    ├── src/                 # model.py, noise.py, metrics.py, plots.py, dataset.py, losses.py
    └── amostras_teste/      # 3 a 5 arquivos .wav limpos do split test (para demo garantida)
```

### Comando rápido de exportação (executado dentro de `Project_A3/`)

```bash
DEST="../apresentacao_a3"
mkdir -p "$DEST"/{figuras,audios,metricas,demo_streamlit/src,demo_streamlit/amostras_teste}

cp GUIA_DEMO_STREAMLIT.md "$DEST/"
cp output/medium/figures/*.png "$DEST/figuras/"
cp output/medium/audio_samples/*.wav "$DEST/audios/"
cp output/medium/{test_summary.json,snr_sweep.csv,history.csv,run_config.json} "$DEST/metricas/"

# Pacote portátil para a demo ao vivo (opcional)
cp output/medium/best_model.pth "$DEST/demo_streamlit/"
cp src/{__init__.py,model.py,noise.py,losses.py,metrics.py,plots.py,dataset.py} "$DEST/demo_streamlit/src/"
cp output/medium/audio_samples/sample_*_clean.wav "$DEST/demo_streamlit/amostras_teste/"
```

---

## 2. Viabilidade da Execução ao Vivo (sem GPU)

A execução ao vivo no Streamlit funciona perfeitamente em um notebook comum, **apenas em CPU**:

- **Tamanho do modelo:** `best_model.pth` tem **~30 MB** (7,76M parâmetros) e carrega na RAM em `< 0,2 s`.
- **Latência de inferência:** para 1 áudio de 3–5 segundos (16 kHz), a inferência em CPU leva em torno de **0,3 s a 0,8 s** (e `< 0,05 s` em GPU).

### Dependências na máquina da apresentação

Pode usar a versão **CPU-only** do PyTorch (muito mais leve e rápida de instalar):

```bash
pip install streamlit numpy matplotlib scipy
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

*(Opcional, se quiser exibir STOI e PESQ ao vivo na interface: `pip install pystoi pesq`.)*

---

## 3. Roteiro Recomendado para a Interface Streamlit

### Aba 1 — Demo Controlada *(carro-chefe da apresentação)*
1. **Fonte do áudio limpo:**
   - Selecionar uma amostra limpa do conjunto `test` do CETUC (garantia de 100% de funcionamento); **ou**
   - Gravar 3–5 segundos de voz na hora usando `st.audio_input("Gravar áudio")`.
2. **Controles interativos ao vivo:**
   - Seletor de tipo de ruído: `white`, `pink`, `brown`, `hum`;
   - Slider de **SNR de entrada**: `0 dB` a `20 dB` (padrão `5 dB`, onde a melhoria auditiva é imediata).
3. **Saídas exibidas em tempo real:**
   - 3 players de áudio (`Limpo`, `Ruidoso`, `Denoised`);
   - Cards com métricas antes vs. depois (`SI-SDR`, `SNR`, `LSD` e ganho `Δ`);
   - Gráfico com waveforms, espectrogramas e a **máscara IRM predita pela U-Net**.

### Aba 2 — Áudio Real / Upload Direto *(teste exploratório)*
- Permite enviar qualquer arquivo `.wav` já ruidoso ou gravar o som ambiente da sala diretamente e aplicar a filtragem sem injetar ruído sintético.
- **Como apresentar esse modo:** o modelo foi treinado com 4 tipos de ruído estacionário/colorido sintético (`white`, `pink`, `brown`, `hum`). Ruídos reais complexos (conversas simultâneas, palmas, eco/reverberação da sala) estão *fora da distribuição de treino* (*out-of-distribution*). Usar a Aba 2 para ilustrar essa fronteira é uma excelente ponte para o slide de **Limitações e Trabalhos Futuros** (ex.: treinar com ruídos ambientais reais como DNS/MUSAN e adicionar correção de fase via máscara complexa).

---

## 4. Cuidados Técnicos Essenciais no Código do App

1. **Cache do modelo (`@st.cache_resource`):**
   - Carregar `STFTUNetDenoiser` + `best_model.pth` dentro de uma função decorada com `@st.cache_resource` para evitar recarregar os pesos a cada interação com sliders/botões.
2. **Modo de inferência seguro:**
   - Sempre manter `model.eval()` e executar dentro de `with torch.no_grad():`.
   - Processar 1 áudio por vez (`batch_size = 1`) — nunca concatenar áudios de tamanhos diferentes com *zero-padding* no mesmo batch (por causa do `GroupNorm`).
3. **Pré-processamento de áudios externos (microfone / upload):**
   - O modelo exige **mono, 16 kHz, float32 normalizado em `[-1, 1]`**.
   - Navegadores (`st.audio_input`) e gravadores costumam capturar em **44,1 kHz ou 48 kHz** (às vezes estéreo). Converter para mono (média dos canais) e reamostrar para `16000 Hz` usando `scipy.signal.resample_poly` antes de passar ao modelo.
   - Limitar a duração máxima aceita na demo (ex.: 10–15 s) para garantir resposta rápida na CPU.

---

## 5. Checklist Pré-Apresentação e Plano B

- [ ] **Antes de começar a falar:** iniciar o Streamlit (`streamlit run app.py`) e rodar 1 inferência de teste para deixar o modelo aquecido em memória (cache carregado).
- [ ] **Testar o som na sala:** confirmar se o cabo HDMI/caixa de som do projetor está reproduzindo áudio do navegador em volume adequado.
- [ ] **Testar o microfone (se for usar `st.audio_input`):** conceder permissão de microfone ao navegador em `localhost` antes da apresentação.
- [ ] **Plano B nos slides:** manter os arquivos de `audios/` (`sample_0_clean.wav`, `sample_0_noisy.wav`, `sample_0_denoised.wav`) já embutidos nos slides — se houver qualquer problema com rede, microfone ou projetor, você demonstra a diferença auditiva sem depender do app ao vivo.
