# 🎙️ Guia Didático Completo — Projeto A3: Audio Denoiser (CETUC)

> **Para quem é este guia?**  
> Este documento foi escrito como um material de estudo e preparação para apresentação. Ele explica **de ponta a ponta** o projeto **Audio Denoiser (CETUC)** — das características do dataset à arquitetura da rede neural, passando por uma explicação intuitiva e completa de todas as **métricas de avaliação de áudio** (`SNR`, `SI-SDR`, `LSD`, `STOI` e `PESQ`), pela interpretação dos resultados e por perguntas frequentes que costumam aparecer em apresentações.

---

## 📋 Cartão de Visita do Projeto (Resumo em 30 segundos)

| Aspecto | Detalhe |
| :--- | :--- |
| **Problema** | Remoção de ruído em áudio de fala em português brasileiro (*Speech Enhancement / Audio Denoising*) |
| **Dataset** | **CETUC** (16 kHz, mono, 16-bit) — **101 locutores disjuntos** (`81 treino / 10 validação / 10 teste`) |
| **Volume utilizado (`medium`)** | **20.200 áudios** (200 por locutor ≈ **29,5 horas** de fala limpa) |
| **Ruídos simulados** | 4 tipos sintéticos (`white`, `pink`, `brown`, `hum`) misturados *on-the-fly* entre **0 e 20 dB** de SNR |
| **Modelo** | `STFTUNetDenoiser` — **U-Net 2D** no domínio tempo-frequência (**7.762.465 parâmetros**, ~30 MB) |
| **Estratégia de filtragem** | Predição de uma **Máscara Suave (IRM)** sobre a magnitude da STFT, preservando a fase do sinal ruidoso |
| **Função de Perda** | Perda composta: **Waveform L1 + Multi-Resolution STFT + SI-SDR negativo** |
| **Treinamento** | 20 épocas na **NVIDIA A100 80 GB** (NPAD/UFRN), ~57 s/época (~19 min totais), com Mixed Precision (AMP) |
| **Resultado principal (`test`)** | **100% das 2.000 amostras melhoraram** • `SI-SDR`: **9,94 → 20,09 dB (+10,16 dB)** • `PESQ`: **1,90 → 3,23 (+1,34)** |

---

## 📑 Sumário

1. [O Problema e a Ideia Central](#1-o-problema-e-a-ideia-central)
2. [O Dataset (CETUC) e a Geração de Ruído](#2-o-dataset-cetuc-e-a-geração-de-ruído)
3. [A Arquitetura: `STFTUNetDenoiser` por Dentro](#3-a-arquitetura-stftunetdenoiser-por-dentro)
4. [Função de Perda e Estratégia de Treinamento](#4-função-de-perda-e-estratégia-de-treinamento)
5. [Guia Didático das 5 Métricas de Áudio](#5-guia-didático-das-5-métricas-de-áudio)
6. [Interpretando os Resultados do Projeto](#6-interpretando-os-resultados-do-projeto)
7. [Guia dos Gráficos Gerados (`00` a `07`)](#7-guia-dos-gráficos-gerados-00-a-07)
8. [Limitações Honestas e Trabalhos Futuros](#8-limitações-honestas-e-trabalhos-futuros)
9. [Roteiro Sugerido para Apresentação + Perguntas da Banca (FAQ)](#9-roteiro-sugerido-para-apresentação--perguntas-da-banca-faq)

---

## 1. O Problema e a Ideia Central

### O que queremos resolver?
Imagine uma gravação de voz feita em um ambiente com chiado de microfone, zumbido elétrico ou ruído de fundo. Matematicamente, o áudio capturado $y(t)$ é a soma de dois sinais:

$$y(t) = s(t) + n(t)$$

- $s(t)$: **fala limpa** (*clean speech*) — o que queremos recuperar;
- $n(t)$: **ruído** (*noise*) — o que queremos eliminar;
- $y(t)$: **áudio ruidoso** (*noisy speech*) — a única coisa que a rede neural recebe na entrada.

O objetivo do nosso modelo $f_\theta$ é produzir uma estimativa $\hat{s}(t) = f_\theta(y(t))$ que seja o mais fiel possível à fala original $s(t)$, **preservando a naturalidade e a inteligibilidade da voz**, sem criar artefatos metálicos ou "voz robótica".

O objetivo do nosso modelo f é produzir uma estimativa que seja o mais fiel possível à fala original. 

### Por que usar Espectrograma + U-Net 2D?
Quem já trabalhou com áudio sabe que, olhando apenas para a forma de onda 1D no tempo (*waveform*), fala e ruído se misturam completamente — parece apenas um rabisco denso.

Quando aplicamos a **STFT** (*Short-Time Fourier Transform*), transformamos o áudio em uma **imagem 2D** (tempo no eixo horizontal, frequência no eixo vertical, energia na cor):
- A **voz humana** aparece como **estruturas altamente organizadas**: linhas horizontais paralelas (os harmônicos e formantes das vogais) intercaladas com pausas e explosões curtas nas consoantes.
- O **ruído** aparece como uma **"névoa" ou padrão de fundo** (uniforme no ruído branco, concentrado em faixas fixas no zumbido elétrico, etc.).

Ao enxergar o problema como uma **segmentação/limpeza de imagem 2D**, podemos usar uma **U-Net 2D** — a mesma família de arquitetura consagrada em visão computacional — para aprender *quais pixels tempo-frequência pertencem à fala e quais pertencem ao ruído*.

### Visão Geral do Pipeline

```mermaid
flowchart LR
    A["Áudio Limpo<br/>CETUC (16 kHz)"] --> B["Injeção de Ruído<br/>On-the-fly (0–20 dB)"]
    B --> C["Áudio Ruidoso y(t)"]
    C --> D["STFT<br/>Magnitude |Y| + Fase φ"]
    D --> E["log(1 + |Y|)"]
    E --> F["U-Net 2D<br/>(7,76M params)"]
    F --> G["Máscara Suave IRM<br/>M ∈ [0, 1]"]
    G --> H["|Ŝ| = M ⊙ |Y|"]
    D -. "Fase original φ" .-> I["iSTFT"]
    H --> I
    I --> J["Áudio Limpo Estimado ŝ(t)"]
```

---

## 2. O Dataset (CETUC) e a Geração de Ruído

### 2.1. Características do CETUC
O projeto utiliza o corpus **CETUC** (*Centro de Estudos em Telecomunicações da PUC-Rio*), um dataset clássico de fala limpa em **português brasileiro**:

- **Taxa de amostragem:** `16.000 Hz` (16 kHz) — padrão da indústria para processamento de fala (*wideband speech*, cobrindo frequências de 0 a 8 kHz, onde está concentrada praticamente toda a energia e inteligibilidade da voz humana).
- **Formato:** WAV PCM 16-bit, **mono** (1 canal), normalizado para `float32` no intervalo $[-1, 1]$ em [`src/dataset.py`](src/dataset.py).
- **Total de locutores:** **101 locutores** (cada um com 1.000 frases gravadas no dataset completo, acompanhadas de transcrição `.txt`).
- **Metadados disponíveis:** o nome da pasta de cada locutor codifica o ID e o gênero (ex.: `IvoneAmitrano_F000` → Feminino; `DanielRibeiro_M002` → Masculino).

### 2.2. Divisão Rigorosa: Locutores Disjuntos (Zero Vazamento!)
Um erro muito comum em projetos de áudio é embaralhar todas as frases e dividir 80/10/10 aleatoriamente. Se o mesmo locutor aparece no treino e no teste, a rede pode "decorar o timbre daquela pessoa" em vez de aprender a limpar voz humana em geral (*speaker leakage*).

Neste projeto, os splits são **100% disjuntos por locutor** e **equilibrados por gênero**:

| Split | Locutores | Gênero (F / M) | Áudios (`medium`) | Duração Média (min–max) | Horas Totais |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`train`** | 81 | 41 F / 40 M | 16.200 | 5,28 s (2,22–16,38 s) | **23,74 h** |
| **`dev` (validação)** | 10 | 5 F / 5 M | 2.000 | 5,08 s (2,10–10,34 s) | **2,82 h** |
| **`test`** | 10 | 5 F / 5 M | 2.000 | 5,35 s (2,21–11,52 s) | **2,97 h** |
| **Total** | **101** | **51 F / 50 M** | **20.200** | **~5,27 s** | **29,53 h** |

> 💡 **Por que o modo `medium` (200 áudios/locutor)?**  
> O extrator ([`src/extract.py`](src/extract.py)) suporta 3 modos: `sample` (8 locutores, validação rápida local), `medium` (todos os **101 locutores**, 200 frases cada = 20.200 áudios) e `full` (101 locutores, 1.000 frases cada ≈ 101.000 áudios). O modo `medium` preserva **100% da diversidade de vozes** do corpus com tempo de treino viável (~19 min em A100).

### 2.3. Os 4 Tipos de Ruído Sintético
Como o CETUC contém apenas fala limpa, criamos os pares `(ruidoso, limpo)` sintetizando **4 tipos de ruído** ([`src/noise.py`](src/noise.py)) que cobrem perfis espectrais muito diferentes:

| Tipo | Assinatura Espectral | Como soa no ouvido? | Desafio para a U-Net |
| :--- | :--- | :--- | :--- |
| **`white`** *(Branco)* | Energia igual em todas as frequências ($1/f^0$) | Chiado de TV fora do ar / microfone barato | Polui fortemente as altas frequências (onde vivem consoantes como *s, f, t, ch*). |
| **`pink`** *(Rosa)* | Potência cai com $1/f$ (-3 dB/oitava) | Cachoeira distante / vento constante / ambiente fechado | **Mais difícil!** O espectro $1/f$ é muito parecido com a envoltória média da fala humana → forte sobreposição. |
| **`brown`** *(Marrom)* | Potência cai rápido com $1/f^2$ (-6 dB/oitava) | Trovão distante / motor grave / ruído de cabine | Energia concentrada nos graves; menos sobreposição com os formantes médios/agudos da fala. |
| **`hum`** *(Zumbido)* | Senoides em **60 Hz, 120 Hz e 180 Hz** + leve fundo branco | Interferência da rede elétrica (cabo mal aterrado) | Energia muito concentrada em linhas horizontais bem definidas no espectrograma. |

### 2.4. Mistura Controlada *On-the-Fly* (Data Augmentation Infinito)
Em vez de salvar versões ruidosas fixas em disco, o `CetucDenoiserDataset` ([`src/dataset.py`](src/dataset.py)) mistura o ruído **em tempo real** ao carregar cada áudio:

1. **Durante o treino (`split="train"`):**
   - Recorta uma janela aleatória de **2,0 segundos** (32.000 amostras) do áudio.
   - Sorteia um dos 4 tipos de ruído com igual probabilidade.
   - Sorteia uma **SNR de entrada** uniforme entre **0 dB** (ruído tão alto quanto a voz!) e **20 dB** (ruído bem suave).
   - Escala o ruído exatamente para atingir a SNR sorteada e aplica proteção contra *clipping* (`max_peak = 0.99`), escalando `noisy` e `clean` pelo **mesmo fator** para não distorcer o alvo.
   - **Resultado:** a cada época, o modelo vê combinações inéditas de trecho + ruído + intensidade → excelente regularização contra *overfitting*!

2. **Durante validação (`dev`) e teste (`test`):**
   - Usa um gerador aleatório determinístico por amostra (`seed + idx`). Assim, o conjunto de validação e o de teste são **100% reprodutíveis** entre experimentos.
   - **Diferença crucial no `test`:** o conjunto de teste é avaliado em **áudios completos** (`segment_seconds=None`, de 2 s até 11,5 s), e não em recortes fixos de 2 s!

---

## 3. A Arquitetura: `STFTUNetDenoiser` por Dentro

O modelo implementado em [`src/model.py`](src/model.py) é um `STFTUNetDenoiser` com **7.762.465 parâmetros treináveis** (~30 MB em disco). Vamos acompanhar um áudio de 2 segundos (`32.000` amostras) atravessando cada etapa:

### Etapa 1 — Transformada Tempo-Frequência (STFT)
- Parâmetros: `n_fft = 512`, `win_length = 512` (32 ms a 16 kHz), `hop_length = 128` (8 ms → 75% de sobreposição), janela de Hann.
- Saída complexa: $Y \in \mathbb{C}^{257 \times 251}$ (`257` faixas de frequência de 0 a 8 kHz com resolução de ~31,25 Hz; `251` quadros temporais).
- Separamos $Y$ em dois componentes:
  - **Magnitude:** $|Y|$ (quanta energia há em cada frequência e instante);
  - **Fase unitária:** $e^{j\phi_Y} = \frac{Y}{\max(|Y|, 10^{-8})}$ (guardada intacta para a reconstrução).

### Etapa 2 — Compressão Logarítmica (`log1p`)
Em vez de alimentar a magnitude bruta na rede neural, calculamos:

$$X_{\text{in}} = \log(1 + |Y|)$$

**Por quê?** A energia da fala varia em várias ordens de grandeza: vogais têm picos enormes, enquanto consoantes fracas (como *f*, *s*, *p*) têm energia bem pequena. O logaritmo comprime essa faixa dinâmica (de forma parecida com o ouvido humano, que percebe volume em decibéis) e o `+ 1` evita $\log(0) = -\infty$.

### Etapa 3 — U-Net 2D (Encoder → Bottleneck → Decoder)
Para que as reduções de resolução por $2$ não gerem erro de tamanho em áudios de duração arbitrária, a rede aplica um **padding refletivo dinâmico** até a próxima múltipla de $2^4 = 16$ (e recorta de volta ao tamanho original na saída).

- **Encoder (4 níveis):** cada nível possui um `_ConvBlock` (duas `Conv2d 3×3` + `GroupNorm(8)` + `SiLU`) seguido de `MaxPool2d(2×2)`.
  - Canais: `1 → 32 → 64 → 128 → 256`
- **Bottleneck:** `_ConvBlock` com **512 canais** — captura o contexto global de longo alcance no tempo e em todas as frequências.
- **Decoder (4 níveis):** `ConvTranspose2d(2×2)` (upsampling) + concatenação com a **Skip Connection** correspondente do encoder + `_ConvBlock`.
  - Canais: `512 → 256 → 128 → 64 → 32`
- **Cabeça de saída (`mask_head`):** `Conv2d(32 → 1, kernel=1)` + `Sigmoid` → produz a máscara $M \in [0, 1]^{257 \times T}$.

#### Por que essas escolhas de projeto?
- **Por que `Skip Connections`?** Sem elas, o downsampling apagaria os detalhes finos dos harmônicos da voz, deixando o áudio abafado. As skip connections transportam a textura fina diretamente do encoder para o decoder.
- **Por que `GroupNorm` em vez de `BatchNorm`?** Em áudio, frequentemente avaliamos 1 áudio por vez (`batch_size=1`) ou usamos batches pequenos por causa da VRAM. O `GroupNorm` normaliza grupos de canais dentro de cada amostra individual, sendo **independente do tamanho do batch**.
- **Por que `SiLU` (Swish)?** É uma ativação suave (diferenciável em zero) que costuma convergir melhor e preservar gradientes mais limpos em tarefas generativas/de regressão contínua como áudio.

### Etapa 4 — Máscara Suave (IRM) e Reconstrução via iSTFT
Em vez de obrigar a U-Net a "inventar" o espectrograma limpo do zero (o que é muito mais difícil), ela prevê uma **Máscara de Razão Ideal** (*Ideal Ratio Mask — IRM*) com valores entre 0 e 1:

$$|\hat{S}(f, t)| = M(f, t) \cdot |Y(f, t)|$$

- Onde só existe ruído, a rede aprende a colocar $M(f, t) \approx 0$ (atenua/apaga).
- Onde domina a fala limpa, a rede aprende a colocar $M(f, t) \approx 1$ (deixa passar intacto).
- Onde fala e ruído se sobrepõem, $M(f, t) \in (0, 1)$ reduz proporcionalmente a energia.

> 🎯 **Analogia para a apresentação:**  
> *"Pense na máscara IRM como um equalizador inteligente de 257 bandas que se ajusta sozinho 125 vezes por segundo: onde há voz ele abre o volume, onde há só ruído ele fecha."*

Por fim, recombinamos a magnitude limpa estimada com a **fase original do sinal ruidoso** e aplicamos a **iSTFT** (*Inverse STFT*) para voltar à forma de onda:

$$\hat{s}(t) = \text{iSTFT}\left(|\hat{S}| \cdot e^{j\phi_Y}\right)$$

> **Por que reaproveitar a fase do sinal ruidoso?** O ouvido humano é muito mais sensível a erros de magnitude do que a pequenos erros de fase em SNRs moderadas/altas, e estimar fase diretamente é notoriamente difícil (a fase varia caoticamente de $-\pi$ a $+\pi$). É um compromisso clássico que torna o modelo leve e estável — mas também define uma limitação natural em SNRs muito baixas (discutida na Seção 8).

---

## 4. Função de Perda e Estratégia de Treinamento

### 4.1. Por que uma Função de Perda Composta?
Em Audio Denoising, usar apenas erro L1 ou MSE na forma de onda costuma gerar áudios "abafados" (o modelo prefere suavizar tudo na dúvida). Usar apenas erro no espectrograma pode ignorar a coerência temporal. Por isso, o projeto usa uma **loss híbrida de 3 termos** ([`src/losses.py`](src/losses.py)):

$$\mathcal{L}(\hat{s}, s) = \underbrace{10{,}0 \cdot \mathcal{L}_{\text{Wav-L1}}}_{\text{Domínio do tempo}} + \underbrace{1{,}0 \cdot \mathcal{L}_{\text{MR-STFT}}}_{\text{Multi-resolução espectral}} + \underbrace{0{,}05 \cdot (-\text{SI-SDR})}_{\text{Métrica direta de separação}}$$

1. **Waveform L1 (`peso = 10,0`):** mede $\frac{1}{T}\sum_t |\hat{s}_t - s_t|$. Garante alinhamento temporal fino e evita distorções abruptas na forma de onda.
2. **Multi-Resolution STFT Loss (`peso = 1,0`):** calcula erro espectral (*Spectral Convergence* + *Log-Magnitude L1*) em **três resoluções simultâneas**:
   - Janela curta (`n_fft=256`, 16 ms): excelente resolução **temporal** → protege ataques rápidos de consoantes (*p, t, k, s*).
   - Janela média (`n_fft=512`, 32 ms): equilíbrio tempo-frequência (mesma escala da U-Net).
   - Janela longa (`n_fft=1024`, 64 ms): excelente resolução **em frequência** → protege os harmônicos finos das vogais.
3. **SI-SDR Negativo (`peso = 0,05`):** como queremos **maximizar** o SI-SDR (quanto maior em dB, melhor), somamos $-\text{SI-SDR}$ na função de custo que será minimizada.

> ⚠️ **Curiosidade importante para não ser pego de surpresa nos gráficos!**  
> Nos gráficos de treinamento (`02_training_curves.png`), a **Loss Total fica negativa** (cai de `0,039` na época 1 para `-0,266` na época 20). **Isso NÃO é um bug!** Como o SI-SDR chega a ~20 dB, o termo $0{,}05 \times (-20) \approx -1{,}0$ supera a soma dos dois termos positivos (`10 × 0,0043 + 0,73 ≈ +0,77`), deixando a loss total negativa. Quanto **mais negativa**, melhor!

### 4.2. Receita de Treinamento
O treino oficial (`medium`) rodou no supercomputador **NPAD (UFRN)** via Slurm ([`run_gpu.sh`](run_gpu.sh)):

| Hiperparâmetro | Valor | Justificativa |
| :--- | :--- | :--- |
| **Hardware (Treino)** | 1× NVIDIA **A100-SXM4-80GB** | ~57 segundos por época (**~19 minutos** no total para 20 épocas) |
| **Otimizador** | `AdamW` (`lr=1e-3`, `weight_decay=1e-4`) | Convergência rápida com regularização L2 desacoplada |
| **Scheduler** | `CosineAnnealingLR` (`1e-3 → 1e-5`) | Reduz o passo suavemente nas épocas finais para refinar os pesos |
| **Batch Size** | `32` (janelas de 2,0 s) | Bom equilíbrio entre estabilidade de gradiente e uso de GPU |
| **Precisão Mista (AMP)** | Ativada (`float16` nas convs, `float32` na STFT/iSTFT/Loss) | Acelera o treino sem perder precisão numérica nas transformadas de Fourier |
| **Gradient Clipping** | `max_norm = 5.0` | Evita explosão de gradientes em exemplos com ruído extremo (0 dB) |
| **Checkpoint (`best_model.pth`)** | Melhor `val_sisdr_out` | Seleciona o modelo com melhor desempenho em locutores nunca vistos |

### 4.3. Uma Lição Real de Engenharia: o Problema do `GroupNorm` com Zero-Padding
Um detalhe técnico super interessante que aconteceu durante o desenvolvimento deste projeto (e que mostra maturidade técnica se você mencionar!):

- Na primeira avaliação do conjunto de teste (`job 2310215`), os áudios de teste (que têm durações variáveis de 2 s a 11,5 s) foram agrupados em batches com **zero-padding** até o áudio mais longo do batch.
- Resultado: mesmo com `val SI-SDR = 20,75 dB`, o teste caiu inesperadamente para **14,59 dB**!
- **Por quê?** Porque o `GroupNorm` calcula média e variância sobre **todo o mapa tempo-frequência** de cada amostra. Se um áudio de 3 segundos recebe 8 segundos de zeros no final, mais de 70% do espectrograma vira silêncio artificial — isso desloca drasticamente as estatísticas internas do `GroupNorm`, bagunçando a máscara predita pela U-Net!
- **A solução:** avaliar o conjunto de teste com **`eval_batch_size = 1`** ([`eval_gpu.sh`](eval_gpu.sh)), processando cada áudio completo no seu comprimento real sem zero-padding. Imediatamente, o teste saltou de `14,59 dB` para **`20,09 dB`**, ficando totalmente consistente com a validação!

---

## 5. Guia Didático das 5 Métricas de Áudio

Esta é provavelmente a parte mais importante para a sua apresentação. Em Audio Denoising, **uma única métrica nunca conta a história inteira**: um modelo pode melhorar a matemática do sinal mas deixar a voz robotizada, ou vice-versa.

Por isso, avaliamos o projeto sob **dois grandes eixos**:
- **Eixo 1 — Métricas Físicas e Espectrais** (`SNR`, `SI-SDR`, `LSD`): medem o quão próximo o sinal estimado está do sinal limpo em energia e espectro.
- **Eixo 2 — Métricas Perceptuais** (`STOI`, `PESQ`): modelam o **sistema auditivo humano** para estimar *inteligibilidade* e *qualidade subjetiva*.

### Mapa Resumo das 5 Métricas

| Métrica | Categoria | O que responde? | Escala | Direção | Resultado (`test`) |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **SNR** | Física (tempo) | Quanto de energia é voz vs. erro? | $(-\infty, +\infty)$ dB | ↑ Maior é melhor | `9,97 → 19,48 dB` (**+9,51**) |
| **SI-SDR** | Física (tempo, invariante) | Quão fiel é a forma da voz, ignorando volume? | $(-\infty, +\infty)$ dB | ↑ Maior é melhor | `9,94 → 20,09 dB` (**+10,16**) |
| **LSD** | Espectral (STFT) | Quão parecido é o "desenho" do espectrograma? | $[0, +\infty)$ dB | ↓ **Menor** é melhor | `1,80 → 0,72 dB` (**-1,08**) |
| **STOI** | Perceptual (inteligibilidade) | Que fração das palavras dá para entender? | $0$ a $1$ | ↑ Maior é melhor | `0,825 → 0,885` (**+0,060**) |
| **PESQ** | Perceptual (qualidade) | Que nota (MOS) um humano daria ao áudio? | $-0{,}5$ a $4{,}5$ | ↑ Maior é melhor | `1,90 → 3,23` (**+1,34**) |

---

### 5.1. SNR — *Signal-to-Noise Ratio* (Relação Sinal-Ruído)

- **O que mede:** a razão (em decibéis) entre a energia da fala limpa $s$ e a energia do erro residual $(\hat{s} - s)$:
  $$\text{SNR} = 10 \log_{10} \left( \frac{\|s\|^2}{\|\hat{s} - s\|^2} \right)$$
- **Como ler decibéis (dB) de forma intuitiva:**
  - **`0 dB`** → a energia do ruído é **igual** à energia da voz (1:1) — bem barulhento!
  - **`+3 dB`** → a potência do sinal dobrou em relação ao ruído (2×).
  - **`+10 dB`** → o sinal está **10 vezes mais forte** que o ruído em potência!
  - **`+20 dB`** → o sinal está **100 vezes mais forte** que o ruído em potência!
- **Ponto fraco do SNR:** ele é sensível ao volume. Se o modelo devolvesse a fala *100% perfeita*, sem uma gota de ruído, mas apenas 10% mais baixa em volume ($\hat{s} = 0{,}9\,s$), o SNR penalizaria isso como se fosse "erro" (daria no máximo 20 dB em vez de $\infty$).
- **Nosso resultado:** `9,97 dB → 19,48 dB` (**+9,51 dB**) — quase **9× menos potência de ruído residual**!

---

### 5.2. SI-SDR — *Scale-Invariant Signal-to-Distortion Ratio* ⭐ *(Métrica Principal)*

- **O que mede:** é a evolução moderna e o **padrão-ouro em Deep Learning para áudio**. Ele resolve exatamente o ponto fraco do SNR!
- **A ideia intuitiva:** antes de medir o erro, projetamos o sinal estimado $\hat{s}$ sobre a fala limpa $s$ (ambos com média zero) para encontrar o fator de escala ideal $\alpha = \frac{\langle \hat{s}, s \rangle}{\|s\|^2}$:
  - Parte boa (*sinal alvo escalado*): $s_{\text{target}} = \alpha \cdot s$
  - Parte ruim (*distorção + ruído residual*): $e_{\text{noise}} = \hat{s} - s_{\text{target}}$
  $$\text{SI-SDR} = 10 \log_{10} \left( \frac{\|s_{\text{target}}\|^2}{\|e_{\text{noise}}\|^2} \right)$$
- **Por que isso é genial?** Porque um simples ajuste de volume não engana nem prejudica a métrica! Se o modelo devolve a voz um pouquinho mais baixa ou mais alta, o SI-SDR não liga — ele pune **apenas ruído restante e distorções reais na voz**.
- **Como interpretar os valores:**
  - `< 5 dB`: ruído muito forte / áudio degradado.
  - `10 dB`: fala audível, mas claramente ruidosa.
  - `15–20 dB`: fala limpa, ruído muito atenuado.
  - `> 20 dB`: qualidade excelente, muito próxima do sinal de estúdio.
- **Nosso resultado:** `9,94 dB → 20,09 dB` (**+10,16 dB**).  
  > 🎤 **Frase pronta para o slide:** *"Em média, o modelo aumentou o SI-SDR em +10,16 dB — o que equivale a reduzir em mais de 10 vezes a potência de ruído e distorção, melhorando 100% das 2.000 amostras de teste."*

---

### 5.3. LSD — *Log-Spectral Distance* (Distância Log-Espectral)

- **O que mede:** diferente de SNR e SI-SDR (que olham a forma de onda no tempo), a **LSD** compara os **espectrogramas de potência em escala logarítmica** do áudio limpo vs. estimado:
  $$\text{LSD} = \frac{1}{T} \sum_{t=1}^{T} \sqrt{ \frac{1}{F} \sum_{f=1}^{F} \left( \log_{10} |S(f,t)|^2 - \log_{10} |\hat{S}(f,t)|^2 \right)^2 }$$
- **Por que ela é importante?** O ouvido humano percebe timbre e brilho pela distribuição de energia nas frequências (escala logarítmica). Um áudio pode ter bom SNR nos graves e ainda soar "abafado" ou com "chiado agudo" porque errou as altas frequências. A LSD flagra isso na hora!
- **Direção:** **quanto MENOR, melhor** (`0,0` seria um espectrograma idêntico ao original).
- **Nosso resultado:** `1,80 dB → 0,72 dB` (**-1,08 dB**, uma redução de **60%** no erro espectral!).

---

### 5.4. STOI — *Short-Time Objective Intelligibility* (Inteligibilidade Objetiva)

- **O que mede:** a **inteligibilidade da fala** — ou seja, o quão fácil é para um ser humano **entender as palavras ditas**, independente de o áudio soar "bonito" ou "feio".
- **Como funciona (por alto):** divide o sinal em bandas de frequência inspiradas na cóclea humana (bandas de 1/3 de oitava), calcula a envoltória temporal em janelas curtas (~384 ms) e mede a **correlação** entre a envoltória da fala limpa e a da fala filtrada.
- **Escala:** de **`0,0` a `1,0`** (maior é melhor):
  - `< 0,60`: difícil de entender.
  - `0,70–0,80`: razoavelmente compreensível, mas cansativo com ruído.
  - `0,85–0,90`: **alta inteligibilidade** (quase todas as palavras entendidas sem esforço).
  - `> 0,95`: praticamente indistinguível do áudio limpo em inteligibilidade.
- **Nosso resultado:** `0,825 → 0,885` (**+0,060**), chegando a **+0,103** no cenário extremo de `0 dB` (`0,715 → 0,819`).  
  > 📌 *Detalhe de avaliação:* por ser calculada em CPU quadro a quadro, `STOI` e `PESQ` foram medidas em **240 amostras uniformemente distribuídas** ao longo de todos os 10 locutores de teste (`np.linspace`), garantindo representatividade sem tornar a avaliação lenta.

---

### 5.5. PESQ — *Perceptual Evaluation of Speech Quality* (Qualidade Perceptual)

- **O que mede:** é um padrão internacional de telecomunicações (**ITU-T P.862**, modo *wideband* 16 kHz) criado para **prever a nota subjetiva (MOS — *Mean Opinion Score*)** que ouvintes humanos dariam à qualidade geral do áudio.
- **Diferença entre STOI e PESQ:**
  - **STOI** pergunta: *"Você conseguiu entender o que a pessoa falou?"*
  - **PESQ** pergunta: *"O áudio está agradável, natural e livre de ruído/artefatos metálicos?"*
  *(Um rádio policial velho pode ter STOI ok, mas PESQ péssimo!)*
- **Escala:** de **`-0,5` a `4,5`** (maior é melhor):
  - `1,0 – 1,9`: **Ruim / Muito irritante** (ruído domina, desconfortável de ouvir).
  - `2,0 – 2,9`: **Razoável** (audível, mas claramente degradado).
  - `3,0 – 3,7`: **Boa qualidade** (nível de boa chamada de voz / podcast limpo).
  - `3,8 – 4,5`: **Excelente / Transparente** (próximo de gravação de estúdio).
- **Nosso resultado:** `1,90 → 3,23` (**+1,34 pontos!**).  
  > 🎤 **Frase pronta para o slide:** *"Na escala perceptual PESQ, o modelo tirou o áudio médio da faixa de qualidade 'ruim' (1,90) para a faixa de 'boa qualidade' (3,23) — um salto de +1,34 pontos."*

---

## 6. Interpretando os Resultados do Projeto

### 6.1. Curva de Aprendizado (Treino e Validação — 20 Épocas)
Observando [`output/medium/history.csv`](output/medium/history.csv):
- **Época 1:** `val SI-SDR = 19,86 dB` (`Δ = +9,75 dB`) — a U-Net já aprende a separar fala e ruído muito rapidamente graças à representação STFT + máscara IRM.
- **Época 10:** `val SI-SDR = 20,59 dB` (`Δ = +10,48 dB`).
- **Época 20 (melhor checkpoint):** `val SI-SDR = 20,75 dB` (`Δ = +10,64 dB`, `val_loss = -0,2662`, `train_loss = -0,2533`).
- **Sem *overfitting*:** a loss de validação acompanha (e até fica ligeiramente abaixo) da loss de treino ao longo de todas as 20 épocas — reflexo direto do *data augmentation* on-the-fly e do `CosineAnnealingLR`.

### 6.2. Desempenho Geral no Conjunto de Teste (`n = 2.000`, 10 locutores inéditos)

| Métrica | Ruidoso (Antes) | Denoised (Depois) | Ganho ($\Delta$) | Amostras |
| :--- | :---: | :---: | :---: | :---: |
| **SI-SDR (dB)** ↑ | 9,94 | **20,09** | **+10,16 dB** | 2.000 |
| **SNR (dB)** ↑ | 9,97 | **19,48** | **+9,51 dB** | 2.000 |
| **LSD (dB)** ↓ | 1,80 | **0,72** | **-1,08 dB** | 2.000 |
| **STOI (0–1)** ↑ | 0,825 | **0,885** | **+0,060** | 240 |
| **PESQ (-0,5 a 4,5)** ↑ | 1,90 | **3,23** | **+1,34** | 240 |

**Consistência impressionante:** em todas as **2.000/2.000 amostras (100,0%)**, o `ΔSI-SDR` foi positivo:
- Mínimo: **`+0,17 dB`** (nenhum áudio piorou!)
- Mediana: **`+9,19 dB`**
- Média: **`+10,16 dB`**
- Máximo: **`+29,96 dB`**

### 6.3. Varredura por Nível de Ruído Fixo (SNR Sweep no `test`)
Para testar o modelo de cenários extremos até cenários leves, avaliamos o conjunto de teste inteiro fixando a SNR de entrada em 4 degraus ([`output/medium/snr_sweep.csv`](output/medium/snr_sweep.csv)):

| SNR de Entrada | Cenário | SI-SDR (dB) ↑ | LSD (dB) ↓ | STOI ↑ | PESQ ↑ |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **0 dB** | Ruído = Voz (extremo) | -0,03 → **14,38** (**+14,42**) | 2,49 → **0,88** | 0,715 → **0,819** (**+0,103**) | 1,63 → **2,45** (**+0,82**) |
| **5 dB** | Muito ruidoso | 4,97 → **17,22** (**+12,25**) | 2,12 → **0,79** | 0,787 → **0,865** (**+0,079**) | 1,83 → **2,89** (**+1,06**) |
| **10 dB** | Moderado | 9,97 → **20,06** (**+10,09**) | 1,78 → **0,71** | 0,846 → **0,899** (**+0,054**) | 2,01 → **3,33** (**+1,31**) |
| **15 dB** | Leve | 14,97 → **22,99** (**+8,02**) | 1,46 → **0,64** | 0,891 → **0,923** (**+0,032**) | 2,25 → **3,72** (**+1,47**) |

**O que destacar na apresentação:**
1. **Robustez em extremo ruído (`0 dB`):** mesmo quando o ruído tem a *mesma potência da voz*, a rede recupera **+14,42 dB** de SI-SDR e **+10,3 pontos percentuais** em inteligibilidade (STOI).
2. **Não "estraga" áudios já bons (`15 dB`):** um denoiser ruim costuma sobre-filtrar áudios limpos. O nosso continua agregando **+8,02 dB** e leva o PESQ para **3,72** (qualidade quase de estúdio!).

### 6.4. Desempenho por Tipo de Ruído (`test`)

| Ruído | Amostras | ΔSI-SDR (dB) | ΔSNR (dB) | ΔLSD (dB) | STOI (Antes → Depois) | PESQ (Antes → Depois) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`brown`** | 474 | **+15,13** | +12,99 | -0,05 | 0,977 → **0,979** | 4,17 → **4,37** (+0,20) |
| **`hum`** | 528 | **+9,51** | +9,50 | -1,22 | 0,846 → **0,900** | 1,50 → **3,29** (**+1,80**) |
| **`white`** | 520 | **+9,04** | +9,10 | **-1,73** | 0,750 → **0,831** | 1,22 → **2,86** (+1,64) |
| **`pink`** | 478 | **+7,16** | +6,52 | -1,25 | 0,777 → **0,862** | 1,32 → **2,76** (+1,44) |

**Por que cada ruído se comporta assim? (Ouro puro para comentar no slide!):**
- **`brown` (+15,13 dB em SI-SDR, mas PESQ de entrada já 4,17):** como a energia cai com $1/f^2$, quase todo o ruído está nas frequências subgraves (onde quase não há fala). Por isso ele atrapalha pouco a audição humana (STOI/PESQ já altos), e a U-Net remove essa faixa grave com enorme facilidade.
- **`hum` (maior salto de PESQ: +1,80!):** o zumbido de 60/120/180 Hz é muito incômodo ao ouvido (PESQ inicial = `1,50`), mas no espectrograma ele forma 3 linhas horizontais finíssimas. A máscara da U-Net "apaga" essas linhas cirurgicamente, devolvendo o PESQ para `3,29`!
- **`white` (maior redução de LSD: -1,73 dB):** o ruído branco preenche todo o espectro plano (inclusive regiões agudas onde não há voz). A máscara zera essas regiões silenciosas, reduzindo drasticamente a distância espectral.
- **`pink` (mais difícil: +7,16 dB em SI-SDR):** seu decaimento $1/f$ imita de perto a distribuição espectral da própria voz humana. Como fala e ruído ocupam exatamente as mesmas faixas de frequência, a separação é fisicamente mais difícil — e ainda assim o modelo entrega **+0,084 em STOI** e **+1,44 em PESQ**!

### 6.5. Equidade por Gênero do Locutor (`test`)

| Gênero | Amostras | ΔSI-SDR (dB) | ΔSNR (dB) | ΔLSD (dB) | STOI (Antes → Depois) | PESQ (Antes → Depois) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Feminino (F)** | 1.000 | **+11,00** | +10,43 | -1,06 | 0,837 → **0,885** | 1,98 → **3,37** (+1,39) |
| **Masculino (M)** | 1.000 | **+9,32** | +8,59 | -1,10 | 0,813 → **0,884** | 1,82 → **3,10** (+1,28) |

**Leitura técnica:** o modelo generaliza muito bem para ambos os gêneros, atingindo **STOI final praticamente idêntico** (`0,885` vs. `0,884`) e redução de LSD muito próxima (`-1,06` vs. `-1,10 dB`). A pequena vantagem de `+1,68 dB` em ΔSI-SDR nas vozes femininas tem uma explicação acústica bem natural: vozes masculinas têm frequência fundamental ($F_0$) mais grave (~85–180 Hz), coincidindo exatamente com as regiões dominadas por `hum` (60/120/180 Hz) e `brown`, enquanto vozes femininas (~165–255 Hz) se separam um pouco mais facilmente dessas baixas frequências.

---

## 7. Guia dos Gráficos Gerados (`00` a `07`)

Todos os gráficos já estão prontos em alta resolução em [`output/medium/figures/`](output/medium/figures/):

| Arquivo | O que mostra | Mensagem principal para o slide |
| :--- | :--- | :--- |
| `00_architecture_diagram.png` | Diagrama visual completo do `STFTUNetDenoiser` | Como o áudio vira espectrograma, passa pela U-Net 2D e volta filtrado via IRM + iSTFT. |
| `01_eda_overview.png` | Duração dos áudios, balanço F/M por split e espectro (PSD) da fala vs. 4 ruídos | Dataset bem balanceado e ruídos com assinaturas espectrais bem distintas (note o `pink` sobreposto à fala!). |
| `02_training_curves.png` | Loss total, componentes (`Wav L1`, `MR-STFT`) e ganhos (`ΔSI-SDR`, `ΔSNR`) por época | Convergência rápida, estável e **sem overfitting** nas 20 épocas. |
| `03_snr_sweep.png` | 4 painéis comparando Antes vs. Depois em `0, 5, 10, 15 dB` (`SI-SDR`, `LSD`, `STOI`, `PESQ`) | Ganho consistente em todas as métricas e em todos os níveis de ruído. |
| `04_noise_types.png` | Barras de `ΔSI-SDR` e `ΔSNR` por tipo de ruído | Contraste claro entre `brown` (+15,13 dB) e o desafiador `pink` (+7,16 dB). |
| `05_gender_boxplot.png` | Boxplot da distribuição de `ΔSI-SDR` para F vs. M | Desempenho consistente e sem viés severo entre gêneros. |
| `06_sample_0_triplet.png` e `06_sample_1_triplet.png` | Waveforms + Espectrogramas (Limpo, Ruidoso, Denoised) + **Máscara IRM predita** | **Slide mais visual!** Dá para *enxergar* a máscara IRM recortando os harmônicos da voz e apagando o fundo (`pink` a 5 dB). |
| `07_sisdr_scatter.png` | Dispersão `SI-SDR Entrada` × `SI-SDR Saída` (2.000 pontos coloridos por ruído) | **100% dos pontos acima da diagonal `y = x`** — prova visual irrefutável de robustez! |

> 🎧 **Áudios prontos para tocar na apresentação:** em [`output/medium/audio_samples/`](output/medium/audio_samples/) existem 2 exemplos completos (`sample_0` e `sample_1`, locutora `Anesia_F040`, ruído `pink` a `5 dB`) com versões `_clean.wav`, `_noisy.wav` e `_denoised.wav` — além do roteiro de demo ao vivo em Streamlit em [`GUIA_DEMO_STREAMLIT.md`](GUIA_DEMO_STREAMLIT.md).

---

## 8. Limitações Honestas e Trabalhos Futuros

Mostrar clareza sobre as limitações do modelo demonstra **senso crítico e domínio científico** na apresentação:

1. **Preservação da fase ruidosa (IRM real):** a U-Net limpa apenas a *magnitude* da STFT. Em SNRs muito baixas ($\le 0\text{ dB}$), a fase também está bastante corrompida, o que cria um teto físico de qualidade.
   - *Trabalho futuro:* estimar uma **Máscara Complexa (CRM)** — prevendo parte real e imaginária — ou usar redes híbridas no domínio do tempo + frequência.
2. **Ruídos sintéticos estacionários (*domain gap*):** o modelo foi treinado com 4 ruídos estacionários/coloridos. Ruídos reais não-estacionários — como conversas paralelas (*babble noise*), buzinas, palmas, latidos ou eco/reverberação de sala — estão fora da distribuição de treino (*out-of-distribution*).
   - *Trabalho futuro:* treinar com ruídos ambientais reais (ex.: **MUSAN**, **DNS Challenge**, **Demand**) e respostas ao impulso de salas (RIR) para desreverberação conjunta.
3. **Processamento não-causal (offline):** a U-Net usa convoluções 2D que olham quadros do passado *e do futuro*, exigindo o áudio inteiro (ou janelas longas) antes de filtrar.
   - *Trabalho futuro:* adaptar para convoluções causais + RNN/Mamba/Conformer causal para rodar em **streaming em tempo real** (chamadas de voz, baixa latência < 20 ms).
4. **Escala dos dados (`medium` → `full`):** usamos 200 frases por locutor (20% do CETUC). Treinar no modo `full` (~101k áudios) pode aumentar ainda mais a generalização fonética.

---

## 9. Roteiro Sugerido para Apresentação + Perguntas da Banca (FAQ)

### 9.1. Sugestão de Estrutura de Slides (~10–12 minutos)

1. **Capa e Motivação:** O que é Audio Denoising e onde aparece no dia a dia (chamadas, transcrição/ASR, podcasts, aparelhos auditivos).
2. **O Dataset (CETUC) e Ruídos (`01_eda_overview.png`):** 101 locutores disjuntos (zero vazamento!), balanço F/M, os 4 ruídos sintéticos e injeção *on-the-fly* (0–20 dB).
3. **Arquitetura (`00_architecture_diagram.png`):** STFT → `log1p` → U-Net 2D (7,76M) → Máscara IRM → iSTFT (explicar a analogia do equalizador inteligente).
4. **Loss Composta e Treinamento (`02_training_curves.png`):** Por que juntar `Wav L1 + MR-STFT + (-SI-SDR)`, treino em A100 (~19 min) e convergência limpa sem overfitting.
5. **Como Avaliamos Áudio (As 5 Métricas):** Explicação rápida de `SI-SDR` (física invariante), `LSD` (espectral), `STOI` (inteligibilidade) e `PESQ` (qualidade humana).
6. **Resultados Globais (`07_sisdr_scatter.png` + tabela):** **+10,16 dB em SI-SDR**, **PESQ 1,90 → 3,23**, e **100% das 2.000 amostras melhoradas**.
7. **Análise Aprofundada (`03_snr_sweep.png`, `04_noise_types.png`, `05_gender_boxplot.png`):** Robustez em 0 dB (+14,42 dB!), por que `pink` é o mais difícil e `hum` dá o maior salto em PESQ, equidade F vs. M.
8. **Inspeção Visual e Auditiva (`06_sample_0_triplet.png` + Áudios / Demo Streamlit):** Mostrar o espectrograma + máscara IRM e **tocar o antes/depois** (o momento "uau!" da apresentação).
9. **Limitações e Trabalhos Futuros:** Fase complexa (CRM), ruídos reais (MUSAN/DNS), streaming causal.
10. **Conclusão e Perguntas.**

---

### 9.2. Perguntas Clássicas da Banca (com Respostas Prontas)

**1. "Por que a curva de Loss fica negativa no gráfico de treinamento?"**
> Porque nossa loss composta inclui o termo $+0{,}05 \times (-\text{SI-SDR})$ para maximizar o SI-SDR diretamente. Quando o modelo atinge ~20 dB de SI-SDR, esse termo contribui com aproximadamente $-1{,}0$, que supera a soma das perdas positivas (`Wav L1` e `MR-STFT`), tornando o total negativo (em torno de `-0,26`). É totalmente esperado: quanto mais negativa, melhor.

**2. "Qual a diferença entre SNR e SI-SDR? Por que usar os dois?"**
> O SNR mede o erro absoluto ponto a ponto, então penaliza até uma simples mudança de volume global. O SI-SDR projeta a saída sobre o sinal limpo para cancelar diferenças de ganho (escala), medindo puramente distorção e ruído residual — por isso é o padrão-ouro na literatura. Reportamos ambos para mostrar que o modelo não só limpa a forma do sinal (`ΔSI-SDR = +10,16 dB`), como também preserva a escala de amplitude original (`ΔSNR = +9,51 dB`).

**3. "Como vocês garantiram que o modelo não decorou a voz dos locutores?"**
> O CETUC foi dividido estritamente por locutor: os 10 locutores de validação e os 10 locutores de teste nunca aparecem no treino (81 locutores). Além disso, no treino cada amostra recebe trechos, tipos de ruído e SNRs diferentes a cada época, e o teste é avaliado em áudios completos com semente determinística.

**4. "Por que vocês usaram `GroupNorm` em vez de `BatchNorm`, e por que a avaliação usa `batch_size=1`?"**
> Usamos `GroupNorm` porque ele não depende do tamanho do batch (ótimo para inferência de 1 áudio em CPU ou treinos com pouca VRAM). E descobrimos na prática que, ao avaliar áudios completos de durações variadas em batch com *zero-padding*, os zeros extras distorciam a média e variância do `GroupNorm` (derrubando o SI-SDR de teste para 14,59 dB). Avaliar com `batch_size=1` sem padding resolveu o problema e restaurou o desempenho real de `20,09 dB`.

**5. "Por que vocês não limparam a fase do áudio também?"**
> A fase da STFT varia de forma muito irregular entre $-\pi$ e $+\pi$, sendo difícil de regredir diretamente, enquanto o ouvido humano tolera bem pequenos erros de fase quando a magnitude está limpa. Preservar a fase ruidosa e estimar uma máscara real (IRM) torna o modelo compacto (7,76M parâmetros) e muito estável. O próximo passo natural seria migrar para uma máscara complexa (CRM) para melhorar ainda mais cenários extremos ($\le 0\text{ dB}$).

**6. "O que acontece se eu rodar esse modelo em um áudio gravado no meu celular numa sala barulhenta?"**
> Ele vai atenuar bem ruídos estacionários parecidos com o treino (ar-condicionado, chiado de microfone, zumbido elétrico), mas pode ter desempenho limitado contra ruídos não-estacionários fora da distribuição de treino, como outras pessoas falando ao fundo ou eco forte da sala. Para uso em ambientes reais abertos, o caminho é treinar exatamente a mesma arquitetura com datasets de ruídos ambientais reais (DNS/MUSAN) e reverberação simulada.
