# Dúvidas Técnicas e Esclarecimentos — StDenoiser

> Documento de apoio pessoal com explicações didáticas organizadas por tópico e pergunta para consulta rápida e preparação para a apresentação.

## Índice de Tópicos

- [Tópico 1 — Fluxo Completo do Modelo (`STFTUNetDenoiser`)](#tópico-1--fluxo-completo-do-modelo-stftunetdenoiser)
- [Tópico 2 — Magnitude e Fase no Áudio](#tópico-2--magnitude-e-fase-no-áudio)
- [Tópico 3 — Padding na U-Net, na STFT e no Carregamento de Dados](#tópico-3--padding-na-u-net-na-stft-e-no-carregamento-de-dados)

---

## Tópico 1 — Fluxo Completo do Modelo (`STFTUNetDenoiser`)

### Pergunta 1.1 — Como funciona passo a passo o fluxograma da arquitetura (`STFT` → `U-Net 2D` → `Máscara` → `iSTFT`)?

Esse fluxo corresponde diretamente ao método `forward_with_details` em `data/demo_streamlit/src/model.py`:

1. **Áudio Ruidoso (`Voz + Ruído`)**
   - É a entrada bruta no domínio do tempo (`noisy_wav`, 16 kHz): uma sequência 1D de números representando a vibração sonora com a fala limpa e o ruído somados.
2. **`STFT` (`Magnitude + Fase`)**
   - A Transformada de Fourier de Tempo Curto (`torch.stft` com `n_fft=512`, `hop_length=128`, janela Hann) fatia o áudio em janelas de 32 ms e separa cada instante/frequência em dois componentes:
     - **Magnitude (`|Y|`)**: *quanta energia* existe em cada frequência (a "imagem" que a U-Net vai analisar).
     - **Fase (`phase`)**: o *alinhamento/sincronia* das ondas no tempo (`stft_noisy / noisy_mag`).
3. **Escala `log(1 + |Y|)`**
   - Aplicada com `torch.log1p(noisy_mag)`.
   - Vogais têm energia muito alta e consoantes (como *s*, *f*, *p*) têm energia baixa. O logaritmo comprime essa faixa dinâmica (de forma parecida com o ouvido humano, que percebe volume em decibéis), e o `+ 1` evita `log(0)`.
4. **`U-Net 2D` (`7,76M params`)**
   - Trata o espectrograma 2D como uma imagem: reduz a resolução em 4 etapas para capturar contexto global (*Encoder* → *Bottleneck*) e reconstrói no tamanho original (*Decoder* com *skip connections* para preservar harmônicos finos da voz).
5. **Máscara Suave (`0 a 1`)**
   - A camada final (`Conv2d 1×1 + Sigmoid`) gera uma matriz `mask` com valores entre `0` e `1` do mesmo tamanho do espectrograma:
     - Perto de **`0`** onde só há ruído (fecha o volume);
     - Perto de **`1`** onde há fala limpa (deixa passar intacto);
     - Valores intermediários onde fala e ruído se sobrepõem.
6. **Multiplica pela Magnitude**
   - Calcula `est_mag = mask * noisy_mag`, aplicando a máscara sobre a magnitude **original** (sem o `log`) para atenuar apenas as regiões ruidosas.
7. **Bypass da Fase Original**
   - A fase guardada na etapa `STFT` passa por fora da rede neural e é reutilizada diretamente na reconstrução.
8. **`iSTFT` → Áudio Limpo Estimado**
   - Junta a magnitude filtrada com a fase original (`est_stft = est_mag * phase`) e aplica `torch.istft` para voltar à onda sonora 1D com a mesma duração da entrada (`length=orig_len`).

> **Resumo em uma frase para a apresentação:**  
> *"O áudio entra, a STFT separa o que é energia (imagem) do que é fase; a U-Net olha a imagem em escala log e cria um 'filtro inteligente' de 0 a 1; multiplicamos esse filtro na energia ruidosa, juntamos de novo com a fase original e a iSTFT devolve o áudio limpo."*

---

## Tópico 2 — Magnitude e Fase no Áudio

### Pergunta 2.1 — O que é "a fase", qual a diferença para a magnitude e por que reaproveitamos a fase ruidosa?

Quando quebramos um som em várias frequências (graves, médios e agudos), cada frequência é uma onda senoidal:

- **Magnitude** é **a força (o volume)** daquela onda naquele instante.
- **Fase** é **o ponto do ciclo em que a onda está** naquele instante (subindo, no pico, descendo ou no vale) — ou seja, o **alinhamento temporal** dela.

#### Analogia simples
Imagine duas pessoas empurrando um balanço com a **mesma força** (mesma magnitude) e no **mesmo ritmo** (mesma frequência), mas uma começou meio segundo depois da outra. A força e a velocidade são iguais, mas elas estão **fora de fase** — o momento de cada ciclo está deslocado.

No áudio, a **magnitude** diz *quanta energia* existe em cada frequência; a **fase** diz *em que exato momento* essas ondas se somam para formar a onda sonora final.

#### Como aparece no código (`data/demo_streamlit/src/model.py`)
- `noisy_mag = stft_noisy.abs()` → **Magnitude** (intensidade usada pela U-Net para estimar a máscara).
- `phase = stft_noisy / noisy_mag.clamp_min(1e-8)` → **Fase unitária** (direção complexa de módulo 1 que preserva o alinhamento no tempo).
- `est_stft = est_mag * phase` → recombina energia limpa com alinhamento original antes da `iSTFT`.

#### Por que a U-Net não tenta prever a fase?
- Na **magnitude**, a voz forma padrões organizados e suaves (linhas dos harmônicos das vogais), fáceis de aprender com convoluções 2D.
- Na **fase**, os valores giram rapidamente entre $-\pi$ e $+\pi$ com aparência caótica, sendo muito difíceis de regredir diretamente.
- O ouvido humano é muito mais sensível à limpeza da energia (magnitude) do que a pequenos erros de fase — exceto em ruídos muito extremos ($\le 0\text{ dB}$), onde estimar uma Máscara Complexa (CRM) seria um passo futuro natural.

---

## Tópico 3 — Padding na U-Net, na STFT e no Carregamento de Dados

### Pergunta 3.1 — Foi aplicado algum tipo de padding no projeto?

**Sim.** Existem quatro pontos onde há padding no pipeline, cada um com uma finalidade:

1. **Padding refletivo dinâmico na U-Net (`mode="reflect"`)** — `_predict_mask` em `data/demo_streamlit/src/model.py`: ajusta frequência e tempo para múltiplos de `2⁴ = 16` e recorta de volta na saída.
2. **Padding nas convoluções (`padding=1`)** — `_ConvBlock` em `data/demo_streamlit/src/model.py`: cada `Conv2d(kernel_size=3, padding=1)` preserva o tamanho espacial em cada nível.
3. **Padding implícito na STFT/iSTFT (`center=True`)** — `torch.stft` / `torch.istft` em `data/demo_streamlit/src/model.py`: aplica padding refletivo padrão de `n_fft // 2` (`256` amostras) nas extremidades da onda para centralizar as janelas de borda.
4. **Zero-padding no Dataset (`_crop_or_pad` e `pad_collate_fn`)** — `data/demo_streamlit/src/dataset.py`: garante comprimento uniforme em lotes com durações diferentes.

---

### Pergunta 3.2 — Como funcionam em detalhes o Padding Refletivo Dinâmico na U-Net e o Zero-Padding no carregamento/batching?

#### 1. Padding Refletivo Dinâmico na U-Net (`_predict_mask` em `data/demo_streamlit/src/model.py`, linhas 98–121)

**O que acontece na prática:**
- A STFT (`n_fft=512`, `hop_length=128`) gera um espectrograma com **`257` faixas de frequência** e **`T` quadros no tempo** (ex.: em um trecho de `2,0 s`, a saída tem tamanho `257 × 251`).
- Como a U-Net tem **`depth = 4`**, ela reduz a resolução por `2` quatro vezes seguidas (`2⁴ = 16`). Se uma dimensão não for múltipla de `16`, os `MaxPool2d(2)` e `ConvTranspose2d(2)` geram tamanhos incompatíveis na hora de somar/concatenar as *skip connections*.
- Por isso, antes de entrar no Encoder, o código calcula quanto falta até o próximo múltiplo de `16` e aplica `F.pad(log_mag, (0, pad_t, 0, pad_f), mode="reflect")`:
  - **Exemplo (`257 × 251`)**: `pad_f = 15` (`257 → 272`) e `pad_t = 5` (`251 → 256`).
  - Ele só adiciona bordas **à direita** (fim do tempo) e **em cima** (altas frequências), nunca antes do início.
- Depois que o Decoder termina, a última linha de `_predict_mask` **recorta o excesso fora** (`mask[:, :, :freq_bins, :time_frames]`), devolvendo a máscara exatamente no tamanho original `257 × T`.

**Por que usar `"reflect"` (espelhamento) e não zeros?**
- Preencher a borda do espectrograma com `0` criaria um "degrau artificial" brusco entre a energia real da fala/ruído e o zero absoluto, gerando artefatos nas convoluções `3×3` perto da borda (`8 kHz` e fim do áudio).
- O `"reflect"` espelha os últimos quadros/frequências suavemente, mantendo a continuidade estatística e visual da borda.

#### 2. Zero-Padding no Carregamento e Batching (`data/demo_streamlit/src/dataset.py`, linhas 129–210)

Existem **dois** pontos em `dataset.py` com `F.pad` de zeros:

1. **No treino/validação (`_crop_or_pad`, janelas de `2,0 s` = `32.000` amostras):**
   - Para treinar com `batch_size = 32`, todos os áudios do lote precisam ter o mesmo tamanho (`2,0 s`).
   - Se algum áudio fosse menor que `2,0 s`, ele receberia zeros no fim. Mas no CETUC `medium`, todos os áudios têm entre **~2,10 s e 16,38 s** — então na prática **nenhum áudio passa por zero-padding no treino/dev**; todos sofrem apenas recorte (`crop`) de `2,0 s`.

2. **Na avaliação com áudios completos (`pad_collate_fn`, `segment_seconds=None`):**
   - No teste (`test`), não recortamos os áudios: queremos limpar a gravação **inteira** (que varia de **`2,21 s` a `11,52 s`**).
   - Se colocarmos vários áudios no mesmo batch (`batch_size > 1`), o `pad_collate_fn` completa os menores com **zeros à direita** até todos ficarem com o tamanho do maior áudio do batch (`max_len`).
   - **O efeito colateral no `GroupNorm`:**
     - O `GroupNorm` calcula a média e a variância sobre **todo o mapa 2D (frequência × tempo) de cada áudio individualmente**.
     - Se um áudio de `3 s` ganha `8 s` de zeros no final, mais de **70% do espectrograma** vira silêncio morto (`log(1 + 0) = 0`), deslocando fortemente a média e variância internas do `GroupNorm` e estragando a máscara na parte onde havia fala.
     - Isso derrubou o `SI-SDR` de teste para **`14,59 dB`** na primeira avaliação.
   - **A solução (`eval_batch_size = 1`):**
     - Avaliando **1 áudio por vez** (`data/metricas/run_config.json`, linha 6), `max_len` é sempre igual ao tamanho daquele único áudio — ou seja, **zero bytes de zero-padding**. O `SI-SDR` saltou imediatamente para **`20,09 dB`**.

#### Perguntas prováveis (e respostas diretas)

- **"Se o `GroupNorm` sofreu com padding, por que o padding refletivo da U-Net não atrapalhou também?"**
  > Porque são escalas completamente diferentes: o padding refletivo da U-Net adiciona no máximo **0 a 15 frames** (~`0,12 s` no máximo) e espelha valores reais da borda; já o zero-padding de batch adicionava **vários segundos de zeros puros** (chegando a >70% do tensor), distorcendo totalmente a média e a variância do `GroupNorm`.

- **"Por que não usar padding refletivo também no `pad_collate_fn` em vez de `eval_batch_size = 1`?"**
  > Repetir/espelhar um áudio de `3 s` até `11 s` duplicaria trechos de fala e ruído de forma artificial e ainda desperdiçaria muita computação processando trechos duplicados. Como em GPU/CPU avaliar 1 áudio por vez já é muito rápido (e reflete o uso real em produção, onde chega 1 gravação por vez), `eval_batch_size = 1` é a solução mais limpa e fiel.

- **"Por que a rede aceita áudios de 2 s, 5 s ou 11 s sem precisar re-treinar?"**
  > Porque a U-Net é **totalmente convolucional** (`Conv2d`, `MaxPool2d`, `ConvTranspose2d`, sem camadas densas/`Linear` presas a um tamanho fixo), e o padding refletivo dinâmico ajusta qualquer duração automaticamente para múltiplo de `16` na entrada e recorta de volta na saída.

- **"E se chegar um áudio muito curto (menor que ~0,15 s) no `mode='reflect'`?"**
  > No PyTorch, `mode="reflect"` exige que o padding seja menor que a dimensão do tensor (`time_frames > pad_t`). Como `pad_t <= 15` (cerca de `0,12 s`), qualquer gravação de fala real (`>= 0,2 s`) passa sem problemas — e na demo ao vivo sempre garantimos uma duração mínima segura.
