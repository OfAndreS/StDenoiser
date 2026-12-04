"""Apresentação técnica sobre Audio Denoising (CETUC) construída com stnotes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from stnotes import (
    AudioTrack,
    HighlightLevel,
    HighlightSpan,
    Presentation,
    PresentationTheme,
    get_editorial_assets_dir,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
FIGURES_DIR = DATA_DIR / "figuras"
UNIT_FIGURES_DIR = FIGURES_DIR / "graficos_unitarios"
METRICS_DIR = DATA_DIR / "metricas"
AUDIOS_DIR = DATA_DIR / "audios"


def _cell_badge(
    value: str,
    label: str,
    level: HighlightLevel,
) -> list[HighlightSpan]:
    """Cria um destaque editorial cobrindo toda a célula da tabela."""
    return [HighlightSpan(0, len(value), label, level=level)]


def _load_test_summary() -> dict[str, Any]:
    """Carrega o resumo de métricas do conjunto de teste."""
    with (METRICS_DIR / "test_summary.json").open(encoding="utf-8") as fh:
        return json.load(fh)


def main() -> None:
    test_summary = _load_test_summary()

    # Configuração do tema visual da apresentação
    custom_theme = PresentationTheme(
        divider_color="#000000",
    )

    with Presentation(
        title="Audio Denoiser",
        assets_dir=get_editorial_assets_dir(),
        auto_number=False,
        brand_label="Audio Denoiser",
        show_toc=True,
        theme=custom_theme,
    ) as deck:
        # =====================================================================
        # Capa da apresentação
        # =====================================================================
        deck.divider()

        deck.split_slide(
            "Audio Denoiser",
            (
                "Remoção de ruído em gravações de voz em português usando uma "
                "U-Net 2D sobre espectrogramas (STFT)."
            ),
            media="ai_pipeline.png",
            media_position="right",
            media_vertical_align="center",
            kicker="Projeto A3 • CETUC",
        )

        # =====================================================================
        # Seção 01: O Problema e a Ideia Central
        # =====================================================================

        deck.divider()

        deck.topic("01 ) Pré-Processamento")

        deck.split_slide(
            "O que queremos resolver?",
            (
                "Imagine uma gravação de voz feita em um ambiente cheio de interferências, como o chiado do microfone, um zumbido elétrico ou ruídos de fundo. Na prática, o áudio que o microfone capta, y(t), nada mais é do que a soma da voz original com todo esse barulho. O papel do nosso modelo f é justamente separar essa mistura para entregar uma estimativa o mais fiel possível à fala limpa."
            ),
            media="rag_search_animated.svg",
            media_position="left",
            media_vertical_align="center",
        )

        deck.latex(
            r"y(t) = s(t) + n(t)",
        )


        deck.split_slide(
            "Por que usar Espectrograma?",
            (
                "Olhando apenas para a forma de onda tradicional, fala e ruído se misturam em um rabisco denso que dificulta a separação. Ao aplicar a STFT, o áudio vira uma imagem 2D com o tempo na horizontal, a frequência na vertical e a energia nas cores, revelando padrões visuais bem distintos."
            ),
            media="rag_search_animated.svg",
            media_position="right",
            media_vertical_align="center",
        )

        deck.image(UNIT_FIGURES_DIR / "08_Wav.png",border="black",)
        deck.image(UNIT_FIGURES_DIR / "09_STFT.png",border="black",)

        deck.topic("02 ) Arquitetura do Modelo")

        deck.split_slide(
            "A Ideia do Equalizador Inteligente",
            (
                "Em vez de tentar desenhar uma voz nova do zero, nossa U-Net 2D "
                "aprende uma máscara suave com valores entre 0 e 1 para cada ponto "
                "do espectrograma. Pense nela como um equalizador automático: onde "
                "há só ruído ela fecha o volume (0), e onde há fala ela deixa passar (1)."
            ),
            media="rag_search_animated.svg",
            media_position="left",
            media_vertical_align="center",
        )

        deck.mermaid(
            """
            flowchart TD
                A["Áudio Ruidoso<br/>(Voz + Ruído)"] --> B["STFT<br/>Magnitude + Fase"]
                B --> C["Escala log(1 + |Y|)"]
                C --> D["U-Net 2D<br/>(7,76M params)"]
                D --> E["Máscara Suave<br/>(0 a 1)"]
                E --> F["Multiplica pela<br/>Magnitude"]
                B -. "Mantém a fase original" .-> G["iSTFT"]
                F --> G
                G --> H["Áudio Limpo<br/>Estimado"]
            """,
        )

        deck.divider()

        # =====================================================================
        # Seção 03: O Dataset (CETUC) e os Ruídos
        # =====================================================================
        deck.split_slide(
            "Base de Dados e Ruídos",
            (
                "Conhecendo o banco de vozes em português brasileiro e os quatro "
                "tipos de ruído usados para treinar a rede."
            ),
            media="classification_network.png",
            media_position="right",
            media_vertical_align="center",
            kicker="Dados & Ruído",
        )

        deck.divider()

        deck.topic("03 ) Base de Dados - CETUC")

        deck.paragraph("O projeto usa o corpus CETUC (PUC-Rio), uma coleção de gravações de fala limpa "
                "em português brasileiro a 16 kHz — padrão da área para preservar toda a clareza "
                "da voz humana. São 101 locutores sendo 51 mulheres e 50 homens, dos quais usamos 200 "
                "frases por pessoa, somando 20.200 áudios e quase 30 horas de fala. "
                "Assim, mantemos toda a variedade de timbres do conjunto original com treino viável.")

        deck.topic("3.1 ) Exploração dos Dados")
        deck.split_slide(
            "Locutores Separados Entre Treino e Teste",
            (
                "Um erro comum em projetos de áudio é colocar frases da mesma pessoa "
                "no treino e no teste — desse jeito, a rede pode apenas decorar a voz "
                "daquele locutor. Aqui garantimos separação total: quem aparece no teste "
                "nunca foi ouvido no treino, mantendo equilíbrio entre vozes femininas e masculinas."
            ),
            media="database_cluster_animated.svg",
            media_position="left",
            media_vertical_align="center",
        )

        deck.image_gallery(
            [
                (
                    UNIT_FIGURES_DIR / "01_eda_overview" / "01_distribuicao_duracao.png",
                    "Duração dos áudios (~2 s a 16 s, média de ~5,3 s)",
                ),
                (
                    UNIT_FIGURES_DIR / "01_eda_overview" / "02_amostras_por_split_e_genero.png",
                    "Equilíbrio entre vozes femininas e masculinas nos 3 grupos",
                ),
            ],
            columns=2,
            bordered=True,
        )

        deck.styled_table(
            {
                "Divisão": ["Treino (train)", "Validação (dev)", "Teste (test)", "Total (medium)"],
                "Locutores": ["81 (41 F / 40 M)", "10 (5 F / 5 M)", "10 (5 F / 5 M)", "101 (51 F / 50 M)"],
                "Áudios (16 kHz)": ["16.200", "2.000", "2.000", "20.200"],
                "Duração Total": ["23,74 h", "2,82 h", "2,97 h", "29,53 h"],
            },
        )

        deck.topic("3.2 ) Os 4 Tipos de Ruído")

        deck.split_slide(
            "Quatro Cenários de Ruído Sintético",
            (
                "Como as gravações originais do CETUC são limpas, misturamos quatro tipos "
                "de ruído artificial durante o treino (de 0 dB, bem alto, até 20 dB, bem suave). "
                "Cada ruído atinge faixas diferentes do espectrograma e desafia o modelo de um jeito único."
            ),
            media="ab_testing_animated.svg",
            media_position="left",
            media_vertical_align="center",
        )

        deck.image(
            UNIT_FIGURES_DIR / "01_eda_overview" / "03_espectro_fala_vs_ruidos.png",
            border="black",
            caption="Frequências da fala vs. ruídos: repare como o ruído rosa (pink) acompanha de perto a curva da voz",
        )

        deck.styled_table(
            {
                "Ruído": ["white", "pink", "brown", "hum"],
                "Como soa no ouvido": [
                    "Chiado fino de TV fora do ar ou microfone simples",
                    "Som constante de chuva, vento ou sala fechada",
                    "Grave pesado, parecido com motor ou trovão distante",
                    "Zumbido de tomada / rede elétrica (60, 120 e 180 Hz)",
                ],
                "Nível do desafio": ["Médio", "Alto", "Baixo", "Médio"],
                "Por que importa": [
                    "Suja bastante os agudos, onde ficam consoantes como s e f",
                    "Ocupa as mesmas frequências da voz humana — mais difícil de separar",
                    "Fica concentrado nos graves, longe da maior parte da fala",
                    "Forma linhas horizontais bem marcadas, fáceis de recortar",
                ],
            },
            highlights={
                ("Nível do desafio", 1): _cell_badge(
                    "Alto",
                    "",
                    HighlightLevel.LOW,
                ),
                ("Nível do desafio", 2): _cell_badge(
                    "Baixo",
                    "",
                    HighlightLevel.HIGH,
                ),
            },
        )

        deck.divider()

        # =====================================================================
        # Seção 04: Como Avaliamos Áudio (As 5 Métricas)
        # =====================================================================
        deck.split_slide(
            "Como Avaliamos Áudio",
            (
                "Em limpeza de áudio, não existe uma única nota de 'acurácia'. Um filtro "
                "agressivo pode até apagar o ruído, mas picotar consoantes e deixar a voz "
                "robótica. Por isso avaliamos cada saída em dois eixos complementares."
            ),
            media="remediation_analytics.png",
            media_position="right",
            media_vertical_align="center",
            kicker="Métricas",
        )

        deck.divider()

        deck.topic("04 ) Dois Eixos de Avaliação")
        deck.paragraph(
            "Combinamos métricas físicas e espectrais (que comparam diretamente a "
            "energia da onda e as frequências com a gravação limpa) e métricas "
            "perceptuais (que simulam como o ouvido humano entende e julga o conforto "
            "da fala). Além da nota final na saída, medimos sempre o ganho "
            "(Δ = Depois − Antes) para comprovar o quanto o modelo melhorou em relação "
            "à entrada ruidosa."
        )

        deck.topic("4.1 ) Métricas Físicas e Espectrais")
        deck.split_slide(
            "Fidelidade na Onda e no Espectro",
            (
                "Essas métricas comparam matematicamente o áudio reconstruído com a "
                "gravação limpa original, verificando quanta energia útil foi recuperada "
                "e se os agudos e o timbre da voz foram preservados sem abafamento."
            ),
            media="metrics_dashboard_animated.svg",
            media_position="left",
            media_vertical_align="center",
        )

        deck.styled_table(
            {
                "Métrica": ["SNR", "SI-SDR (Principal)", "LSD"],
                "O que responde na prática": [
                    "Quanto da energia final é voz limpa comparada ao erro que sobrou?",
                    "Quão fiel ficou o desenho da voz, ignorando diferenças de volume?",
                    "Quão parecido está o espectrograma (timbre e agudos) com o original?",
                ],
                "Direção": ["↑ Maior é melhor (dB)", "↑ Maior é melhor (dB)", "↓ Menor é melhor (dB)"],
            },
        )

        deck.topic("4.2 ) Métricas Perceptuais")
        deck.split_slide(
            "Como o Ouvido Percebe a Voz",
            (
                "Um sinal pode ir bem nas contas matemáticas e ainda soar abafado ou "
                "metálico. Por isso avaliamos também a experiência auditiva: no STOI, "
                "valores acima de 0,85 indicam fala bem inteligível; no PESQ, notas "
                "acima de 3,0 representam boa qualidade conversacional."
            ),
            media="discovery_analytics_animated.svg",
            media_position="right",
            media_vertical_align="center",
        )

        deck.styled_table(
            {
                "Métrica": ["STOI", "PESQ"],
                "O que responde na prática": [
                    "Que fração das palavras dá para entender com clareza? (Inteligibilidade)",
                    "Que nota de qualidade (de -0,5 a 4,5) um ouvinte humano daria ao áudio?",
                ],
                "Direção": ["↑ Maior é melhor (0 a 1)", "↑ Maior é melhor (-0,5 a 4,5)"],
            },
        )

        deck.split_slide(
            "Por que Usar SI-SDR?",
            (
                "O SNR clássico tem uma armadilha: se a rede devolvesse a fala "
                "perfeita, sem nada de ruído, mas apenas 10% mais baixa no volume, "
                "o SNR contaria essa diferença como erro. O SI-SDR ajusta a escala "
                "de volume antes de comparar e punir apenas ruído restante e "
                "distorções reais na voz."
            ),
            media="lock_verification_animated.svg",
            media_position="left",
            media_vertical_align="center",
        )

        deck.divider()

        # =====================================================================
        # Seção 05: Resultados Experimentais (Treino + Teste n = 2.000)
        # =====================================================================
        deck.split_slide(
            "Resultados",
            (
                "Da evolução da Loss e qualidade ao longo das 20 épocas de treino até a "
                "avaliação completa em 2.000 gravações de 10 locutores inéditos, "
                "cobrindo desde ruído extremo (0 dB) até leve (15 dB)."
            ),
            media="performance_growth.png",
            media_position="left",
            media_vertical_align="center",
            kicker="Resultados",
        )

        deck.divider()

        deck.topic("05 ) Evolução no Treinamento e Validação")
        deck.split_slide(
            "Função de Perda Híbrida",
            (
                "Olhar apenas o erro na onda tende a deixar a voz abafada. Por isso "
                "combinamos três termos no treino: Wav L1 (precisão na forma de onda), "
                "MR-STFT (fidelidade nas frequências e consoantes) e SI-SDR negativo "
                "(como queremos aumentar o SI-SDR, ele entra subtraindo na Loss)."
            ),
            media="workflow_sync_animated.svg",
            media_position="right",
            media_vertical_align="center",
        )

        deck.latex(
            r"\mathcal{L}_{\text{total}} = 10\,\mathcal{L}_{\text{Wav L1}} + \mathcal{L}_{\text{MR-STFT}} - 0{,}05\,\text{SI-SDR}",
            caption="Pesos usados no treinamento: Wav L1 (×10), MR-STFT (×1) e SI-SDR negativo (×0,05).",
        )

        deck.split_slide(
            "Ganho de Qualidade",
            (
                "Em 20 épocas na GPU NVIDIA A100 (~19 minutos), os dois gráficos "
                "mostram evolução contínua e sem overfitting: a Loss de treino e "
                "validação caem juntas até -0,266, enquanto a validação alcança "
                "+10,64 dB de ganho em SI-SDR e +10,40 dB em SNR."
            ),
            media="metrics_dashboard_animated.svg",
            media_position="left",
            media_vertical_align="center",
        )

        deck.image_gallery(
            [
                (
                    UNIT_FIGURES_DIR / "02_training_curves" / "01_loss_total_por_epoca.png",
                    "Loss Total (Treino vs. Validação) ao longo das 20 épocas",
                ),
                (
                    UNIT_FIGURES_DIR / "02_training_curves" / "03_ganho_qualidade_validacao.png",
                    "Ganho de qualidade na validação (ΔSI-SDR e ΔSNR)",
                ),
            ],
            columns=2,
            bordered=True,
        )

        deck.callout(
            "<strong>Por que a Loss Total fica negativa (-0,266)?</strong> Como queremos "
            "<strong>aumentar</strong> o SI-SDR, ele entra com sinal negativo na fórmula "
            "(<code>-0,05 × SI-SDR</code>). Quando o modelo passa de 20 dB, esse termo vale "
            "cerca de <code>-1,0</code> e puxa a soma para baixo de zero.",
            title="Curiosidade do Gráfico",
            variant="info",
            escape_html=False,
            border="grey",
        )

        deck.topic("06 ) Visão Geral no Conjunto de Teste")
        deck.split_slide(
            "Melhora Consistente",
            (
                "Para medir a generalização real, testamos o modelo nas 2.000 gravações "
                "completas dos 10 locutores inéditos do conjunto de teste. O resultado "
                "foi unânime: todos os 2.000 áudios melhoraram após passar pela U-Net, "
                "com ganho médio de +10,16 dB em SI-SDR (cerca de 10x menos energia de "
                "ruído) e salto do PESQ de 1,90 (ruim) para 3,23 (fala limpa e confortável)."
            ),
            media="discovery_analytics_animated.svg",
            media_position="left",
            media_vertical_align="center",
        )

        sisdr = test_summary["sisdr"]
        snr = test_summary["snr"]
        lsd = test_summary["lsd"]
        stoi = test_summary["stoi"]
        pesq = test_summary["pesq"]

        
        deck.metrics(
            [
                ("SI-SDR Médio", f"{sisdr['out']:.2f} dB", f"+{sisdr['delta']:.2f} dB sobre a entrada"),
                ("PESQ (Qualidade)", f"{pesq['out']:.2f}", f"Saiu de {pesq['in']:.2f} (+{pesq['delta']:.2f})"),
                ("STOI (Clareza)", f"{stoi['out']:.3f}", f"+{stoi['delta']:.3f} em inteligibilidade"),
                ("Consistência", "100%", "2.000 de 2.000 áudios melhoraram"),
            ],
            columns=4,
        )

        deck.image(
            FIGURES_DIR / "07_sisdr_scatter.png",
            border="black",
            caption="Todas as 2.000 amostras de teste ficaram acima da diagonal y = x (mínimo +0,17 dB, mediana +9,19 dB)",
        )

        deck.styled_table(
            {
                "Métrica": [
                    "SI-SDR (dB) ↑",
                    "SNR (dB) ↑",
                    "LSD (dB) ↓",
                    "STOI (0–1) ↑",
                    "PESQ (-0,5 a 4,5) ↑",
                ],
                "Ruidoso (Antes)": [
                    f"{sisdr['in']:.2f}",
                    f"{snr['in']:.2f}",
                    f"{lsd['in']:.2f}",
                    f"{stoi['in']:.3f}",
                    f"{pesq['in']:.2f}",
                ],
                "Denoised (Depois)": [
                    f"{sisdr['out']:.2f}",
                    f"{snr['out']:.2f}",
                    f"{lsd['out']:.2f}",
                    f"{stoi['out']:.3f}",
                    f"{pesq['out']:.2f}",
                ],
                "Ganho (Δ)": [
                    f"+{sisdr['delta']:.2f} dB",
                    f"+{snr['delta']:.2f} dB",
                    f"{lsd['delta']:.2f} dB",
                    f"+{stoi['delta']:.3f}",
                    f"+{pesq['delta']:.2f}",
                ],
                "Amostras": [
                    f"{sisdr['n']:,}".replace(",", "."),
                    f"{snr['n']:,}".replace(",", "."),
                    f"{lsd['n']:,}".replace(",", "."),
                    str(stoi["n"]),
                    str(pesq["n"]),
                ],
            },
            highlights={
                ("Ganho (Δ)", 0): _cell_badge(f"+{sisdr['delta']:.2f} dB", "10x MENOS RUÍDO", HighlightLevel.HIGH),
                ("Ganho (Δ)", 2): _cell_badge(f"{lsd['delta']:.2f} dB", "-60% ERRO", HighlightLevel.INFO),
                ("Ganho (Δ)", 4): _cell_badge(f"+{pesq['delta']:.2f}", "RUIM → BOA", HighlightLevel.HIGH),
            },
        )

        deck.topic("6.1 ) Desempenho por Tipo de Ruído e Gênero")
        deck.split_slide(
            "Ganho Por Tipo de Ruído",
            (
                "A facilidade de limpar um áudio depende de onde o ruído mora no "
                "espectrograma. Quando ele fica nos graves (brown) ou em linhas "
                "estreitas (hum), a U-Net separa a interferência com folga. Já o "
                "ruído rosa (pink) ocupa exatamente as mesmas frequências da fala "
                "sendo o cenário mais desafiador, mas ainda com ganho expressivo de "
                "clareza (+1,44 no PESQ)."
            ),
            media="ab_testing_animated.svg",
            media_position="left",
            media_vertical_align="center",
        )

        deck.image(
            FIGURES_DIR / "04_noise_types.png",
            border="black",
            caption="Ganho médio (ΔSI-SDR e ΔSNR) por tipo de ruído no conjunto de teste",
        )

        by_noise = test_summary["by_noise_type"]
        deck.styled_table(
            {
                "Tipo de Ruído": ["brown", "hum", "white", "pink"],
                "ΔSI-SDR": [
                    f"+{by_noise['brown']['sisdr']['delta']:.2f} dB",
                    f"+{by_noise['hum']['sisdr']['delta']:.2f} dB",
                    f"+{by_noise['white']['sisdr']['delta']:.2f} dB",
                    f"+{by_noise['pink']['sisdr']['delta']:.2f} dB",
                ],
                "PESQ (Antes → Depois)": [
                    f"{by_noise['brown']['pesq']['in']:.2f} → {by_noise['brown']['pesq']['out']:.2f}",
                    f"{by_noise['hum']['pesq']['in']:.2f} → {by_noise['hum']['pesq']['out']:.2f}",
                    f"{by_noise['white']['pesq']['in']:.2f} → {by_noise['white']['pesq']['out']:.2f}",
                    f"{by_noise['pink']['pesq']['in']:.2f} → {by_noise['pink']['pesq']['out']:.2f}",
                ],
                "O que explica esse comportamento": [
                    "Energia concentrada nos graves; a U-Net limpa quase tudo sem tocar na voz",
                    "Maior salto de conforto (+1,80 em PESQ): a máscara apaga as 3 linhas do zumbido",
                    "Maior queda de erro espectral (-1,73 dB em LSD) ao limpar o chiado agudo",
                    "Imita o formato da fala humana, fisicamente mais difícil, ainda entrega +1,44 PESQ",
                ],
            },
            highlights={
                ("PESQ (Antes → Depois)", 1): _cell_badge(
                    f"{by_noise['hum']['pesq']['in']:.2f} → {by_noise['hum']['pesq']['out']:.2f}",
                    "SALTO +1,80",
                    HighlightLevel.HIGH,
                ),
            },
        )

        deck.split_slide(
            "Equidade Entre Vozes entre Gêneros",
            (
                "O modelo generaliza de forma equilibrada: a inteligibilidade final "
                "(STOI) empata em 0,885 para vozes femininas e 0,884 para masculinas. "
                "A pequena vantagem de +1,68 dB no ganho para vozes femininas acontece "
                "porque a voz masculina tem frequência mais grave, ficando mais perto "
                "da região do zumbido (hum) e do ruído marrom."
            ),
            media="team_collaboration.png",
            media_position="right",
            media_vertical_align="center",
        )

        deck.image(
            FIGURES_DIR / "05_gender_boxplot.png",
            border="black",
            caption="Distribuição de ΔSI-SDR por gênero: desempenho consistente sem viés severo",
        )

        deck.divider()

        # =====================================================================
        # Seção 06: Inspeção Visual e Auditiva (Antes vs. Depois)
        # =====================================================================
        deck.split_slide(
            "Inspeção Visual e Auditiva",
            (
                "Enxergando a máscara da U-Net em ação e ouvindo o resultado real "
                "no cenário mais difícil do estudo: ruído rosa a 5 dB."
            ),
            media="discovery_analytics_animated.svg",
            media_position="right",
            media_vertical_align="center",
            kicker="Áudio & Espectrograma",
        )

        deck.divider()

        deck.topic("07 ) Ouvindo a Diferença na Prática")

        deck.split_slide(
            "...",
            (
                "Abaixo estão duas gravações reais do conjunto de teste, da locutora "
                "<code>Anesia_F040</code>, que nunca foi ouvida durante o treino, contaminadas "
                "com ruído rosa a 5 dB. Use o player para alternar entre o áudio original, "
                "o ruidoso e o resultado limpo pela U-Net."
            ),
            media="team_collaboration.png",
            media_position="right",
            media_vertical_align="center",
        )

        deck.audio_playlist(
            [
                AudioTrack(
                    AUDIOS_DIR / "sample_0_noisy.wav",
                    title="1. Ruidoso (Entrada — Ruído Rosa a 5 dB)",
                    subtitle="O que a rede neural recebe na entrada",
                    caption="Forte ruído de fundo misturado diretamente com a fala.",
                ),
                AudioTrack(
                    AUDIOS_DIR / "sample_0_denoised.wav",
                    title="2. Denoised (Saída da U-Net 2D)",
                    subtitle="Áudio filtrado pela máscara suave (IRM)",
                    caption="Fundo limpo preservando o timbre natural e a clareza das palavras.",
                ),
                AudioTrack(
                    AUDIOS_DIR / "sample_0_clean.wav",
                    title="3. Limpo (Referência Original)",
                    subtitle="Gravação original do corpus CETUC",
                    caption="Base de referência para comparação auditiva.",
                ),
            ],
            title="Amostra 0 — Teste com Ruído Rosa (5 dB)",
            kicker="Player Editorial",
        )

        deck.audio_playlist(
            [
                AudioTrack(
                    AUDIOS_DIR / "sample_1_noisy.wav",
                    title="1. Ruidoso (Entrada — Ruído Rosa a 5 dB)",
                    subtitle="Segunda frase de validação auditiva",
                    caption="Chiado contínuo sobrepondo a fala.",
                ),
                AudioTrack(
                    AUDIOS_DIR / "sample_1_denoised.wav",
                    title="2. Denoised (Saída da U-Net 2D)",
                    subtitle="Áudio filtrado pela máscara suave (IRM)",
                    caption="Redução imediata do ruído sem voz robótica.",
                ),
                AudioTrack(
                    AUDIOS_DIR / "sample_1_clean.wav",
                    title="3. Limpo (Referência Original)",
                    subtitle="Gravação original do corpus CETUC",
                    caption="Base de referência para comparação auditiva.",
                ),
            ],
            title="Amostra 1 — Teste com Ruído Rosa (5 dB)",
            kicker="Player Editorial",
        )

        deck.split_slide(
            "Enxergando o Espectrograma",
            (
                "Nos mapas abaixo, referentes à Amostra 0, dá para ver exatamente como o "
                "modelo atua: enquanto o áudio ruidoso tem o fundo todo preenchido pela "
                "energia do ruído, a máscara gerada pela U-Net usa regiões escuras para "
                "indicar onde o som foi silenciado e linhas claras para mostrar onde a voz "
                "foi preservada."
            ),
            media="team_collaboration.png",
            media_position="right",
            media_vertical_align="center",
        )

        deck.image_gallery(
            [
                (
                    UNIT_FIGURES_DIR / "06_sample_0_triplet" / "01_waveform_limpo.png",
                ),
                (
                    UNIT_FIGURES_DIR / "06_sample_0_triplet" / "02_waveform_ruidoso.png",
                ),
                (
                    UNIT_FIGURES_DIR / "06_sample_0_triplet" / "03_waveform_denoised.png",
                ),
                (
                    UNIT_FIGURES_DIR / "06_sample_0_triplet" / "04_waveform_erro_residual.png",
                ),
            ],
            columns=2,
            bordered=True,
        )

        deck.image_gallery(
            [
                (
                    UNIT_FIGURES_DIR / "06_sample_0_triplet" / "05_espectrograma_limpo.png",
                ),
                (
                    UNIT_FIGURES_DIR / "06_sample_0_triplet" / "06_espectrograma_ruidoso.png",
                ),
                (
                    UNIT_FIGURES_DIR / "06_sample_0_triplet" / "07_espectrograma_denoised.png",
                ),
                (
                    UNIT_FIGURES_DIR / "06_sample_0_triplet" / "08_mascara_predita_unet.png",
                ),
            ],
            columns=2,
            bordered=True,
        )

        deck.divider()


if __name__ == "__main__":
    main()
