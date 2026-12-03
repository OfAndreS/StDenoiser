"""Seção inicial modularizada usando `SlideSection`."""

from __future__ import annotations

from stnotes import Presentation, SlideSection


class OverviewSection(SlideSection):
    """Exemplo de seção reutilizável para organizar tópicos da apresentação."""

    title = "Estrutura e Componentes"

    def render(self, presentation: Presentation) -> None:
        presentation.paragraph(
            "Separe cada grande tópico em sua própria classe `SlideSection` para manter "
            "a apresentação organizada e fácil de evoluir."
        )
        presentation.bullets(
            [
                "Tipografia editorial e tema claro padronizados via `PresentationTheme`.",
                "Diagramas Mermaid, blocos de código, tabelas e componentes interativos.",
                "Player de áudio editorial integrado com `deck.audio(...)`.",
            ]
        )
        presentation.mermaid(
            """
            graph LR
                A[app.py] --> B[Presentation]
                B --> C[SlideSection]
                C --> D[Slides no Streamlit]
            """,
            caption="Fluxo base de uma apresentação modular com StNotes",
        )
        presentation.callout(
            "Edite `src/sections/overview.py` ou crie novas classes em `src/sections/`.",
            title="Próximo passo",
            variant="info",
        )
