"""Ponto de entrada da apresentação StDenoiser."""

from __future__ import annotations

from pathlib import Path

from sections.overview import OverviewSection

from stnotes import Presentation, PresentationTheme, get_editorial_assets_dir

ASSETS_DIR = get_editorial_assets_dir()
DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def main() -> None:
    with Presentation(
        title='StDenoiser',
        assets_dir=ASSETS_DIR,
        auto_number=False,
        brand_label='StDenoiser',
        paginated=False,
        show_toc=True,
        theme=PresentationTheme.editorial(),
    ) as deck:
        deck.cover(
            title='StDenoiser',
            subtitle="Apresentação técnica construída em Python com StNotes",
            author='andre',
            image="discovery_analytics.svg",
            image_position="right",
        )

        deck.split_slide(
            "Visão Geral",
            "Este projeto já vem configurado com tema claro nativo, sumário lateral "
            "e estrutura modular pronta para crescer.",
            media="coverage_workspace.svg" if (ASSETS_DIR / "coverage_workspace.svg").exists() else None,
            media_position="right",
            kicker="Introdução",
        )
        
        deck.image(DATA_DIR / "figuras" / "01_eda_overview.png", border="black")

        deck.add_section(OverviewSection())


if __name__ == "__main__":
    main()
