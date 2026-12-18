"""Publication labels, plot styling and explicit output destinations."""
from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib.pyplot as plt
import pandas as pd

BLUE = '#1f77b4'        # primary series
LIGHT_BLUE = '#7cb5d8'  # secondary shade of the primary channel (blend segments)
ORANGE = '#ff7f0e'      # secondary series (admitted alpha, claimed quantities)
GRAY = '#7f7f7f'        # auxiliary: whiskers, reference lines, annotations

DPI = 220


def factor_label(factor: str) -> str:
    """manuscript spelling of a factor name: 'Fx' prints as 'FX'."""
    return 'FX' if factor == 'Fx' else factor


def factor_labels(factors: Sequence[str]) -> List[str]:
    """manuscript spellings for a factor sequence, order preserved."""
    return [factor_label(f) for f in factors]


def sleeve_labels(assets: pd.DataFrame) -> pd.Series:
    """per-ticker sleeve names in snapshot order, for axis ticks."""
    if 'sleeve' not in assets.columns:
        raise ValueError(f"assets frame carries no 'sleeve' column, got {list(assets.columns)!r}")
    return assets['sleeve']


def class_boundaries(assets: pd.DataFrame) -> List[int]:
    """positional indices where the asset class changes, for separator lines."""
    classes = list(assets['asset_class'])
    return [i for i in range(1, len(classes)) if classes[i] != classes[i - 1]]


def style_axis(ax: plt.Axes,
               grid_axis: str = 'x',           # 'x', 'y', or 'both'
               fontsize: int = 9,
               ) -> None:
    """manuscript axis furniture: no top/right spine, light grid behind the data."""
    for spine in ('top', 'right'):
        ax.spines[spine].set_visible(False)
    ax.grid(axis=grid_axis, color='0.9', lw=0.7, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=fontsize)


def save_figure(fig: plt.Figure,
                file_name: str,                            # exact manuscript filename, case included
                local_path: Path,
                ) -> Path:
    """write one figure at manuscript resolution and return its path."""
    folder = Path(local_path)
    folder.mkdir(parents=True, exist_ok=True)
    file_path = folder / file_name
    fig.savefig(file_path, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    print(f"figure written: {file_path}")
    return file_path


def write_fragment(lines: List[str],
                   file_name: str,
                   local_path: Path,
                   ) -> Path:
    """write one drop-in tex fragment and return its path."""
    folder = Path(local_path)
    folder.mkdir(parents=True, exist_ok=True)
    file_path = folder / file_name
    file_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(f"tex fragment written: {file_path}")
    return file_path

LATEX_ESCAPES: Dict[str, str] = {'%': r'\%', '&': r'\&', '_': r'\_'}


def tex_escape(text: str) -> str:
    """escape the three LaTeX-special characters that occur in sleeve and factor names."""
    for raw, escaped in LATEX_ESCAPES.items():
        text = text.replace(raw, escaped)
    return text


def tex_number(text: str) -> str:
    """a printed number as a tex table cell: no percent sign, math-mode minus, unsigned zero.

    The unit moves to the column header of the manuscript table, so the percent sign is
    dropped without rescaling: '4.9%' -> '4.9', '-0.3%' -> '$-0.3$', '-0.00' -> '0.00',
    '' -> '' (blank cell).
    """
    number = text.rstrip('%')
    if number.startswith('-') and float(number) == 0.0:
        number = number[1:]
    return f"${number}$" if number.startswith('-') else number


def write_rows(rows: List[str],
               header: List[str],
               file_name: str,
               output_dir: Path
               ) -> Path:
    """Write one row fragment with its provenance header, CRLF line ends as the other fragments."""
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / file_name
    path.write_bytes('\r\n'.join(header + rows + ['']).encode('utf-8'))
    return path
