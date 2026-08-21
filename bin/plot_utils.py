#!/usr/bin/env python3
"""
Shared plotting utilities for publication figures.
Provides consistent styling, color palettes, and figure export helpers.
"""

import matplotlib.pyplot as plt
import pandas as pd
from typing import List


# =============================================================================
# Large-file loading
# =============================================================================

def read_tsv_chunked(path, usecols, dtype=None, chunksize=1_000_000, row_filter=None):
    """Stream a gzipped TSV in chunks, keeping only usecols (and optionally only
    rows matching row_filter) so multi-GB files like label_results.tsv.gz don't
    OOM the process when read whole.

    row_filter, if given, takes a chunk DataFrame and returns a boolean mask.
    """
    parts = []
    for chunk in pd.read_csv(
        path, sep='\t', usecols=usecols, dtype=dtype, chunksize=chunksize,
        na_values=["None", ""],
    ):
        if row_filter is not None:
            chunk = chunk[row_filter(chunk)]
        if not chunk.empty:
            parts.append(chunk.copy())
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=usecols)


# =============================================================================
# Color Palettes
# =============================================================================

METHOD_COLORS = {
    'scvi_rf':  '#1f77b4',   # Blue
    'scvi_knn': '#2ca02c',   # Green
    'seurat':   '#ff7f0e',   # Orange
}

# Taxonomy level ordering (finest to coarsest)
KEY_ORDER = ['subclass', 'class', 'family', 'global']

# Method display names
METHOD_NAMES = {
    'scvi_rf':  'scVI RF',
    'scvi_knn': 'scVI kNN',
    'seurat':   'Seurat',
}


# =============================================================================
# Publication Style Settings
# =============================================================================

def set_pub_style():
    """
    Set matplotlib parameters for publication-quality figures.
    Uses Arial/Helvetica font, appropriate sizing, and minimal chartjunk.
    """
    plt.rcParams.update({
        # Font settings
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
        'font.size': 20,

        # Axes settings
        'axes.linewidth': 0.8,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.labelsize': 20,
        'axes.titlesize': 20,
        'axes.titleweight': 'bold',

        # Tick settings
        'xtick.labelsize': 20,
        'ytick.labelsize': 20,
        'xtick.major.width': 0.8,
        'ytick.major.width': 0.8,
        'xtick.major.size': 4,
        'ytick.major.size': 4,

        # Legend settings
        'legend.fontsize': 20,
        'legend.frameon': False,

        # Line settings
        'lines.linewidth': 1.5,

        # Figure settings
        'figure.dpi': 150,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.1,

        # PDF/SVG export
        'pdf.fonttype': 42,  # TrueType fonts
        'ps.fonttype': 42,
    })


# =============================================================================
# Figure Size Constants (in mm, converted to inches)
# =============================================================================

MM_TO_INCH = 1 / 25.4

# Full page width
FULL_WIDTH = 180 * MM_TO_INCH  # ~7.1 inches

# Standard height
STANDARD_HEIGHT = 150 * MM_TO_INCH  # ~5.9 inches


# =============================================================================
# Figure Export
# =============================================================================

def save_figure(fig: plt.Figure, filename: str, formats: List[str] = ['pdf', 'png'],
               dpi: int = 300):
    """
    Save figure in multiple formats.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure to save
    filename : str
        Base filename (without extension)
    formats : list
        List of formats to save ('pdf', 'png', 'svg')
    dpi : int
        DPI for raster formats
    """
    for fmt in formats:
        fig.savefig(f"{filename}.{fmt}", format=fmt, dpi=dpi, bbox_inches='tight')
