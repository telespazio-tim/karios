# -*- coding: utf-8 -*-
# Copyright (c) 2026 Telespazio France.
#
# This file is part of KARIOS.
# See https://github.com/telespazio-tim/karios for further info.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Module to generate HTML reports for KARIOS results."""

from __future__ import annotations

import base64
import datetime
import html
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Optional
from urllib.parse import quote

from karios.accuracy_analysis.accuracy_statistics import ce_label
from karios.accuracy_analysis.quality_control import percent
from karios.report.chip_service import chip_dir_names

if TYPE_CHECKING:
    from karios.api.config import RuntimeConfiguration
    from karios.api.core import AccuracyAnalysis, MatchResult, ReportPaths
    from karios.core.configuration import ProcessingConfiguration

logger = logging.getLogger(__name__)


def _text(value) -> str:
    """`value` escaped for HTML text and quoted attributes.

    File names, the title prefix and configuration values come from the user:
    a file named `<svg onload=...>.tif` would otherwise run in the report.
    """
    return html.escape(str(value), quote=True)


def _url(*segments) -> str:
    """Relative URL of path `segments`, each percent-encoded, escaped for an attribute."""
    return html.escape("/".join(quote(str(segment)) for segment in segments), quote=True)


# Branding assets shipped alongside this module, inlined into the report pages
# as data URIs so each page stands on its own without sidecar files.
_ASSET_MIME_TYPES = {
    ".png": "image/png",
    ".svg": "image/svg+xml",
    ".webp": "image/webp",
}

_BANNER_ASSET = "karios_index_banner.webp"
_FOOTER_LOGO_ASSET = "footer_logo.svg"

# Placeholder in CSS_STYLES, substituted with the footer logo data URI. CSS_STYLES
# is passed as a format *value*, so it cannot itself carry a `{}` format field.
_FOOTER_LOGO_URI_TOKEN = "__FOOTER_LOGO_URI__"
_FOOTER_LOGO_CSS_DECLARATION = f"background-image: url('{_FOOTER_LOGO_URI_TOKEN}');\n"


def _asset_data_uri(asset_name: str) -> str | None:
    """Encode a branding asset shipped with this module as a base64 data URI.

    Args:
        asset_name: file name of the asset, relative to this module directory.

    Returns:
        str|None: the `data:` URI, None if the asset is missing or unsupported.
            Never raises: a report is still worth generating without branding.
    """
    asset_path = Path(__file__).parent / asset_name

    mime_type = _ASSET_MIME_TYPES.get(asset_path.suffix.lower())
    if mime_type is None:
        logger.warning("Cannot inline report asset of unknown type %s", asset_path)
        return None

    try:
        asset_bytes = asset_path.read_bytes()
    except OSError as error:
        logger.warning("Report asset %s not available: %s", asset_path, error)
        return None

    return f"data:{mime_type};base64,{base64.b64encode(asset_bytes).decode('ascii')}"


def _build_css_styles() -> str:
    """Return the report CSS with the footer logo inlined as a data URI."""
    footer_logo_uri = _asset_data_uri(_FOOTER_LOGO_ASSET)
    if footer_logo_uri is None:
        # Drop the declaration rather than emit an empty url(), which browsers
        # resolve against the page itself.
        return CSS_STYLES.replace(_FOOTER_LOGO_CSS_DECLARATION, "")

    return CSS_STYLES.replace(_FOOTER_LOGO_URI_TOKEN, footer_logo_uri)


def _build_header_banner_html() -> str:
    """Return the header banner `img` tag, empty if the banner is unavailable."""
    banner_uri = _asset_data_uri(_BANNER_ASSET)
    if banner_uri is None:
        return ""

    return f'<img src="{banner_uri}" alt="KARIOS Banner" class="header-banner">'


CSS_STYLES = """
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            line-height: 1.6;
            color: #333;
            max-width: 1200px;
            margin: 0 auto;
            padding: 20px;
            background-color: #f4f7f6;
        }
        header {
            background-color: #2c3e50;
            color: white;
            padding: 0;
            border-radius: 8px 8px 0 0;
            margin-bottom: 20px;
            overflow: hidden;
            position: relative;
        }
        .header-banner {
            width: 100%;
            display: block;
        }
        .header-content {
            padding: 20px;
            background: rgba(255, 255, 255, 0.8);
            position: absolute;
            bottom: 0;
            width: 100%;
        }
        h1, h2, h3 {
            margin-top: 0;
        }
        .section {
            background: white;
            padding: 20px;
            margin-bottom: 20px;
            border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }
        .grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
            gap: 20px;
        }
        table {
            width: 100%;
            border-collapse: collapse;
            margin-bottom: 20px;
        }
        th, td {
            text-align: left;
            padding: 12px;
            border-bottom: 1px solid #ddd;
        }
        th {
            background-color: #f8f9fa;
        }
        .image-container {
            text-align: center;
            margin-top: 20px;
        }
        .image-container img {
            max-width: 100%;
            height: auto;
            border-radius: 4px;
            box-shadow: 0 1px 3px rgba(0,0,0,0.2);
        }
        .image-title {
            font-weight: bold;
            margin-top: 10px;
            display: block;
        }
        .stats-card {
            background: #e9ecef;
            padding: 15px;
            border-radius: 6px;
            border-left: 5px solid #2c3e50;
        }
        .badge {
            display: inline-block;
            padding: 4px 12px;
            border-radius: 12px;
            font-weight: bold;
            text-transform: uppercase;
            color: #fff;
            background: #6c757d;
        }
        .badge-reliable { background: #2e7d32; }
        .badge-doubtful { background: #b26a00; }
        .badge-unreliable { background: #c62828; }
        .quality-reasons {
            margin: 0;
            padding-left: 20px;
        }
        .footer {
            text-align: center;
            font-size: 0.9em;
            color: #333;
            margin-top: 40px;
            padding: 80px 20px;
            border-top: 1px solid #ddd;
            background-image: url('__FOOTER_LOGO_URI__');
            background-repeat: no-repeat;
            background-position: center;
            background-size: 200px;
            background-color: rgba(255, 255, 255, 0.85);
            background-blend-mode: lighten;
        }
        .links {
            margin-top: 10px;
        }
        .links a {
            color: #3498db;
            text-decoration: none;
            margin: 0 10px;
        }
        .links a:hover {
            text-decoration: underline;
        }
        .nav {
            display: flex;
            background: #2c3e50;
            padding: 10px 20px;
            margin-bottom: 20px;
            border-radius: 4px;
        }
        .nav a {
            color: white;
            text-decoration: none;
            margin-right: 20px;
            font-weight: bold;
            padding: 5px 10px;
            border-radius: 4px;
        }
        .nav a.active {
            background: #34495e;
            color: #3498db;
        }
        .nav a:hover {
            background: #34495e;
        }
        .chips-grid {
            display: flex;
            flex-wrap: wrap;
            gap: 12px;
            margin-top: 16px;
        }
        .chip-pair {
            border: 1px solid #ddd;
            border-radius: 6px;
            padding: 8px;
            background: #fafafa;
        }
        .chip-label {
            font-size: 0.72em;
            color: #888;
            margin-bottom: 4px;
            font-weight: bold;
        }
        .chip-info {
            font-size: 0.7em;
            color: #666;
            margin-bottom: 6px;
            display: flex;
            gap: 10px;
        }
        .chip-info-label { color: #aaa; }
        .chip-info-value { font-weight: bold; color: #333; }
        .chip-row {
            display: flex;
            gap: 4px;
            margin-bottom: 4px;
        }
        .chip-col { text-align: center; }
        .chip-sublabel {
            font-size: 0.65em;
            color: #aaa;
            margin-bottom: 2px;
        }
        .chip-img-wrap {
            position: relative;
            display: inline-block;
            line-height: 0;
        }
        .chip-img-wrap img {
            width: 114px;
            height: 114px;
            image-rendering: pixelated;
            display: block;
            border: 1px solid #ccc;
        }
        .chip-sprite {
            width: 114px;
            height: 114px;
            display: inline-block;
            border: 1px solid #ccc;
            background-repeat: no-repeat;
            background-size: auto 114px;
            image-rendering: pixelated;
        }
        .sort-bar {
            display: flex;
            align-items: center;
            gap: 8px;
            margin-bottom: 12px;
            flex-wrap: wrap;
        }
        .sort-bar-label {
            font-size: 0.85em;
            color: #666;
            font-weight: bold;
        }
        .sort-btn {
            padding: 4px 12px;
            border: 1px solid #ccc;
            border-radius: 4px;
            background: #f8f9fa;
            cursor: pointer;
            font-size: 0.82em;
            color: #444;
        }
        .sort-btn:hover { background: #e2e6ea; }
        .sort-btn.active { background: #2c3e50; color: white; border-color: #2c3e50; }
        details.config-details > summary {
            cursor: pointer;
            font-size: 1.17em;
            font-weight: bold;
            margin-bottom: 12px;
            padding: 4px 0;
            list-style: revert;
        }
        details.config-details > summary:hover { color: #2c3e50; }
        details.config-details[open] > summary { margin-bottom: 16px; }
        .config-section-header {
            background-color: #eef2f5;
            font-size: 0.85em;
            color: #555;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }
"""

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>KARIOS Processing Report</title>
    <style>
        {css_styles}
    </style>
</head>
<body>
    <header>
        {header_banner_html}
    </header>

    <nav class="nav">
        {nav_links}
    </nav>

    <div class="section">
        <h1>KARIOS Processing Report</h1>
        <h3>Input Images</h3>
        <table>
            <tr><th>Monitored</th><td>{monitored_image}</td></tr>
            <tr><th>Reference</th><td>{reference_image}</td></tr>
            <tr><th>Mask</th><td>{mask_file}</td></tr>
            <tr><th>DEM</th><td>{dem_file}</td></tr>
        </table>
        <details class="config-details">
            <summary>Configuration</summary>
            <table>
                {config_rows_html}
            </table>
        </details>
        <p>Generated on {generation_date}</p>
    </div>

    <div class="section">
        <h2>Accuracy Results</h2>
        <div class="grid">
            <div class="stats-card">
                <h3>Statistical Summary</h3>
                <table>
                    <tr><th>Matched Points</th><td>{matched_points}</td></tr>
                    <tr><th>Valid Pixels</th><td>{valid_pixels} / {total_pixels} ({valid_percent}%)</td></tr>
                    <tr><th>Mean X</th><td>{mean_x} pixels</td></tr>
                    <tr><th>Mean Y</th><td>{mean_y} pixels</td></tr>
                    <tr><th>Std Dev X</th><td>{std_x} pixels</td></tr>
                    <tr><th>Std Dev Y</th><td>{std_y} pixels</td></tr>
                    {ce_rows_html}
                </table>
            </div>
            {quality_card_html}
        </div>
    </div>

    <div class="section">
        <h2>Visualizations</h2>
        <div class="image-container">
            <span class="image-title">01 - Overview</span>
            <img src="{overview_plot}" alt="Overview Plot">
        </div>
        <div class="grid">
            <div class="image-container">
                <span class="image-title">02 - DX Shift</span>
                <img src="{dx_plot}" alt="DX Plot">
            </div>
            <div class="image-container">
                <span class="image-title">03 - DY Shift</span>
                <img src="{dy_plot}" alt="DY Plot">
            </div>
        </div>
        <div class="image-container">
            <span class="image-title">04 - Circular Error (CE)</span>
            <img src="{ce_plot}" alt="CE Plot">
        </div>
        {dem_plots_html}
        {coverage_plot_html}
    </div>

    <div class="footer">
        <p>KARIOS - KLT-based Algorithm for Registration of Images from Observing Systems</p>
        <div class="links">
            <a href="https://telespazio-tim.github.io/karios" target="_blank">Website</a> |
            <a href="https://github.com/telespazio-tim/karios" target="_blank">GitHub Repository</a>
        </div>
    </div>
</body>
</html>
"""

PRODUCTS_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>KARIOS Products - {title_prefix}</title>
    <style>
        {css_styles}
    </style>
</head>
<body>
    <header>
        {header_banner_html}
    </header>

    <nav class="nav">
        {nav_links}
    </nav>

    <div class="section">
        <h1>Optional Output Files</h1>
        <p>The following products were generated during processing:</p>
        <table>
            <thead>
                <tr>
                    <th>Product Type</th>
                    <th>File Name</th>
                    <th>Actions</th>
                </tr>
            </thead>
            <tbody>
                {products_rows}
            </tbody>
        </table>
    </div>

    <div class="footer">
        <p>KARIOS - KLT-based Algorithm for Registration of Images from Observing Systems</p>
        <div class="links">
            <a href="https://telespazio-tim.github.io/karios" target="_blank">Website</a> |
            <a href="https://github.com/telespazio-tim/karios" target="_blank">GitHub Repository</a>
        </div>
    </div>
</body>
</html>
"""

# Page showing one comparison image of both inputs: the mosaic or the overlay
IMAGE_PAGE_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>KARIOS {page_title} - {title_prefix}</title>
    <style>
        {css_styles}
    </style>
</head>
<body>
    <header>
        {header_banner_html}
    </header>

    <nav class="nav">
        {nav_links}
    </nav>

    <div class="section">
        <h1>{page_title}</h1>
        <p>{description} Click the image to open it at native resolution.</p>
        <table>
            <tr><th>Monitored</th><td>{monitored_image}</td></tr>
            <tr><th>Reference</th><td>{reference_image}</td></tr>
        </table>
        <div class="image-container">
            <a href="{image}" target="_blank"><img src="{image}" alt="{page_title}"></a>
        </div>
    </div>

    <div class="footer">
        <p>KARIOS - KLT-based Algorithm for Registration of Images from Observing Systems</p>
        <div class="links">
            <a href="https://telespazio-tim.github.io/karios" target="_blank">Website</a> |
            <a href="https://github.com/telespazio-tim/karios" target="_blank">GitHub Repository</a>
        </div>
    </div>
</body>
</html>
"""

CHIPS_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>KARIOS Key Point Image Chips - {title_prefix}</title>
    <style>
        {css_styles}
    </style>
</head>
<body>
    <header>
        {header_banner_html}
    </header>

    <nav class="nav">
        {nav_links}
    </nav>

    <div class="section">
        <h1>Key Point Image Chips</h1>
        <p>Visual verification chips for selected key points. Each pair shows reference (left) and monitored (right).</p>
        <div class="grid">
            <div class="stats-card">
                <h3>VRT Files</h3>
                <p>Open in QGIS to see all chips mosaicked:</p>
                <ul>{chips_vrt_links}</ul>
            </div>
            <div class="stats-card">
                <h3>CSV</h3>
                <p><a href="chips/chips.csv">chips.csv</a> — full list of selected key points</p>
            </div>
        </div>
    </div>

    {chips_section_html}

    <div class="footer">
        <p>KARIOS - KLT-based Algorithm for Registration of Images from Observing Systems</p>
        <div class="links">
            <a href="https://telespazio-tim.github.io/karios" target="_blank">Website</a> |
            <a href="https://github.com/telespazio-tim/karios" target="_blank">GitHub Repository</a>
        </div>
    </div>
</body>
</html>
"""


_SORT_BAR_HTML = (
    '<div class="sort-bar">'
    '<span class="sort-bar-label">Sort by:</span>'
    '<button class="sort-btn active" data-key="idx" data-label="Chip #">Chip # ↑</button>'
    '<button class="sort-btn" data-key="dist" data-label="Distance">Distance</button>'
    '<button class="sort-btn" data-key="score" data-label="ZNCC">ZNCC</button>'
    '<button class="sort-btn" data-key="nmi" data-label="NMI">NMI</button>'
    "</div>"
)

_SORT_SCRIPT = """<script>
(function () {
    var key = 'idx', dir = 1;
    function updateBtns() {
        document.querySelectorAll('.sort-btn').forEach(function (b) {
            var active = b.dataset.key === key;
            b.classList.toggle('active', active);
            b.textContent = b.dataset.label + (active ? (dir === 1 ? ' ↑' : ' ↓') : '');
        });
    }
    function sort() {
        var grid = document.querySelector('.chips-grid');
        var items = Array.from(grid.children);
        items.sort(function (a, b) {
            var av = parseFloat(a.dataset[key]);
            var bv = parseFloat(b.dataset[key]);
            if (isNaN(av) && isNaN(bv)) return 0;
            if (isNaN(av)) return 1;
            if (isNaN(bv)) return -1;
            return dir * (av - bv);
        });
        items.forEach(function (el) { grid.appendChild(el); });
    }
    document.querySelectorAll('.sort-btn').forEach(function (btn) {
        btn.addEventListener('click', function () {
            if (this.dataset.key === key) { dir *= -1; } else { key = this.dataset.key; dir = 1; }
            updateBtns();
            sort();
        });
    });
}());
</script>"""


class HtmlReportGenerator:
    """Generator for HTML reports."""

    def __init__(
        self,
        output_dir: Path,
        match_result: "MatchResult",
        accuracy_analysis: "AccuracyAnalysis",
        report_paths: "ReportPaths",
        runtime_config: "RuntimeConfiguration",
        dem_file_path: Optional[Path] = None,
        laplacian_polarity_label: Optional[str] = None,
        laplacian_ksize_label: Optional[str] = None,
        processing_config: Optional["ProcessingConfiguration"] = None,
    ):
        self.output_dir = output_dir
        self.match_result = match_result
        self.accuracy_analysis = accuracy_analysis
        self.report_paths = report_paths
        self.runtime_config = runtime_config
        self.dem_file_path = dem_file_path
        self.laplacian_polarity_label = laplacian_polarity_label or "Normal"
        self.laplacian_ksize_label = laplacian_ksize_label or "Unknown"
        self.processing_config = processing_config

    @staticmethod
    def _format_config_value(value) -> str:
        """Render a configuration value for the HTML table."""
        if value is None:
            return "None"
        if isinstance(value, bool):
            return "true" if value else "false"
        if isinstance(value, dict):
            return ", ".join(f"{k}={v}" for k, v in value.items())
        return str(value)

    def _build_ce_rows_html(self) -> str:
        """One <tr> per configured circular error level (CE90, CE95, CE99.7...)."""
        accuracy = self.accuracy_analysis
        # ce is empty when the analysis was built without it (older callers)
        ce = accuracy.ce or {90.0: accuracy.ce90, 95.0: accuracy.ce95}
        return "\n                    ".join(
            f"<tr><th>{_text(ce_label(level))}</th><td>{value:.3f}</td></tr>"
            for level, value in ce.items()
        )

    def _build_quality_card_html(self) -> str:
        """Card with the matching confidence verdict, its indicators and why it is not full."""
        quality = getattr(self.accuracy_analysis, "quality", None)
        if quality is None:
            return (
                '<div class="stats-card"><h3>Matching Confidence</h3>'
                '<span class="badge">not assessed</span></div>'
            )

        zncc = "n/a" if quality.median_zncc is None else f"{quality.median_zncc:.2f}"
        detected = "n/a" if quality.detected_points is None else str(quality.detected_points)
        reasons = "".join(f"<li>{_text(reason)}</li>" for reason in quality.reasons)
        return f"""<div class="stats-card">
                <h3>Matching Confidence</h3>
                <p><span class="badge badge-{_text(quality.verdict)}">{_text(quality.verdict)}</span>
                   confidence {percent(quality.confidence)}</p>
                <table>
                    <tr><th>Median ZNCC</th><td>{zncc}</td></tr>
                    <tr><th>Coherent key points</th><td>{percent(quality.coherent_fraction)}
                        (within 1 px of neighbours)</td></tr>
                    <tr><th>Tracking ratio</th><td>{percent(quality.tracking_ratio, 1)}
                        ({quality.tracked_points} / {detected} corners)</td></tr>
                    <tr><th>Confident key points</th><td>{quality.confident_points} points</td></tr>
                </table>
                {f'<ul class="quality-reasons">{reasons}</ul>' if reasons else ""}
            </div>"""

    # Fields already shown, resolved, in the summary rows above (e.g. "auto"
    # is replaced there by the kernel size/polarity actually selected) - the
    # raw per-section dump below skips them so the same field doesn't appear
    # twice under two different names with two different values.
    _KLT_FIELDS_SHOWN_IN_SUMMARY = frozenset({"laplacian_kernel_size", "laplacian_invert_polarity"})

    def _build_config_rows_html(self) -> str:
        """Build the full set of <tr> rows for the collapsible Configuration table.

        The first rows are the high-level summary (pixel size, large-shift, the
        resolved Laplacian kernel size and polarity, title prefix). Below them,
        every remaining dataclass field from each section of
        processing_configuration is emitted as its own row, grouped by section
        header - except the KLT fields already covered, resolved, above.
        """
        import dataclasses

        rows: list[str] = []

        # Runtime / resolved summary
        pixel_size_label = (
            f"{self.runtime_config.pixel_size} m" if self.runtime_config.pixel_size else "Auto"
        )
        large_shift_label = (
            "Enabled" if self.runtime_config.enable_large_shift_detection else "Disabled"
        )
        coarse_to_fine_label = (
            "Enabled" if self.runtime_config.enable_coarse_to_fine else "Disabled"
        )
        summary_rows = [
            ("Pixel Size", pixel_size_label),
            ("Large Shift Detection", large_shift_label),
            ("Coarse-to-Fine Matching", coarse_to_fine_label),
            ("Laplacian Kernel Size", self.laplacian_ksize_label),
            ("Laplacian Polarity", self.laplacian_polarity_label),
            ("Laplacian Power", f"{self.runtime_config.laplacian_power:.2f}"),
            ("Title Prefix", self.runtime_config.title_prefix or "None"),
        ]
        for label, value in summary_rows:
            rows.append(f"<tr><th>{_text(label)}</th><td>{_text(value)}</td></tr>")

        if self.processing_config is None:
            return "\n".join(rows)

        sections = [
            ("KLT Matching", self.processing_config.klt_configuration),
            (
                "Shift Image Processing",
                self.processing_config.shift_image_processing_configuration,
            ),
            ("Accuracy Analysis", self.processing_config.accuracy_analysis_configuration),
        ]
        for header, section in sections:
            if section is None:
                continue
            rows.append(
                f'<tr class="config-section-header"><th colspan="2">{_text(header)}</th></tr>'
            )
            for field in dataclasses.fields(section):
                if header == "KLT Matching" and field.name in self._KLT_FIELDS_SHOWN_IN_SUMMARY:
                    continue
                value = self._format_config_value(getattr(section, field.name))
                rows.append(f"<tr><th>{_text(field.name)}</th><td>{_text(value)}</td></tr>")

        return "\n                        ".join(rows)

    def _load_chips_data(self) -> dict:
        """Load chips/chips.csv and return a dict keyed by (x0, y0) int tuples."""
        import pandas as pd

        csv_path = self.output_dir / "chips" / "chips.csv"
        if not csv_path.exists():
            return {}
        try:
            df = pd.read_csv(csv_path, sep=";")
            result = {}
            for _, row in df.iterrows():
                key = (int(row["x0"]), int(row["y0"]))
                result[key] = row
            return result
        except Exception as exc:
            logger.warning("Could not load chips.csv: %s", exc)
            return {}

    def _make_crosshair_svg(self, cx: float, cy: float, size: int = 114) -> str:
        """Generate an SVG crosshair at (cx, cy) overlaid on a chip image."""
        outline = "rgba(0,0,0,0)"
        color = "rgba(255,60,60,0)"
        s = size
        lines = (
            f'<line x1="{cx:.1f}" y1="0" x2="{cx:.1f}" y2="{s}" stroke="{outline}" stroke-width="2.5"/>'
            f'<line x1="0" y1="{cy:.1f}" x2="{s}" y2="{cy:.1f}" stroke="{outline}" stroke-width="2.5"/>'
            f'<line x1="{cx:.1f}" y1="0" x2="{cx:.1f}" y2="{s}" stroke="{color}" stroke-width="1"/>'
            f'<line x1="0" y1="{cy:.1f}" x2="{s}" y2="{cy:.1f}" stroke="{color}" stroke-width="1"/>'
        )
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{s}" height="{s}" '
            f'style="position:absolute;top:0;left:0;pointer-events:none;">{lines}</svg>'
        )

    def _build_combined_chips_html(self, ref_name: str, mon_name: str) -> str:
        """Build chip grid backed by sprite PNGs.

        All raw chips for the reference image live in one sprite
        (chips/<ref_name>/sprite.png) and likewise for the monitored image.
        Each card here positions a fixed-size <div> over the right slice via
        background-image / background-position. Crosshair SVGs sit on top.
        """
        import math

        chips_dir = self.output_dir / "chips"
        if not chips_dir.exists():
            return "<p>No chips found.</p>"

        ref_sprite_path = chips_dir / ref_name / "sprite.png"
        mon_sprite_path = chips_dir / mon_name / "sprite.png"
        if not ref_sprite_path.exists() or not mon_sprite_path.exists():
            return "<p>No chip sprites found.</p>"

        rows = list(self._load_chips_data().values())
        rows = [r for r in rows if int(r.get("sprite_idx", -1)) >= 0]
        if not rows:
            return "<p>No chip images found.</p>"
        rows.sort(key=lambda r: int(r["sprite_idx"]))

        has_laplacian = (self.output_dir / "chips_laplacian" / ref_name / "sprite.png").exists()

        CHIP_DISPLAY = 114
        CHIP_SIZE = 57
        SCALE = CHIP_DISPLAY / CHIP_SIZE  # 2.0

        ref_sprite_src = f"chips/{ref_name}/sprite.png"
        mon_sprite_src = f"chips/{mon_name}/sprite.png"
        ref_lap_sprite_src = f"chips_laplacian/{ref_name}/sprite.png"
        mon_lap_sprite_src = f"chips_laplacian/{mon_name}/sprite.png"

        def sprite_col(src: str, sprite_idx: int, sublabel: str, ch_svg: str) -> str:
            offset = -sprite_idx * CHIP_DISPLAY
            style = f"background-image:url({src});" f"background-position:{offset}px 0px;"
            return (
                f'<div class="chip-col">'
                f'<div class="chip-sublabel">{sublabel}</div>'
                f'<div class="chip-img-wrap">'
                f'<div class="chip-sprite" style="{style}"></div>'
                f"{ch_svg}"
                f"</div>"
                f"</div>"
            )

        items = []
        for i, row in enumerate(rows):
            x0, y0 = int(row["x0"]), int(row["y0"])
            sprite_idx = int(row["sprite_idx"])
            dx = float(row.get("dx", 0.0) or 0.0)
            dy = float(row.get("dy", 0.0) or 0.0)

            zncc_raw = row.get("zncc_score")
            try:
                zncc = float(zncc_raw)
                zncc_str = f"{zncc:.3f}" if not math.isnan(zncc) else "N/A"
                score_val = "nan" if math.isnan(zncc) else f"{zncc:.6f}"
            except (TypeError, ValueError):
                zncc_str = "N/A"
                score_val = "nan"

            mi_raw = row.get("mi_score")
            try:
                mi = float(mi_raw)
                mi_str = f"{mi:.3f}" if not math.isnan(mi) else "N/A"
                mi_val = "nan" if math.isnan(mi) else f"{mi:.6f}"
            except (TypeError, ValueError):
                mi_str = "N/A"
                mi_val = "nan"

            dist = dx**2 + dy**2

            ref_cx = CHIP_SIZE / 2 * SCALE  # 57.0
            ref_cy = CHIP_SIZE / 2 * SCALE  # 57.0
            mon_cx = max(2.0, min(CHIP_DISPLAY - 2.0, ref_cx - dx * SCALE))
            mon_cy = max(2.0, min(CHIP_DISPLAY - 2.0, ref_cy - dy * SCALE))

            ref_ch = self._make_crosshair_svg(ref_cx, ref_cy, CHIP_DISPLAY)
            mon_ch = self._make_crosshair_svg(mon_cx, mon_cy, CHIP_DISPLAY)

            raw_row = (
                f'<div class="chip-row">'
                f"{sprite_col(ref_sprite_src, sprite_idx, 'Ref', ref_ch)}"
                f"{sprite_col(mon_sprite_src, sprite_idx, 'Mon', mon_ch)}"
                f"</div>"
            )

            lap_row = ""
            if has_laplacian:
                lap_row = (
                    f'<div class="chip-row">'
                    f"{sprite_col(ref_lap_sprite_src, sprite_idx, 'Ref Laplacian', ref_ch)}"
                    f"{sprite_col(mon_lap_sprite_src, sprite_idx, 'Mon Laplacian', mon_ch)}"
                    f"</div>"
                )

            items.append(
                f'<div class="chip-pair" data-idx="{i}" data-dist="{dist:.4f}" data-score="{score_val}" data-nmi="{mi_val}">'
                f'<div class="chip-label">#{i} ({x0}, {y0})</div>'
                f"{raw_row}{lap_row}"
                f'<div class="chip-info">'
                f'<span><span class="chip-info-label">dx</span> <span class="chip-info-value">{dx:+.2f}</span></span>'
                f'<span><span class="chip-info-label">dy</span> <span class="chip-info-value">{dy:+.2f}</span></span>'
                f'<span><span class="chip-info-label">zncc</span> <span class="chip-info-value">{zncc_str}</span></span>'
                f'<span><span class="chip-info-label">nmi</span> <span class="chip-info-value">{mi_str}</span></span>'
                f"</div>"
                f"</div>"
            )

        grid = f'<div class="chips-grid">{"".join(items)}</div>'
        return _SORT_BAR_HTML + grid + _SORT_SCRIPT

    def generate(self) -> Path:
        """Generate the HTML report file(s)."""
        logger.info("Generating HTML report")

        css_styles = _build_css_styles()
        header_banner_html = _build_header_banner_html()

        # Check for products and chips to build navigation
        has_products = len(self.report_paths.products) > 0
        has_chips = self.runtime_config.generate_kp_chips
        has_mosaic = bool(self.report_paths.mosaic)
        has_overlay = bool(self.report_paths.overlay)

        # Tabs in display order, the pages without content left out
        tabs = [("report.html", "Summary")]
        if has_products:
            tabs.append(("products.html", "Products"))
        if has_mosaic:
            tabs.append(("mosaic.html", "Mosaic"))
        if has_overlay:
            tabs.append(("overlay.html", "Overlay"))
        if has_chips:
            tabs.append(("chips.html", "Chips"))

        def nav_links(active: str) -> str:
            return "\n        ".join(
                (
                    f'<a href="{page}" class="active">{label}</a>'
                    if page == active
                    else f'<a href="{page}">{label}</a>'
                )
                for page, label in tabs
            )

        dem_plots_html = ""
        if self.report_paths.dem_plots:
            dem_plots_html = "<h3>DEM-based Analysis</h3>"
            dem_plots_html += '<div class="grid">'
            for plot_path in self.report_paths.dem_plots:
                relative_path = Path(plot_path).name
                title = (
                    relative_path.replace("dem_", "").replace(".png", "").replace("_", " ").title()
                )
                dem_plots_html += f"""
                <div class="image-container">
                    <span class="image-title">DEM - {_text(title)}</span>
                    <img src="{_url(relative_path)}" alt="{_text(title)} Plot">
                </div>"""
            dem_plots_html += "</div>"

        coverage_plot_html = ""
        if self.report_paths.coverage_plot:
            coverage_plot_html = f"""
                <h3>Key Point Coverage (Debug)</h3>
                <div class="image-container">
                    <span class="image-title">05 - Density &amp; Quality Coverage</span>
                    <img src="{Path(self.report_paths.coverage_plot).name}" alt="Coverage Plot">
                </div>"""

        # 1. Generate Summary Page (report.html)
        summary_content = HTML_TEMPLATE.format(
            css_styles=css_styles,
            header_banner_html=header_banner_html,
            nav_links=nav_links("report.html"),
            generation_date=datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            monitored_image=_text(self.match_result.monitored_image.file_name),
            reference_image=_text(self.match_result.reference_image.file_name),
            mask_file=_text(self.match_result.mask.file_name if self.match_result.mask else "None"),
            dem_file=_text(self.dem_file_path.name if self.dem_file_path else "None"),
            config_rows_html=self._build_config_rows_html(),
            matched_points=len(self.match_result.points),
            valid_pixels=self.accuracy_analysis.valid_pixels,
            total_pixels=self.accuracy_analysis.total_pixels,
            valid_percent=f"{(self.accuracy_analysis.valid_pixels / self.accuracy_analysis.total_pixels * 100):.2f}",
            mean_x=f"{self.accuracy_analysis.mean_x:.3f}",
            mean_y=f"{self.accuracy_analysis.mean_y:.3f}",
            std_x=f"{self.accuracy_analysis.std_x:.3f}",
            std_y=f"{self.accuracy_analysis.std_y:.3f}",
            ce_rows_html=self._build_ce_rows_html(),
            quality_card_html=self._build_quality_card_html(),
            overview_plot=Path(self.report_paths.overview_plot).name,
            dx_plot=Path(self.report_paths.dx_plot).name,
            dy_plot=Path(self.report_paths.dy_plot).name,
            ce_plot=Path(self.report_paths.ce_plot).name,
            dem_plots_html=dem_plots_html,
            coverage_plot_html=coverage_plot_html,
        )

        report_file = self.output_dir / "report.html"
        with open(report_file, "w", encoding="utf-8") as f:
            f.write(summary_content)

        # 2. Generate Products Page if needed
        if has_products:
            products_rows = ""
            for p in self.report_paths.products:
                p_path = Path(p)
                p_name = p_path.name
                p_type = "Vector (GeoJSON)" if p_name.endswith(".json") else "Raster (GeoTIFF)"
                if "mask" in p_name:
                    p_type = "Mask (GeoTIFF)"

                products_rows += f"""
                <tr>
                    <td>{_text(p_type)}</td>
                    <td>{_text(p_name)}</td>
                    <td><a href="{_url(p_name)}" download>Download</a></td>
                </tr>"""

            products_content = PRODUCTS_TEMPLATE.format(
                css_styles=css_styles,
                header_banner_html=header_banner_html,
                title_prefix=_text(self.runtime_config.title_prefix or "KARIOS"),
                nav_links=nav_links("products.html"),
                products_rows=products_rows,
            )
            with open(self.output_dir / "products.html", "w", encoding="utf-8") as f:
                f.write(products_content)

        # 3. Generate Mosaic and Overlay Pages if needed
        image_pages = [
            (
                has_mosaic,
                "mosaic.html",
                "Mosaic",
                self.report_paths.mosaic,
                "Checkerboard of the reference (blue, top left tile) and monitored (red) "
                "images, each histogram equalized. "
                "Misregistration shows as features broken at the tile edges.",
            ),
            (
                has_overlay,
                "overlay.html",
                "Overlay",
                self.report_paths.overlay,
                "Overlay of the monitored image, in red, and the reference image, in cyan, "
                "each histogram equalized: aligned features are gray. "
                "Misregistration shows as red and cyan fringes along the features.",
            ),
        ]
        for enabled, page, page_title, image, description in image_pages:
            if not enabled:
                continue
            page_content = IMAGE_PAGE_TEMPLATE.format(
                css_styles=css_styles,
                header_banner_html=header_banner_html,
                title_prefix=_text(self.runtime_config.title_prefix or "KARIOS"),
                nav_links=nav_links(page),
                page_title=page_title,
                monitored_image=_text(self.match_result.monitored_image.file_name),
                reference_image=_text(self.match_result.reference_image.file_name),
                image=_url(Path(image).name),
                description=description,
            )
            with open(self.output_dir / page, "w", encoding="utf-8") as f:
                f.write(page_content)

        # 4. Generate Chips Page if needed
        if has_chips:
            mon_name, ref_name = chip_dir_names(
                self.match_result.monitored_image.file_name,
                self.match_result.reference_image.file_name,
            )

            mon_vrt = _url("chips", mon_name, "monitored_chips.vrt")
            ref_vrt = _url("chips", ref_name, "reference_chips.vrt")
            chips_vrt_links = f'<li><a href="{mon_vrt}">Monitored Chips VRT</a></li>'
            chips_vrt_links += f'<li><a href="{ref_vrt}">Reference Chips VRT</a></li>'

            chips_grid = self._build_combined_chips_html(ref_name, mon_name)
            chips_section_html = f'<div class="section">{chips_grid}</div>'

            chips_content = CHIPS_TEMPLATE.format(
                css_styles=css_styles,
                header_banner_html=header_banner_html,
                title_prefix=_text(self.runtime_config.title_prefix or "KARIOS"),
                nav_links=nav_links("chips.html"),
                chips_vrt_links=chips_vrt_links,
                chips_section_html=chips_section_html,
            )
            with open(self.output_dir / "chips.html", "w", encoding="utf-8") as f:
                f.write(chips_content)

        logger.info("HTML report generated at %s", report_file)
        return report_file
