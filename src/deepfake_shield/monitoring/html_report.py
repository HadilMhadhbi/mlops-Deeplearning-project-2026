"""Rapport HTML de dérive : un seul fichier autonome (graphiques intégrés, sans Internet).

Le tableau des variables se trie en cliquant sur les en-têtes, et chaque
variable a un graphique comparant référence et production, à déplier.
"""

from __future__ import annotations

import base64
import html
import io
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from deepfake_shield.monitoring.drift import DriftReport  # noqa: E402

REFERENCE_COLOR = "#2563eb"
CURRENT_COLOR = "#ea580c"

_STYLE = """
:root { --ok:#15803d; --warn:#b45309; --bad:#b91c1c; --line:#d4d4d8; --muted:#52525b;
        --bg:#ffffff; --fg:#18181b; --card:#f4f4f5; }
@media (prefers-color-scheme: dark) {
  :root { --line:#3f3f46; --muted:#a1a1aa; --bg:#18181b; --fg:#f4f4f5; --card:#27272a; }
}
* { box-sizing: border-box; }
body { font-family: system-ui, sans-serif; margin: 0 auto; padding: 24px 16px; max-width: 1100px;
       background: var(--bg); color: var(--fg); }
h1 { margin: 0 0 4px; font-size: 1.6rem; }
.sub { color: var(--muted); margin: 0 0 24px; }
.cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; }
.card { background: var(--card); border-radius: 10px; padding: 14px 16px; }
.card .v { font-size: 1.6rem; font-weight: 700; margin-top: 4px;
          font-variant-numeric: tabular-nums; }
.card .k { color: var(--muted); font-size: .85rem; }
.banner { margin: 20px 0; padding: 14px 16px; border-radius: 10px; font-weight: 600; }
.banner.bad { background: color-mix(in srgb, var(--bad) 15%, transparent); color: var(--bad); }
.banner.ok { background: color-mix(in srgb, var(--ok) 15%, transparent); color: var(--ok); }
.table-wrap { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; }
th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--line);
         white-space: nowrap; }
th { cursor: pointer; user-select: none; }
th:hover { text-decoration: underline; }
.pill { padding: 2px 8px; border-radius: 999px; font-size: .8rem; font-weight: 600; }
.pill.ok { color: var(--ok); background: color-mix(in srgb, var(--ok) 15%, transparent); }
.pill.warn { color: var(--warn); background: color-mix(in srgb, var(--warn) 15%, transparent); }
.pill.bad { color: var(--bad); background: color-mix(in srgb, var(--bad) 15%, transparent); }
details { border: 1px solid var(--line); border-radius: 10px; margin: 10px 0; padding: 8px 14px; }
summary { cursor: pointer; font-weight: 600; }
details img { max-width: 100%; height: auto; margin-top: 8px; background: #fff;
              border-radius: 6px; }
"""

_SORT_SCRIPT = """
document.querySelectorAll("th").forEach((th, col) => th.addEventListener("click", () => {
  const body = th.closest("table").tBodies[0];
  const asc = th.dataset.asc !== "1"; th.dataset.asc = asc ? "1" : "0";
  const key = r => { const c = r.cells[col]; const v = c.dataset.v ?? c.textContent;
                     const n = parseFloat(v); return isNaN(n) ? v : n; };
  [...body.rows].sort((a, b) => (key(a) > key(b) ? 1 : key(a) < key(b) ? -1 : 0) * (asc ? 1 : -1))
    .forEach(r => body.appendChild(r));
}));
"""


def _figure_to_data_uri(fig: plt.Figure) -> str:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=100, bbox_inches="tight")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _plot_feature(name: str, numeric: bool, reference: pd.Series, current: pd.Series) -> str:
    fig, ax = plt.subplots(figsize=(6.5, 2.8))
    if numeric:
        values = np.concatenate([reference.to_numpy(float), current.to_numpy(float)])
        low, high = np.quantile(values, [0.005, 0.995])
        bins = np.linspace(low, high, 40) if high > low else 10
        ax.hist(
            reference, bins=bins, density=True, alpha=0.55, color=REFERENCE_COLOR, label="Référence"
        )
        ax.hist(
            current, bins=bins, density=True, alpha=0.55, color=CURRENT_COLOR, label="Production"
        )
    else:
        categories = sorted(set(reference.astype(str)) | set(current.astype(str)))
        ref = reference.astype(str).value_counts(normalize=True).reindex(categories, fill_value=0)
        cur = current.astype(str).value_counts(normalize=True).reindex(categories, fill_value=0)
        positions = np.arange(len(categories))
        ax.bar(positions - 0.2, ref, width=0.4, color=REFERENCE_COLOR, label="Référence")
        ax.bar(positions + 0.2, cur, width=0.4, color=CURRENT_COLOR, label="Production")
        ax.set_xticks(positions, categories)
        ax.set_ylabel("Proportion")
    ax.set_title(name)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    return _figure_to_data_uri(fig)


def _status(drifted: bool, critical: bool) -> str:
    if critical:
        return '<span class="pill bad">Critique</span>'
    if drifted:
        return '<span class="pill warn">Dérive</span>'
    return '<span class="pill ok">Stable</span>'


def render_html(
    report: DriftReport,
    reference: pd.DataFrame,
    current: pd.DataFrame,
    title: str = "Rapport de dérive — DeepFake Shield AI",
) -> str:
    """Construit la page HTML du rapport de dérive."""
    esc = html.escape
    banner = (
        f'<div class="banner bad">⚠ Dérive critique : {esc(" ; ".join(report.reasons))}. '
        "Le réentraînement est déclenché.</div>"
        if report.critical
        else '<div class="banner ok">✓ Pas de dérive critique : le modèle reste en place.</div>'
    )
    cards = [
        ("Variables en dérive", f"{report.n_drifted} / {len(report.features)}"),
        ("Part en dérive", f"{report.drift_share:.0%}"),
        ("PSI maximal", f"{report.max_psi:.3f}"),
        ("Images (réf. / prod.)", f"{report.reference_size} / {report.current_size}"),
    ]
    rows = []
    charts = []
    for item in report.features:
        rows.append(
            "<tr>"
            f"<td>{esc(item.feature)}</td><td>{esc(item.kind)}</td><td>{esc(item.test)}</td>"
            f'<td data-v="{item.statistic}">{item.statistic:.4g}</td>'
            f'<td data-v="{item.p_value}">{item.p_value:.3g}</td>'
            f'<td data-v="{item.psi}">{item.psi:.4f}</td>'
            f'<td data-v="{int(item.drifted) + int(item.critical)}">'
            f"{_status(item.drifted, item.critical)}</td>"
            "</tr>"
        )
        uri = _plot_feature(
            item.feature, item.kind == "numérique", reference[item.feature], current[item.feature]
        )
        charts.append(
            f"<details{' open' if item.drifted else ''}><summary>{esc(item.feature)} — PSI "
            f'{item.psi:.3f}</summary><img alt="Distribution de {esc(item.feature)}" '
            f'src="{uri}"></details>'
        )
    thresholds = report.thresholds
    return f"""<!doctype html>
<html lang="fr"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Rapport de dérive</title><style>{_STYLE}</style></head>
<body>
<h1>{esc(title)}</h1>
<p class="sub">Généré le {datetime.now():%d/%m/%Y à %H:%M} — tests KS (numériques), Chi²
(catégorielles) et PSI. Une variable dérive si p &lt; {thresholds.get("alpha")} et
PSI ≥ {thresholds.get("psi_drift")}.</p>
<div class="cards">{"".join(
        f'<div class="card"><div class="k">{esc(k)}</div><div class="v">{esc(v)}</div></div>'
        for k, v in cards
    )}</div>
{banner}
<h2>Variables</h2>
<div class="table-wrap"><table>
<thead><tr><th>Variable</th><th>Type</th><th>Test</th><th>Statistique</th><th>p-value</th>
<th>PSI</th><th>Statut</th></tr></thead>
<tbody>{"".join(rows)}</tbody></table></div>
<h2>Distributions</h2>
{"".join(charts)}
<script>{_SORT_SCRIPT}</script>
</body></html>
"""


def write_html(
    report: DriftReport, reference: pd.DataFrame, current: pd.DataFrame, destination: Path
) -> Path:
    """Écrit le rapport HTML et renvoie son chemin."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(render_html(report, reference, current), encoding="utf-8")
    return destination
