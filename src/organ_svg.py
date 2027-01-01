"""Clean minimal SVG virtual organ view (Heart, Liver, Kidney)."""

from __future__ import annotations

from src.models import risk_tier


def _fill_palette(score_pct: float) -> tuple[str, str, str]:
    label, color = risk_tier(score_pct)
    if label == "Low":
        return "#dcfce7", "#16a34a", "#166534"
    if label == "Moderate":
        return "#fef9c3", "#ca8a04", "#854d0e"
    return "#fee2e2", "#dc2626", "#991b1b"


def render_organ_diagram_svg(
    species: str,
    liver_score: float,
    heart_score: float,
    kidney_score: float,
) -> str:
    """Return a clean, minimal SVG body silhouette with Heart, Liver, and Kidney colored by risk."""
    l_bg, l_stroke, l_txt = _fill_palette(liver_score)
    h_bg, h_stroke, h_txt = _fill_palette(heart_score)
    k_bg, k_stroke, k_txt = _fill_palette(kidney_score)

    if species.lower() == "mouse":
        subtitle = "Mus musculus (25 g)"
        # Simple stylized mouse silhouette
        body = (
            '<ellipse cx="150" cy="185" rx="68" ry="102" fill="#f8fafc" stroke="#cbd5e1" stroke-width="2.2"/>'
            '<circle cx="150" cy="78" r="36" fill="#f8fafc" stroke="#cbd5e1" stroke-width="2.2"/>'
            '<circle cx="118" cy="52" r="15" fill="#f1f5f9" stroke="#cbd5e1" stroke-width="2"/>'
            '<circle cx="182" cy="52" r="15" fill="#f1f5f9" stroke="#cbd5e1" stroke-width="2"/>'
            '<circle cx="150" cy="48" r="5" fill="#94a3b8"/>'
            '<path d="M150 287 Q165 325 130 342" fill="none" stroke="#cbd5e1" stroke-width="4" stroke-linecap="round"/>'
        )
    else:
        subtitle = "Homo sapiens (70 kg)"
        # Clean minimalist human torso silhouette
        body = (
            '<circle cx="150" cy="52" r="24" fill="#f8fafc" stroke="#cbd5e1" stroke-width="2.2"/>'
            '<rect x="138" y="75" width="24" height="18" rx="6" fill="#f8fafc" stroke="#cbd5e1" stroke-width="2"/>'
            '<path d="M92 102 C92 92 115 88 150 88 C185 88 208 92 208 102 '
            'L216 178 C216 186 205 188 198 184 L194 148 L194 278 '
            'C194 294 176 300 150 300 C124 300 106 294 106 278 '
            'L106 148 L102 184 C95 188 84 186 84 178 Z" '
            'fill="#f8fafc" stroke="#cbd5e1" stroke-width="2.2" stroke-linejoin="round"/>'
        )

    return f"""
<svg viewBox="0 0 380 355" width="100%" style="max-width:420px;display:block;margin:0 auto;font-family:Inter,system-ui,sans-serif;" xmlns="http://www.w3.org/2000/svg">
  <rect x="2" y="2" width="376" height="351" rx="14" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.5"/>
  <text x="190" y="22" text-anchor="middle" font-size="13" font-weight="700" fill="#0f172a">Virtual {species}</text>
  <text x="190" y="36" text-anchor="middle" font-size="10.5" fill="#64748b">{subtitle}</text>

  <g transform="translate(8, 10)">
    {body}

    <!-- Heart -->
    <g>
      <title>Heart (hERG Risk): {heart_score:.1f}%</title>
      <path d="M161 136 C161 124 177 124 177 136 C177 148 161 158 161 163 C161 158 145 148 145 136 C145 124 161 124 161 136 Z"
            fill="{h_bg}" stroke="{h_stroke}" stroke-width="2.4"/>
      <text x="161" y="144" text-anchor="middle" font-size="9.5" font-weight="700" fill="{h_txt}">H</text>
    </g>

    <!-- Liver -->
    <g>
      <title>Liver (DILI Risk): {liver_score:.1f}%</title>
      <path d="M118 176 C126 168 158 166 168 176 C174 182 152 204 126 202 C114 201 112 183 118 176 Z"
            fill="{l_bg}" stroke="{l_stroke}" stroke-width="2.4"/>
      <text x="140" y="189" text-anchor="middle" font-size="9.5" font-weight="700" fill="{l_txt}">Liver</text>
    </g>

    <!-- Kidneys (pair) -->
    <g>
      <title>Kidneys (Exposure Risk): {kidney_score:.1f}%</title>
      <ellipse cx="128" cy="232" rx="11" ry="18" transform="rotate(-12 128 232)"
               fill="{k_bg}" stroke="{k_stroke}" stroke-width="2.3"/>
      <ellipse cx="172" cy="232" rx="11" ry="18" transform="rotate(12 172 232)"
               fill="{k_bg}" stroke="{k_stroke}" stroke-width="2.3"/>
      <text x="150" y="262" text-anchor="middle" font-size="9" font-weight="600" fill="{k_txt}">Kidneys</text>
    </g>

    <!-- Callout lines & labels -->
    <line x1="176" y1="138" x2="225" y2="128" stroke="#94a3b8" stroke-width="1.2" stroke-dasharray="3,2"/>
    <rect x="227" y="109" width="128" height="36" rx="8" fill="{h_bg}" stroke="{h_stroke}" stroke-width="1.4"/>
    <text x="237" y="124" font-size="11" font-weight="700" fill="{h_txt}">Heart (hERG)</text>
    <text x="237" y="138" font-size="11" font-weight="600" fill="#334155">{heart_score:.1f}% risk</text>

    <line x1="168" y1="184" x2="225" y2="184" stroke="#94a3b8" stroke-width="1.2" stroke-dasharray="3,2"/>
    <rect x="227" y="166" width="128" height="36" rx="8" fill="{l_bg}" stroke="{l_stroke}" stroke-width="1.4"/>
    <text x="237" y="181" font-size="11" font-weight="700" fill="{l_txt}">Liver (DILI)</text>
    <text x="237" y="195" font-size="11" font-weight="600" fill="#334155">{liver_score:.1f}% risk</text>

    <line x1="184" y1="234" x2="225" y2="242" stroke="#94a3b8" stroke-width="1.2" stroke-dasharray="3,2"/>
    <rect x="227" y="224" width="128" height="36" rx="8" fill="{k_bg}" stroke="{k_stroke}" stroke-width="1.4"/>
    <text x="237" y="239" font-size="11" font-weight="700" fill="{k_txt}">Kidney (PK)</text>
    <text x="237" y="253" font-size="11" font-weight="600" fill="#334155">{kidney_score:.1f}% risk</text>
  </g>

  <!-- Legend -->
  <g transform="translate(88, 326)" font-size="10.5" fill="#475569">
    <circle cx="0" cy="4" r="5" fill="#dcfce7" stroke="#16a34a" stroke-width="1.5"/>
    <text x="9" y="8">Low (&lt;35%)</text>
    <circle cx="80" cy="4" r="5" fill="#fef9c3" stroke="#ca8a04" stroke-width="1.5"/>
    <text x="89" y="8">Moderate (35–65%)</text>
    <circle cx="195" cy="4" r="5" fill="#fee2e2" stroke="#dc2626" stroke-width="1.5"/>
    <text x="204" y="8">High (&gt;65%)</text>
  </g>
</svg>
"""
