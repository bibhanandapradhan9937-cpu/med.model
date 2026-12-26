from src.models import risk_tier


def palette(score):
    label, _ = risk_tier(score)
    if label == "Low":
        return "#14532d", "#4ade80", "#bbf7d0"
    if label == "Moderate":
        return "#713f12", "#facc15", "#fef08a"
    return "#7f1d1d", "#f87171", "#fecaca"


def callout(top, label, score, stroke, text_color, point_x, point_y):
    return (
        f'<line x1="{point_x}" y1="{point_y}" x2="228" y2="{top + 18}" stroke="#52525b" stroke-width="1"/>'
        f'<circle cx="{point_x}" cy="{point_y}" r="2.5" fill="{stroke}"/>'
        f'<rect x="228" y="{top}" width="132" height="36" rx="2" fill="#18181b" stroke="#3f3f46" stroke-width="1"/>'
        f'<line x1="228" y1="{top}" x2="228" y2="{top + 36}" stroke="{stroke}" stroke-width="3"/>'
        f'<text x="238" y="{top + 14}" font-size="10" font-weight="600" fill="#a1a1aa">{label}</text>'
        f'<text x="238" y="{top + 29}" font-size="12" font-weight="700" fill="{text_color}">{score:.1f}%</text>'
    )


def silhouette(species):
    if species.lower() == "mouse":
        return (
            "Mus musculus · 25 g",
            '<ellipse cx="144" cy="186" rx="64" ry="96" fill="#18181b" stroke="#52525b" stroke-width="1.4"/>'
            '<circle cx="144" cy="82" r="34" fill="#18181b" stroke="#52525b" stroke-width="1.4"/>'
            '<circle cx="114" cy="57" r="14" fill="#27272a" stroke="#52525b" stroke-width="1.3"/>'
            '<circle cx="174" cy="57" r="14" fill="#27272a" stroke="#52525b" stroke-width="1.3"/>'
            '<circle cx="144" cy="53" r="4" fill="#a1a1aa"/>'
            '<path d="M144 282 Q158 318 122 332" fill="none" stroke="#52525b" stroke-width="3" stroke-linecap="round"/>',
        )
    return (
        "Homo sapiens · 70 kg",
        '<circle cx="144" cy="54" r="22" fill="#18181b" stroke="#52525b" stroke-width="1.4"/>'
        '<rect x="133" y="76" width="22" height="16" fill="#18181b" stroke="#52525b" stroke-width="1.3"/>'
        '<path d="M88 102 C88 92 110 88 144 88 C178 88 200 92 200 102 '
        'L208 176 C208 184 198 186 191 182 L187 146 L187 272 '
        'C187 288 169 294 144 294 C119 294 101 288 101 272 '
        'L101 146 L97 182 C90 186 80 184 80 176 Z" '
        'fill="#18181b" stroke="#52525b" stroke-width="1.4" stroke-linejoin="round"/>',
    )


def render_organs(species, liver_score, heart_score, kidney_score):
    liver_fill, liver_edge, liver_text = palette(liver_score)
    heart_fill, heart_edge, heart_text = palette(heart_score)
    kidney_fill, kidney_edge, kidney_text = palette(kidney_score)
    subtitle, body = silhouette(species)

    callouts = (
        callout(106, "HEART / hERG", heart_score, heart_edge, heart_text, 171, 138)
        + callout(166, "LIVER / DILI", liver_score, liver_edge, liver_text, 164, 184)
        + callout(226, "KIDNEY / PK", kidney_score, kidney_edge, kidney_text, 178, 234)
    )

    return f"""
<svg viewBox="0 0 380 350" width="100%" style="max-width:400px;display:block;margin:0 auto;font-family:system-ui,-apple-system,sans-serif;" xmlns="http://www.w3.org/2000/svg">
  <text x="190" y="18" text-anchor="middle" font-size="12" font-weight="700" fill="#fafafa">VIRTUAL {species.upper()}</text>
  <text x="190" y="32" text-anchor="middle" font-size="10" fill="#a1a1aa">{subtitle}</text>

  <g transform="translate(4, 10)">
    {body}

    <g>
      <title>Heart (hERG Risk): {heart_score:.1f}%</title>
      <path d="M155 136 C155 124 171 124 171 136 C171 148 155 158 155 163 C155 158 139 148 139 136 C139 124 155 124 155 136 Z"
            fill="{heart_fill}" stroke="{heart_edge}" stroke-width="1.8"/>
      <text x="155" y="144" text-anchor="middle" font-size="9" font-weight="700" fill="{heart_text}">H</text>
    </g>

    <g>
      <title>Liver (DILI Risk): {liver_score:.1f}%</title>
      <path d="M113 175 C121 167 152 165 162 175 C168 181 147 203 121 201 C109 200 107 182 113 175 Z"
            fill="{liver_fill}" stroke="{liver_edge}" stroke-width="1.8"/>
      <text x="135" y="188" text-anchor="middle" font-size="9" font-weight="700" fill="{liver_text}">Liver</text>
    </g>

    <g>
      <title>Kidneys (Exposure Risk): {kidney_score:.1f}%</title>
      <ellipse cx="122" cy="232" rx="10.5" ry="17.5" transform="rotate(-12 122 232)"
               fill="{kidney_fill}" stroke="{kidney_edge}" stroke-width="1.7"/>
      <ellipse cx="166" cy="232" rx="10.5" ry="17.5" transform="rotate(12 166 232)"
               fill="{kidney_fill}" stroke="{kidney_edge}" stroke-width="1.7"/>
      <text x="144" y="261" text-anchor="middle" font-size="8.5" font-weight="600" fill="{kidney_text}">Kidneys</text>
    </g>

    {callouts}
  </g>

  <g transform="translate(86, 326)" font-size="10" fill="#a1a1aa">
    <rect x="0" y="0" width="8" height="8" fill="#4ade80"/>
    <text x="13" y="8">Low &lt;35%</text>
    <rect x="78" y="0" width="8" height="8" fill="#facc15"/>
    <text x="91" y="8">Mod 35–65%</text>
    <rect x="172" y="0" width="8" height="8" fill="#f87171"/>
    <text x="185" y="8">High &gt;65%</text>
  </g>
</svg>
"""
