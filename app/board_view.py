"""
board_view.py - draws the Smart Dice board as an SVG for the Streamlit pages (live_game.py and pages/).

Squares are laid out in a snake pattern (row 1 left to right, row 2 right to left, ...), 6 columns for
N30, 10 for N50/N100 and 20 for the larger Challenge 5 boards. Ladders are green arrows, snakes red curves.
"""


def board_cols(n: int) -> int:
    return 6 if n <= 30 else 10 if n <= 100 else 20


def cell_xy(square: int, n: int, cols: int, cs: float):
    idx = square - 1
    row, k = divmod(idx, cols)
    col = k if row % 2 == 0 else cols - 1 - k
    rows = (n + cols - 1) // cols
    return col * cs, (rows - 1 - row) * cs


def board_svg(board, square: int, path: list, last: tuple | None = None, route: list | None = None,
              token_color: str = "#2563eb", uid: str = "b") -> str:
    """square = agent position, path = visited squares (shaded), last = (from, dice landing square) of the last
    roll (dashed box), route = list of squares to connect with a line (e.g. the current greedy path)."""
    n = board.n
    cols = board_cols(n)
    rows = (n + cols - 1) // cols
    cs = 62 if n <= 100 else 34
    w, h = cols * cs, rows * cs
    visited = set(path)
    fs = 13 if n <= 100 else 9
    parts = [f'<svg viewBox="-4 -4 {w + 8} {h + 8}" width="100%" style="max-width:{w + 8}px" '
             f'xmlns="http://www.w3.org/2000/svg" font-family="Segoe UI, Arial, sans-serif">',
             f'<defs><marker id="{uid}-g" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="5" markerHeight="5" '
             'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#1a7f37"/></marker>'
             f'<marker id="{uid}-r" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="5" markerHeight="5" '
             'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#c62828"/></marker></defs>',
             f'<rect x="-4" y="-4" width="{w + 8}" height="{h + 8}" rx="8" fill="#ffffff"/>']
    for s in range(1, n + 1):
        x, y = cell_xy(s, n, cols, cs)
        fill = "#f6f8fa" if ((s - 1) // cols + (s - 1) % cols) % 2 == 0 else "#ffffff"
        if s in visited:
            fill = "#dbeafe"
        if s == n:
            fill = "#fde68a"
        if s in board.ladders:
            fill = "#dcfce7" if s not in visited else "#bbf7d0"
        if s in board.snakes:
            fill = "#fee2e2" if s not in visited else "#fecaca"
        parts.append(f'<rect x="{x}" y="{y}" width="{cs}" height="{cs}" fill="{fill}" stroke="#d0d7de" stroke-width="1"/>')
        parts.append(f'<text x="{x + 3}" y="{y + fs + 1}" font-size="{fs}" fill="#57606a">{s}</text>')
    c = cs / 2
    for s, e in board.ladders.items():
        (x1, y1), (x2, y2) = cell_xy(s, n, cols, cs), cell_xy(e, n, cols, cs)
        parts.append(f'<line x1="{x1 + c}" y1="{y1 + c}" x2="{x2 + c}" y2="{y2 + c}" stroke="#1a7f37" '
                     f'stroke-width="{max(2.5, cs / 14)}" stroke-linecap="round" marker-end="url(#{uid}-g)" opacity="0.85"/>')
    for s, e in board.snakes.items():
        (x1, y1), (x2, y2) = cell_xy(s, n, cols, cs), cell_xy(e, n, cols, cs)
        mx, my = (x1 + x2) / 2 + c, (y1 + y2) / 2 + c
        dx, dy = (y2 - y1), (x1 - x2)
        ln = max(1.0, (dx * dx + dy * dy) ** 0.5)
        bend = cs * 0.9
        qx, qy = mx + dx / ln * bend, my + dy / ln * bend
        parts.append(f'<path d="M{x1 + c},{y1 + c} Q{qx},{qy} {x2 + c},{y2 + c}" fill="none" stroke="#c62828" '
                     f'stroke-width="{max(2.5, cs / 14)}" stroke-linecap="round" marker-end="url(#{uid}-r)" opacity="0.85"/>')
    if route and len(route) > 1:                # e.g. the greedy path the agent would take right now
        pts = " ".join(f"{cell_xy(q, n, cols, cs)[0] + c},{cell_xy(q, n, cols, cs)[1] + c}" for q in route)
        parts.append(f'<polyline points="{pts}" fill="none" stroke="{token_color}" stroke-width="{max(2.0, cs / 16)}" '
                     f'stroke-dasharray="6 4" stroke-linejoin="round" opacity="0.9"/>')
        for q in route[1:-1]:
            qx_, qy_ = cell_xy(q, n, cols, cs)
            parts.append(f'<circle cx="{qx_ + c}" cy="{qy_ + c}" r="{cs * 0.09}" fill="{token_color}"/>')
    if last is not None and last[1] <= n:       # the dice landing square of the last roll
        tx, ty = cell_xy(last[1], n, cols, cs)
        parts.append(f'<rect x="{tx + 2}" y="{ty + 2}" width="{cs - 4}" height="{cs - 4}" fill="none" '
                     f'stroke="#f59e0b" stroke-width="3" stroke-dasharray="5 3" rx="4"/>')
    ax, ay = cell_xy(square, n, cols, cs)
    parts.append(f'<circle cx="{ax + c}" cy="{ay + c + fs * 0.3}" r="{cs * 0.28}" fill="{token_color}" '
                 f'stroke="#ffffff" stroke-width="3"/>')
    parts.append("</svg>")
    return "".join(parts)
