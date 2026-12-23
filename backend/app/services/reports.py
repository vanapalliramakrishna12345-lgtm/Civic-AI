import csv, io, textwrap
from collections import Counter
from reportlab.pdfgen.canvas import Canvas
from fastapi.responses import Response


def export(fmt, a, filters, ev):
    by = {m["id"]: g for g in a["groups"] for m in g["members"]}

    def keep(x):
        day = x["submitted_at"][:10]
        return (
            (not filters.get("from") or filters["from"] <= day)
            and (not filters.get("to") or filters["to"] >= day)
            and all(
                not filters.get(k) or filters[k] == x[k]
                for k in ["category", "area", "status", "priority"]
            )
        )

    rows = [
        dict(
            x,
            priority=by[x["complaint_id"]]["priority"],
            incident=by[x["complaint_id"]]["id"],
        )
        for x in a["rows"]
    ]
    rows = list(filter(keep, rows))
    ids = {x["incident"] for x in rows}
    gs = [g for g in a["groups"] if g["id"] in ids]
    n = len(rows)
    c = len(gs)
    lines = [
        [
            "CivicSense AI",
            next(d["name"] for d in a["datasets"] if d["id"] == a["dataset"]),
        ],
        [
            "Executive summary",
            f"{n} complaints, {c} incidents, {n - c} duplicates, {(n - c) * 100 / max(n, 1):.2f}% reduction",
        ],
        ["Filters", str(filters)],
        ["Configuration", str(a["config"])],
        [
            "Evaluation - frozen held sample",
            str({k: v for k, v in ev["held"]["Constrained"].items() if k != "examples"})
            if ev
            else "Unlabelled",
        ],
    ]
    for key, source in [
        ("priority", gs),
        ("area", rows),
        ("category", rows),
        ("submitted_at", rows),
    ]:
        counts = Counter(
            x[key][:10] if key == "submitted_at" else x[key] for x in source
        )
        lines.extend(
            [
                [key, k, v]
                for k, v in (
                    sorted(counts.items())
                    if key == "submitted_at"
                    else counts.most_common()
                )
            ]
        )
    lines.append(
        [
            "Incident",
            "Title",
            "Area",
            "Priority",
            "Score",
            "Selected reports",
            "First IST",
            "Last IST",
        ]
    )
    counts = Counter(x["incident"] for x in rows)
    lines.extend(
        [
            [
                g["id"],
                g["title"],
                g["area"],
                g["priority"],
                g["score"],
                counts[g["id"]],
                g["first"],
                g["last"],
            ]
            for g in gs
        ]
    )
    if fmt == "csv":
        out = io.StringIO()
        w = csv.writer(out)
        for row in lines:
            w.writerow(
                [
                    "'" + v
                    if isinstance(v, str)
                    and v.lstrip().startswith(("=", "+", "-", "@"))
                    else v
                    for v in row
                ]
            )
        return Response(out.getvalue().encode("utf-8-sig"), media_type="text/csv")
    buf = io.BytesIO()
    pdf = Canvas(buf)
    y = 0
    for row in lines:
        for text in textwrap.wrap("  |  ".join(map(str, row)), 92):
            if y < 50:
                if y:
                    pdf.showPage()
                pdf.setFillColorRGB(0.1, 0.25, 0.55)
                pdf.setFont("Helvetica-Bold", 15)
                pdf.drawString(
                    36,
                    795,
                    "CivicSense AI   /   Incident analysis     "
                    + str(pdf.getPageNumber()),
                )
                pdf.setFont("Helvetica", 9)
                pdf.setFillColorRGB(0.1, 0.15, 0.25)
                y = 766
            pdf.drawString(36, y, text)
            y -= 14
    pdf.save()
    return Response(buf.getvalue(), media_type="application/pdf")
