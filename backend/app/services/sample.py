import csv, random
from datetime import datetime, timedelta
from ..database.store import ROOT

areas = dict(
    zip(
        "Madhurawada|Gajuwaka|Dwaraka Nagar|MVP Colony|Akkayyapalem|NAD Junction|Rushikonda|Seethammadhara|Beach Road|Siripuram|Pendurthi|Kurmannapalem|Jagadamba Junction|Marripalem|Yendada".split(
            "|"
        ),
        [
            (17.82, 83.355),
            (17.69, 83.21),
            (17.73, 83.305),
            (17.745, 83.336),
            (17.738, 83.296),
            (17.743, 83.235),
            (17.78, 83.38),
            (17.748, 83.309),
            (17.715, 83.325),
            (17.724, 83.317),
            (17.802, 83.2),
            (17.687, 83.17),
            (17.712, 83.301),
            (17.74, 83.255),
            (17.79, 83.36),
        ],
    )
)
issues = """Road potholes|Huge pothole in the road|Bikes swerve to dodge a deep crater|The asphalt has collapsed across half the lane|Please fill this hole before an accident
Water leakage|Burst water main|Clean water gushes through the pavement|The supply pipe is cracked|Thousands of litres going down the drain
Drinking water shortage|No drinking water|Our taps have run dry|Can we get a tanker today|No supply for two mornings
Streetlight failure|Street lights out|The lamp post stays dark after sunset|Walking home is scary without lighting|Replace the burnt street bulbs
Garbage accumulation|Overflowing garbage bin|Nobody collected our rubbish|Rotting waste attracts dogs|Trash is piling up on the corner
Drainage overflow|Drain spilling onto road|Black water bubbles out of the gutter|The storm drain is blocked|Please clear the clogged channel
Sewage leakage|Broken sewer line|Raw sewage seeps into our compound|A foul smell is coming from the cracked sewer|Wastewater is leaking underground
Electricity failure|Power outage|Our entire street has no current|Fans and lights went off together|Please restore electricity
Traffic congestion|Traffic jam|Cars are stuck bumper to bumper|Autos block both lanes|It took 40 minutes to cross
Noise pollution|Loudspeakers at night|We cannot sleep through the music|Turn down the DJ volume|Bass rattles our windows
Air pollution|Heavy dust in the air|Cement powder covers balconies|Kids cough when trucks pass|Please control airborne dust
Damaged public infrastructure|Broken bus shelter|Roof sheets are coming loose|The waiting bench has collapsed|Commuters have nowhere to sit
Fallen trees|Tree across the road|A large neem has come down|Branches block both lanes|Please cut and remove this trunk
Open manholes|Open manhole|The iron cover is missing|There is an uncovered pit in the lane|Someone could fall into this sewer opening
Waterlogging|Street flooded after rain|Ankle deep water everywhere|Scooters stall in standing water|Rainwater has entered shops
Illegal dumping|Builders dumping debris|A truck left bricks on vacant land|Construction rubble dumped overnight|Stop the contractor tipping concrete here
Dangerous electrical wires|Exposed wire hanging low|A live cable is within reach|Electric shock risk for walkers|Sparks coming from a loose power line
Public sanitation|Public toilet unusable|Washroom floors are filthy|No soap or water in the toilets|Please clean the municipal restroom
Damaged footpaths|Broken footpath tiles|Paving slabs are loose|Pedestrians have to use the road|My mother tripped on uneven pavement
Other civic issues|Stray cattle on road|Cows wander between cars|A bull is blocking the entrance|Please move the herd away from traffic""".splitlines()
categories = [x.split("|")[0] for x in issues]
raw = ROOT / "data/raw/synthetic.csv"
truth = ROOT / "data/labelled/incidents.csv"


def generate():
    r = random.Random(2026)
    pick = r.choice
    rows = []
    labels = []
    for i in range(240):
        a = list(areas)[i % 15]
        lat, lon = areas[a]
        k = (i % 15 + i // 15 * 3) % 20 if i % 30 < 15 else r.randrange(20)
        if i in (1, 3, 33):
            k = 0
        cat, *phrases = issues[k].split("|")
        place = (
            "bus stop"
            if i in (1, 3, 33)
            else pick(
                [
                    "school gate",
                    "hospital",
                    "bus stop",
                    "junction",
                    "market",
                    "park",
                    "post office",
                ]
            )
        )
        start = datetime(2026, 8, 21) + timedelta(
            days={1: 112, 3: 112, 33: 42}.get(i, r.randrange(119))
        )
        n = [1, 4, 5, 9, 6][i % 5]
        for j in range(n):
            code = f"V{len(rows) + 1:04}"
            title = phrases[0] if j % 4 != 2 else phrases[1]
            msg = phrases[1 + j % 3]
            if j == 7:
                msg = "Same problem again, pls check"
            loc = place + " in " + a
            desc = pick(
                [
                    f"{msg} near the {loc}.",
                    f"At the {loc}, {msg.lower()}.",
                    f"{msg}! Just outside the {loc}.",
                    msg + ".",
                    f"I live opposite the {loc}. {msg}.",
                ]
            )
            if j % 2:
                desc += pick(
                    [
                        " Pls help asap.",
                        " We reported this yesterday too.",
                        " Our residents association has already called twice and nobody has come to inspect it.",
                        " Dangerous for children.",
                        " Saw it on my way to work.",
                    ]
                )
            if j == 4:
                desc = desc.replace("the", "teh")
            at = start + timedelta(minutes=r.randrange(360, 3200))
            rows.append(
                dict(
                    complaint_id=code,
                    title=title + " near " + place,
                    description=desc,
                    category=cat,
                    location=place,
                    area=a,
                    latitude=round(lat + r.uniform(-0.001, 0.001), 6),
                    longitude=round(lon + r.uniform(-0.001, 0.001), 6),
                    submitted_at=at.isoformat(),
                    reported_urgency=pick(
                        ["Low", "Medium", "High", "High", "Critical"]
                    ),
                    status=pick(
                        ["Open", "Open", "Assigned", "Under Review", "Resolved"]
                    ),
                    source=pick(["Phone", "Web", "Mobile"]),
                )
            )
            labels.append(
                dict(
                    complaint_id=code,
                    ground_truth_incident_id=i,
                    split="validation" if i % 3 == 0 else "held",
                )
            )
    for path, data in [(raw, rows), (truth, labels)]:
        path.parent.mkdir(exist_ok=True, parents=True)
        with path.open("w", newline="", encoding="utf8") as f:
            w = csv.DictWriter(f, data[0])
            w.writeheader()
            w.writerows(data)
    return rows


if __name__ == "__main__":
    print(len(generate()))
