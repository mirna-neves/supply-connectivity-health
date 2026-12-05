"""
supply_health.py  -  Supply Connectivity Health Monitor (homes) on Inside Airbnb data
-------------------------------------------------------------------------------------
Treats large multi-listing hosts (property managers) as "providers", the way an OTA
treats channel managers / PMSs, and scores each provider's feed on:

  ARI freshness   - calendars that never change between quarterly snapshots (stale feed)
  Bookability     - available nights stranded in gaps shorter than the minimum stay
  Rates           - price outliers vs similar listings, and 5x+ jumps between snapshots
  Content         - missing description / photo / amenities / bedrooms / beds
  Compliance      - no registration / licence number on an active listing

Then builds a triage queue (severity x revenue exposure), degradation alerts per provider,
and auto-generated escalation briefs, and writes dashboard/index.html.

FOLDER LAYOUT (download from insideairbnb.com/get-the-data):
    data/montreal/2026-09-15/listings.csv.gz      <- the DETAILED listings file (.csv.gz)
    data/montreal/2026-09-15/calendar.csv.gz
    data/montreal/2026-06-14/...                  <- one folder per snapshot date
    data/toronto/2026-09-10/...
Use at least 2 snapshots per city (4 is ideal). Folder name = snapshot date.

Run from a notebook in the project folder:   %run supply_health.py
"""

import os, re, glob, html
import duckdb
import numpy as np
import pandas as pd
import plotly.graph_objects as go

AUTHOR = "Mirna Neves"
DATA_DIR = "data"
WINDOW = 90                    # days ahead used for availability / bookability
MIN_PROVIDER_LISTINGS = 10     # a host with this many listings counts as a "provider"
PRICE_CAP = 1000               # cap nightly rate when computing revenue exposure (outliers)
ALERT_DROP = 10                # provider health drop (points) that triggers a degradation alert

BLUE, ORANGE = "#257de0", "#f47230"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

con = duckdb.connect("airbnb.duckdb")
q = lambda s: con.sql(s).df()
one = lambda s: con.sql(s).fetchall()[0][0]

# --------------------------------------------------------------- find snapshots
snaps = []
for city_dir in sorted(glob.glob(os.path.join(DATA_DIR, "*"))):
    for snap_dir in sorted(glob.glob(os.path.join(city_dir, "*"))):
        m = re.search(r"(\d{4}-\d{2}-\d{2})$", snap_dir)
        if m and all(os.path.exists(os.path.join(snap_dir, f)) for f in ("listings.csv.gz", "calendar.csv.gz")):
            city = os.path.basename(city_dir).replace("montreal", "Montréal").title()
            snaps.append((city, m.group(1), snap_dir.replace("\\", "/")))
if not snaps:
    raise SystemExit("No snapshots found. Expected data/<city>/<YYYY-MM-DD>/listings.csv.gz and calendar.csv.gz")
print("Snapshots found:")
for s in snaps:
    print(f"  {s[0]:<10} {s[1]}")

CSV = "header=true, all_varchar=true, ignore_errors=true, max_line_size=20000000"
money = lambda col: f"TRY_CAST(REPLACE(REPLACE({col}, '$', ''), ',', '') AS DOUBLE)"

def columns(path):
    return {r[0] for r in con.sql(f"DESCRIBE SELECT * FROM read_csv('{path}', {CSV})").fetchall()}

# --------------------------------------------------------------- load (once)
signature = "|".join(f"{c}:{d}" for c, d, _ in snaps)
loaded = None
if "load_meta" in {r[0] for r in con.sql("SHOW TABLES").fetchall()}:
    loaded = one("SELECT sig FROM load_meta")
if loaded != signature:
    print("Loading files into airbnb.duckdb (first run takes a few minutes)...")
    con.sql("""CREATE OR REPLACE TABLE listings (city VARCHAR, snap DATE, listing_id BIGINT, host_id BIGINT,
               host_n INTEGER, room_type VARCHAR, bedrooms DOUBLE, beds DOUBLE, price DOUBLE, min_nights INTEGER,
               has_desc BOOLEAN, has_photo BOOLEAN, n_amenities INTEGER, has_license BOOLEAN)""")
    con.sql("""CREATE OR REPLACE TABLE calendar (city VARCHAR, snap DATE, listing_id BIGINT, d DATE,
               available BOOLEAN, min_nights INTEGER)""")
    for city, snap, path in snaps:
        lp, cp = f"{path}/listings.csv.gz", f"{path}/calendar.csv.gz"
        lc, cc = columns(lp), columns(cp)
        col = lambda n, cols=lc: f'"{n}"' if n in cols else "NULL"
        lic = (f"NULLIF(TRIM(COALESCE({col('license')}, '')), '') IS NOT NULL" if "license" in lc else "NULL")
        con.sql(f"""
          INSERT INTO listings SELECT
            '{city}', DATE '{snap}', TRY_CAST(id AS BIGINT), TRY_CAST({col('host_id')} AS BIGINT),
            TRY_CAST({col('calculated_host_listings_count')} AS INTEGER), {col('room_type')},
            TRY_CAST({col('bedrooms')} AS DOUBLE), TRY_CAST({col('beds')} AS DOUBLE),
            {money(col('price'))}, TRY_CAST({col('minimum_nights')} AS INTEGER),
            LENGTH(TRIM(COALESCE({col('description')}, ''))) >= 50,
            LENGTH(TRIM(COALESCE({col('picture_url')}, ''))) > 0,
            CASE WHEN COALESCE({col('amenities')}, '') IN ('', '[]') THEN 0
                 ELSE LEN(STRING_SPLIT({col('amenities')}, '", "')) END,
            {lic}
          FROM read_csv('{lp}', {CSV}) WHERE TRY_CAST(id AS BIGINT) IS NOT NULL
        """)
        mn = '"minimum_nights"' if "minimum_nights" in cc else "NULL"
        con.sql(f"""
          INSERT INTO calendar SELECT '{city}', DATE '{snap}', TRY_CAST(listing_id AS BIGINT),
                 TRY_CAST("date" AS DATE), available = 't', TRY_CAST({mn} AS INTEGER)
          FROM read_csv('{cp}', {CSV}) WHERE TRY_CAST(listing_id AS BIGINT) IS NOT NULL
        """)
        print(f"  loaded {city} {snap}")
    con.sql(f"CREATE OR REPLACE TABLE load_meta AS SELECT '{signature}' AS sig")
else:
    print("Using data already loaded in airbnb.duckdb.")

# --------------------------------------------------------------- features
con.sql("""CREATE OR REPLACE TABLE snap_pairs AS
  SELECT city, snap, LAG(snap) OVER (PARTITION BY city ORDER BY snap) AS prev_snap
  FROM (SELECT DISTINCT city, snap FROM listings)""")

con.sql(f"""CREATE OR REPLACE TABLE cal90 AS
  SELECT * FROM calendar WHERE d >= snap AND d < snap + INTERVAL {WINDOW} DAY""")
con.sql("""CREATE OR REPLACE TABLE avail90 AS
  SELECT city, snap, listing_id, SUM(available::INTEGER) AS avail_nights FROM cal90 GROUP BY ALL""")

# Bookability: runs of consecutive available nights shorter than the minimum stay
con.sql(f"""CREATE OR REPLACE TABLE unbook AS
  WITH a AS (
    SELECT city, snap, listing_id, d, min_nights,
           d - CAST(ROW_NUMBER() OVER (PARTITION BY city, snap, listing_id ORDER BY d) AS INTEGER) AS grp
    FROM cal90 WHERE available),
  runs AS (
    SELECT city, snap, listing_id, grp, COUNT(*) AS len, MAX(d) AS end_d, MAX(min_nights) AS mn
    FROM a GROUP BY ALL)
  SELECT r.city, r.snap, r.listing_id,
         SUM(CASE WHEN r.len < COALESCE(r.mn, l.min_nights, 1)
                   AND r.end_d < r.snap + INTERVAL {WINDOW - 1} DAY   -- ignore runs cut off by the window
                  THEN r.len ELSE 0 END) AS unbookable_nights
  FROM runs r LEFT JOIN listings l USING (city, snap, listing_id)
  GROUP BY ALL""")

# ARI freshness: availability changes on dates covered by both this and the previous snapshot
print("Comparing calendars between snapshots (the slowest step)...")
con.sql("""CREATE OR REPLACE TABLE fresh AS
  SELECT cur.city, cur.snap, cur.listing_id,
         COUNT(*) AS overlap_days,
         SUM((cur.available <> prev.available)::INTEGER) AS changed_days,
         SUM(cur.available::INTEGER) AS overlap_avail
  FROM snap_pairs p
  JOIN calendar cur  ON cur.city = p.city AND cur.snap = p.snap
  JOIN calendar prev ON prev.city = p.city AND prev.snap = p.prev_snap
                    AND prev.listing_id = cur.listing_id AND prev.d = cur.d
  GROUP BY ALL""")

# Rates: robust z-score vs similar listings (same city, snapshot, room type, bedrooms)
con.sql("""CREATE OR REPLACE TABLE rate AS
  WITH b AS (SELECT city, snap, listing_id, price, room_type, LEAST(COALESCE(bedrooms, 1), 4) AS br
             FROM listings WHERE price > 0),
  s AS (SELECT city, snap, room_type, br, MEDIAN(LN(price)) AS med FROM b GROUP BY ALL),
  m AS (SELECT b.*, LN(b.price) - s.med AS dev FROM b JOIN s USING (city, snap, room_type, br)),
  mad AS (SELECT city, snap, room_type, br, MEDIAN(ABS(dev)) AS mad FROM m GROUP BY ALL)
  SELECT m.city, m.snap, m.listing_id, m.dev / NULLIF(1.4826 * mad.mad, 0) AS rz,
         EXP(LN(m.price) - m.dev) AS comp_price      -- typical rate of comparable listings
  FROM m JOIN mad USING (city, snap, room_type, br)""")
con.sql("""CREATE OR REPLACE TABLE jump AS
  SELECT cur.city, cur.snap, cur.listing_id, cur.price / prev.price AS ratio
  FROM snap_pairs p
  JOIN listings cur  ON cur.city = p.city AND cur.snap = p.snap
  JOIN listings prev ON prev.city = p.city AND prev.snap = p.prev_snap AND prev.listing_id = cur.listing_id
  WHERE cur.price > 0 AND prev.price > 0""")

# --------------------------------------------------------------- issues
con.sql(f"""CREATE OR REPLACE TABLE issues AS
WITH base AS (
  SELECT l.city, l.snap, l.listing_id, l.host_id, l.host_n, l.price,
         COALESCE(a.avail_nights, 0) AS avail_nights, COALESCE(u.unbookable_nights, 0) AS unbookable_nights,
         f.overlap_days, f.changed_days, f.overlap_avail, r.rz, r.comp_price, j.ratio, l.min_nights,
         l.has_desc, l.has_photo, l.n_amenities, l.bedrooms, l.beds, l.has_license
  FROM listings l
  LEFT JOIN avail90 a USING (city, snap, listing_id)
  LEFT JOIN unbook  u USING (city, snap, listing_id)
  LEFT JOIN fresh   f USING (city, snap, listing_id)
  LEFT JOIN rate    r USING (city, snap, listing_id)
  LEFT JOIN jump    j USING (city, snap, listing_id)
),
raw AS (
  SELECT city, snap, listing_id, host_id, host_n, comp_price AS price, 'Stale calendar' AS issue, 'High' AS sev, 3 AS w,
         avail_nights AS nights,
         format('No availability change on {{}} dates covered by both snapshots', overlap_days) AS evidence
  FROM base WHERE overlap_days >= 60 AND changed_days = 0 AND overlap_avail > 0
  UNION ALL
  SELECT city, snap, listing_id, host_id, host_n, comp_price, 'Rate outlier', 'High', 3, avail_nights,
         format('Nightly rate ${{:.0f}} vs ${{:.0f}} typical for similar listings{{}}', price, comp_price,
                CASE WHEN rz IS NOT NULL THEN format(' ({{:.1f}} robust SDs)', rz) ELSE '' END)
  FROM base WHERE ABS(rz) >= 4 OR price < 15 OR price > 5000
  UNION ALL
  SELECT city, snap, listing_id, host_id, host_n, comp_price, 'Rate jump', 'Medium', 2, avail_nights,
         format('Rate changed {{:.1f}}x vs previous snapshot', ratio)
  FROM base WHERE ratio >= 5 OR ratio <= 0.2
  UNION ALL
  SELECT city, snap, listing_id, host_id, host_n, comp_price, 'Unbookable gaps', 'Medium', 2, unbookable_nights,
         format('{{}} of {{}} available nights sit in gaps shorter than the minimum stay',
                unbookable_nights, avail_nights)
  FROM base WHERE avail_nights > 0 AND unbookable_nights >= 5 AND unbookable_nights >= 0.2 * avail_nights
  UNION ALL
  SELECT city, snap, listing_id, host_id, host_n, comp_price, 'Missing licence (short-term)', 'Low', 1, avail_nights,
         format('No registration number on an active listing with a {{}}-night minimum stay', min_nights)
  FROM base WHERE has_license = FALSE AND avail_nights > 0 AND min_nights < 30
  UNION ALL
  SELECT city, snap, listing_id, host_id, host_n, comp_price, 'Missing content', 'Low', 1, avail_nights,
         'Missing: ' || CONCAT_WS(', ',
            CASE WHEN NOT has_desc THEN 'description' END, CASE WHEN NOT has_photo THEN 'photo' END,
            CASE WHEN n_amenities < 5 THEN 'amenities' END, CASE WHEN bedrooms IS NULL THEN 'bedrooms' END,
            CASE WHEN beds IS NULL THEN 'beds' END)
  FROM base WHERE NOT has_desc OR NOT has_photo OR n_amenities < 5 OR bedrooms IS NULL OR beds IS NULL
)
SELECT *, LEAST(COALESCE(price, 0), {PRICE_CAP}) * nights AS exposure,
          w * LEAST(COALESCE(price, 0), {PRICE_CAP}) * nights AS priority
FROM raw""")

# Providers: anonymised labels by size (never publish host names)
con.sql(f"""CREATE OR REPLACE TABLE providers AS
  WITH latest AS (SELECT city, MAX(snap) AS snap FROM listings GROUP BY 1),
  p AS (SELECT l.city, l.host_id, COUNT(*) AS n FROM listings l JOIN latest USING (city, snap)
        GROUP BY ALL HAVING COUNT(*) >= {MIN_PROVIDER_LISTINGS})
  SELECT *, ROW_NUMBER() OVER (ORDER BY n DESC, host_id) AS rk FROM p""")
label = lambda rk: chr(64 + rk) if rk <= 26 else f"P{rk}"
prov = q("SELECT city, host_id, n, rk FROM providers")
prov["provider"] = "Provider " + prov.rk.map(label)
con.register("prov_df", prov)
con.sql("CREATE OR REPLACE TABLE prov_labels AS SELECT * FROM prov_df")

# Provider health per snapshot (from the 2nd snapshot on, when freshness can be measured)
con.sql("""CREATE OR REPLACE TABLE health AS
  WITH lst AS (
    SELECT l.city, l.snap, l.listing_id, pl.provider
    FROM listings l JOIN prov_labels pl ON pl.city = l.city AND pl.host_id = l.host_id
    JOIN snap_pairs sp ON sp.city = l.city AND sp.snap = l.snap AND sp.prev_snap IS NOT NULL),
  bad AS (SELECT DISTINCT city, snap, listing_id FROM issues WHERE sev IN ('High', 'Medium'))
  SELECT lst.city, lst.snap, lst.provider, COUNT(*) AS listings,
         100.0 * (1 - AVG((bad.listing_id IS NOT NULL)::INTEGER)) AS health
  FROM lst LEFT JOIN bad USING (city, snap, listing_id)
  GROUP BY ALL""")
con.sql(f"""CREATE OR REPLACE TABLE health_trend AS
  SELECT *, health - LAG(health) OVER (PARTITION BY city, provider ORDER BY snap) AS change,
         (health - LAG(health) OVER (PARTITION BY city, provider ORDER BY snap)) <= -{ALERT_DROP} AS alert
  FROM health""")

# --------------------------------------------------------------- latest-snapshot views
con.sql("""CREATE OR REPLACE TEMP TABLE latest AS
  SELECT city, MAX(snap) AS snap FROM listings GROUP BY 1""")
con.sql("""CREATE OR REPLACE TEMP TABLE iss_now AS
  SELECT i.*, COALESCE(pl.provider, 'Independent hosts') AS provider
  FROM issues i JOIN latest USING (city, snap)
  LEFT JOIN prov_labels pl ON pl.city = i.city AND pl.host_id = i.host_id""")

n_listings = one("SELECT COUNT(*) FROM listings JOIN latest USING (city, snap)")
n_active = one("SELECT COUNT(*) FROM avail90 JOIN latest USING (city, snap) WHERE avail_nights > 0")
n_prov = one("SELECT COUNT(*) FROM prov_labels")
pct_bad = one(f"""SELECT 100.0 * COUNT(DISTINCT city || listing_id) / {n_listings}
                  FROM iss_now WHERE sev IN ('High','Medium')""")
exposure_hm = one("SELECT COALESCE(SUM(exposure), 0) FROM iss_now WHERE sev IN ('High','Medium')")
n_alerts = one("""SELECT COUNT(*) FROM health_trend h JOIN latest USING (city, snap) WHERE alert""")

by_issue = q("""SELECT issue, ANY_VALUE(sev) AS sev, COUNT(*) AS listings, SUM(exposure) AS exposure
                FROM iss_now GROUP BY 1 ORDER BY exposure""")
by_city = q(f"""SELECT i.city, i.issue, 100.0 * COUNT(*) / t.n AS pct
                FROM iss_now i JOIN (SELECT city, COUNT(*) AS n FROM listings JOIN latest USING (city, snap)
                                     GROUP BY 1) t USING (city)
                GROUP BY i.city, i.issue, t.n""")
prov_now = q("""
  SELECT h.city, h.provider, h.listings, h.health, h.change, COALESCE(h.alert, FALSE) AS alert,
         COALESCE(SUM(i.priority), 0) AS priority, COALESCE(SUM(i.exposure) FILTER (WHERE i.sev <> 'Low'), 0) AS exposure
  FROM health_trend h JOIN latest USING (city, snap)
  LEFT JOIN iss_now i ON i.city = h.city AND i.provider = h.provider
  GROUP BY ALL ORDER BY priority DESC""")
queue = q("""
  SELECT ANY_VALUE(provider) AS "Provider", city AS "City",
         '…' || RIGHT(CAST(listing_id AS VARCHAR), 4) AS "Listing",
         STRING_AGG(issue, ' + ' ORDER BY w DESC) AS "Issues",
         CASE MAX(w) WHEN 3 THEN 'High' WHEN 2 THEN 'Medium' ELSE 'Low' END AS "Severity",
         CAST(MAX(nights) AS INTEGER) AS "Nights affected",
         ROUND(MAX(exposure)) AS "Exposure ($)",
         STRING_AGG(evidence, ' | ' ORDER BY w DESC) AS "Evidence"
  FROM iss_now WHERE sev IN ('High','Medium')
  GROUP BY city, listing_id ORDER BY SUM(priority) DESC LIMIT 25""")
queue["Exposure ($)"] = queue["Exposure ($)"].map(lambda v: f"${v:,.0f}")

# "Zombie" listings: open, never-changing calendar AND an implausible rate
n_zombie = one("""SELECT COUNT(*) FROM (
  SELECT city, listing_id FROM iss_now WHERE issue IN ('Stale calendar', 'Rate outlier')
  GROUP BY 1, 2 HAVING COUNT(DISTINCT issue) = 2)""")
min_snaps = one("SELECT MIN(n) FROM (SELECT city, COUNT(DISTINCT snap) AS n FROM listings GROUP BY 1)")

print("\n=== RESULTS (latest snapshots) ===")
print(f"Listings monitored: {n_listings:,} ({n_active:,} with availability in the next {WINDOW} days)")
print(f"Providers ({MIN_PROVIDER_LISTINGS}+ listings): {n_prov}")
print(f"Listings with a High/Medium issue: {pct_bad:.1f}%")
print(f"Revenue exposure on High/Medium issues (next {WINDOW} days): ${exposure_hm:,.0f}")
print(f"Provider degradation alerts: {n_alerts}")
print(by_issue.to_string(index=False))

# --------------------------------------------------------------- escalation briefs
briefs_md, briefs_html = [], []
for _, r in prov_now.head(3).iterrows():
    ev = q(f"""SELECT issue, sev, '…' || RIGHT(CAST(listing_id AS VARCHAR), 4) AS listing, evidence
               FROM iss_now WHERE city = '{r.city}' AND provider = '{r.provider}' AND sev <> 'Low'
               ORDER BY priority DESC LIMIT 5""")
    mix = q(f"""SELECT issue, COUNT(*) AS n FROM iss_now WHERE city = '{r.city}' AND provider = '{r.provider}'
                AND sev <> 'Low' GROUP BY 1 ORDER BY 2 DESC""")
    top_issue = mix.issue.iloc[0] if len(mix) else "n/a"
    sev = "High" if r.alert or r.health < 60 else "Medium"
    chg = "" if pd.isna(r.change) else f" ({r.change:+.0f} pts vs previous snapshot)"
    ask = {"Stale calendar": "confirm the availability sync is running and push a full ARI refresh",
           "Rate outlier": "check rate mapping and currency on the flagged listings",
           "Rate jump": "confirm the rate changes were intended, not a mapping or currency error",
           "Unbookable gaps": "review minimum-stay rules against the open gaps in the calendar",
           "Missing licence": "add registration numbers so listings stay compliant and bookable"}.get(top_issue, "review flagged listings")
    lines = [f"### {r.provider} · {r.city} · Severity: {sev}",
             f"- Listings: {int(r.listings)} · Feed health: {r.health:.0f}%{chg}",
             f"- Revenue exposure (next {WINDOW} days): ${r.exposure:,.0f}",
             "- Issue mix: " + ", ".join(f"{a} ({b})" for a, b in zip(mix.issue, mix.n)),
             f"- Ask: {ask}; reply with root cause and ETA.",
             "- Reproduction evidence:"] + [f"  - {e.issue} · listing {e.listing} · {e.evidence}" for e in ev.itertuples()]
    briefs_md.append("\n".join(lines))
    briefs_html.append(f"""<div class="brief"><h3>{html.escape(r.provider)} · {html.escape(r.city)}
      <span class="sev">{sev}</span></h3>
      <p><b>{int(r.listings)}</b> listings · feed health <b>{r.health:.0f}%</b>{html.escape(chg)} ·
      exposure <b>${r.exposure:,.0f}</b></p>
      <p><b>Issue mix:</b> {html.escape(", ".join(f"{a} ({b})" for a, b in zip(mix.issue, mix.n)))}</p>
      <p><b>Ask:</b> {html.escape(ask)}; reply with root cause and ETA.</p>
      <ul>{"".join(f"<li>{html.escape(e.issue)} · listing {html.escape(e.listing)} · {html.escape(e.evidence)}</li>" for e in ev.itertuples())}</ul>
    </div>""")
with open("escalation_briefs.md", "w", encoding="utf-8") as f:
    f.write("# Escalation briefs (auto-generated)\n\n" + "\n\n".join(briefs_md))

# --------------------------------------------------------------- charts
def style(fig, height=380, legend=False):
    fig.update_layout(template="plotly_white", height=height, margin=dict(l=10, r=20, t=10, b=40),
                      font=dict(family="system-ui, -apple-system, Segoe UI, sans-serif", size=13, color=TEXT),
                      hoverlabel=dict(bgcolor="white", font_size=13), showlegend=legend,
                      legend=dict(orientation="h", y=-0.18, x=0), bargap=0.35)
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor=GRID, tickfont_color=TEXT2)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=GRID, tickfont_color=TEXT2)
    return fig
to_div = lambda fig: fig.to_html(full_html=False, include_plotlyjs=False,
                                 config={"displayModeBar": False, "responsive": True})

f1 = go.Figure(go.Bar(x=by_issue.exposure, y=by_issue.issue, orientation="h",
                      marker=dict(color=BLUE, cornerradius=4), customdata=np.c_[by_issue.listings, by_issue.sev],
                      hovertemplate="<b>%{y}</b> (%{customdata[1]})<br>$%{x:,.0f} exposure<br>%{customdata[0]:,} listings<extra></extra>"))
style(f1, 340); f1.update_xaxes(title_text=f"Revenue exposure, next {WINDOW} days ($)", tickprefix="$", title_font_color=TEXT2)

f2 = go.Figure()
order = by_issue.issue.tolist()
for city, color in zip(sorted(by_city.city.unique()), [BLUE, ORANGE]):
    s = by_city[by_city.city == city].set_index("issue").reindex(order)
    f2.add_bar(x=s.pct, y=order, orientation="h", name=city, marker=dict(color=color, cornerradius=4),
               hovertemplate=f"<b>{city}</b><br>%{{y}}: %{{x:.1f}}% of listings<extra></extra>")
style(f2, 340, legend=True); f2.update_layout(barmode="group")
f2.update_xaxes(title_text="% of listings affected", ticksuffix="%", title_font_color=TEXT2)

top = prov_now.head(15).iloc[::-1]
f3 = go.Figure()
for flag, color, name in [(False, BLUE, "Stable"), (True, ORANGE, f"Degradation alert (health down {ALERT_DROP}+ pts)")]:
    s = top[top.alert == flag]
    f3.add_bar(x=s.exposure, y=s.provider + " · " + s.city, orientation="h", name=name,
               marker=dict(color=color, cornerradius=4), customdata=np.c_[s.health, s.listings],
               hovertemplate="<b>%{y}</b><br>Exposure $%{x:,.0f}<br>Health %{customdata[0]:.0f}%"
                             "<br>%{customdata[1]} listings<extra></extra>")
style(f3, 460, legend=True)
f3.update_yaxes(categoryorder="array", categoryarray=list(top.provider + " · " + top.city))
f3.update_xaxes(title_text="High/Medium-severity exposure ($)", tickprefix="$", title_font_color=TEXT2)

# --------------------------------------------------------------- page
tile = lambda v, l: f'<div class="tile"><div class="v">{v}</div><div class="l">{l}</div></div>'
snap_text = "; ".join(f"{c}: " + ", ".join(sorted(d for cc, d, _ in snaps if cc == c)) for c in sorted({s[0] for s in snaps}))
page = f"""<!DOCTYPE html><html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Supply Connectivity Health Monitor | {html.escape(AUTHOR)}</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
 body{{margin:0;font-family:system-ui,-apple-system,"Segoe UI",sans-serif;color:{TEXT};background:#fafafa}}
 main{{max-width:1100px;margin:0 auto;padding:32px 20px 60px}}
 h1{{font-size:30px;margin:0 0 6px}} h2{{font-size:20px;margin:0 0 4px}} h3{{font-size:16px;margin:0 0 6px}}
 .sub,.note{{color:{TEXT2}}} .sub{{font-size:16px;line-height:1.5;margin:0 0 24px}} .note{{font-size:13px;line-height:1.5;margin:8px 0 0}}
 .tiles{{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px;margin-bottom:20px}}
 .tile,.card{{background:#fff;border:1px solid {GRID};border-radius:10px}}
 .tile{{padding:16px 18px}} .tile .v{{font-size:28px;font-weight:650}} .tile .l{{color:{TEXT2};font-size:14px;margin-top:4px;line-height:1.35}}
 .card{{padding:20px;margin-bottom:20px}} .grid2{{display:grid;grid-template-columns:1fr 1fr;gap:20px}}
 @media(max-width:800px){{.grid2{{grid-template-columns:1fr}}}}
 table{{border-collapse:collapse;width:100%;font-size:13px;margin-top:10px}}
 th,td{{text-align:left;padding:7px 8px;border-bottom:1px solid {GRID};vertical-align:top}} th{{color:{TEXT2}}}
 td{{font-variant-numeric:tabular-nums}}
 .briefs{{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:14px;margin-top:12px}}
 .brief{{border:1px solid {GRID};border-radius:8px;padding:14px;font-size:14px;line-height:1.45}}
 .brief p{{margin:4px 0}} .brief ul{{margin:6px 0 0;padding-left:18px;color:{TEXT2};font-size:13px}}
 .sev{{font-size:12px;border:1px solid {TEXT2};border-radius:999px;padding:1px 8px;margin-left:6px;color:{TEXT2};font-weight:500}}
 footer{{color:{TEXT2};font-size:13px}} a{{color:{BLUE}}}
</style></head><body><main>
<h1>Supply Connectivity Health Monitor</h1>
<p class="sub">A connectivity-operations view of short-term rental supply in Montréal and Toronto. Large multi-listing hosts
are treated as supply "providers". Each feed is scored on ARI freshness, bookability, rate integrity, content coverage and
compliance; issues are triaged by severity × revenue exposure and turned into escalation briefs.</p>

<div class="tiles">
 {tile(f"{n_listings:,}", "listings monitored (latest snapshots)")}
 {tile(f"{n_prov}", f"providers with {MIN_PROVIDER_LISTINGS}+ listings")}
 {tile(f"{pct_bad:.0f}%", "of listings with a High or Medium issue")}
 {tile(f"${exposure_hm/1e6:,.1f}M", f"value of affected open nights, next {WINDOW} days, at typical comparable rates")}
 {tile(f"{n_zombie:,}", "“zombie” listings: open, never-changing calendar at an implausible rate")}
 {tile(f"{n_alerts}" if min_snaps >= 3 else "3+ snapshots", f"provider degradation alerts (health down {ALERT_DROP}+ pts)"
       if min_snaps >= 3 else "needed per city for degradation alerts")}
</div>

<div class="grid2">
 <div class="card"><h2>Where the revenue risk is</h2>
  <p class="note">Typical rate of comparable listings × affected available nights, by issue type.</p>{to_div(f1)}</div>
 <div class="card"><h2>Montréal vs Toronto</h2>
  <p class="note">Share of listings affected by each issue type.</p>{to_div(f2)}</div>
</div>

<div class="card"><h2>Provider prioritization</h2>
 <p class="note">Top 15 providers by priority (severity-weighted exposure). Orange = feed health fell {ALERT_DROP}+ points since the
 previous snapshot, the "catch degradation before it becomes a commercial problem" signal.</p>{to_div(f3)}</div>

<div class="card"><h2>Escalation briefs (auto-generated)</h2>
 <p class="note">The three highest-priority providers, written the way a partner escalation would be: severity, impact,
 issue mix, a specific ask and reproduction evidence.</p>
 <div class="briefs">{"".join(briefs_html)}</div></div>

<div class="card"><h2>Triage queue</h2>
 <p class="note">Top 25 High/Medium issues by priority. Listing IDs are truncated for privacy.</p>
 {queue.to_html(index=False, border=0)}</div>

<div class="card"><h2>Method &amp; limitations</h2><p class="note">
<b>Data:</b> Inside Airbnb quarterly snapshots ({html.escape(snap_text)}), listings and 365-day calendars, CC BY 4.0.
<b>Rules:</b> <i>Stale calendar</i> = no availability change across 60+ dates covered by consecutive snapshots while nights
remain open. <i>Rate outlier</i> = robust z ≥ 4 vs listings with the same room type and bedrooms, or under $15 / over $5,000.
<i>Rate jump</i> = 5× change between snapshots. <i>Unbookable gaps</i> = 20%+ of open nights in runs shorter than the minimum
stay. <i>Missing licence</i> applies only to minimum stays under 30 nights and is treated as a compliance note (Low), not a
connectivity defect. <i>Exposure</i> values affected nights at the median rate of comparable listings, so a mispriced listing is
not valued at its own suspect price. <i>Health</i> = share of a provider's listings with no High/Medium issue.
<b>Limitations:</b> Inside Airbnb data is collected from Airbnb's public site, so some flags may reflect collection artifacts
or deliberate host choices (e.g. long minimum stays under local short-term-rental rules) rather than true defects; this is a
feed-health screen that prioritizes what to investigate, not a finding of fault. Hosts are anonymized.
</p></div>
<footer>Built by {html.escape(AUTHOR)} · <a href="https://www.mirnaneves.com">mirnaneves.com</a> ·
Data: <a href="https://insideairbnb.com">Inside Airbnb</a> (CC BY 4.0). Independent analysis, not affiliated with Airbnb.</footer>
</main></body></html>"""

os.makedirs("dashboard", exist_ok=True)
with open("dashboard/index.html", "w", encoding="utf-8") as f:
    f.write(page)
print("\nSaved dashboard/index.html and escalation_briefs.md")
