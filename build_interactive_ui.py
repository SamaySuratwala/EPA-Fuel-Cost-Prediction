"""Build zero-dependency Motomachi Obsidian & Gold Interactive EV/ICE/HEV Physics Explorer HTML.

Reads verified MY2020-2027 EPA dynamometer, 20F cold-temperature, WTW carbon, Mondrian CQR,
and Rockets-and-Feathers WTI pass-through metrics from `output/results_summary_v3.json`
and generates `output/interactive_ev_explorer.html`.
"""

from __future__ import annotations

import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SUMMARY_PATH = ROOT / "output" / "results_summary_v3.json"
OUT_HTML = ROOT / "output" / "interactive_ev_explorer.html"


def build_interactive_ev_explorer(summary_path: Path = SUMMARY_PATH, out_html: Path = OUT_HTML) -> Path:
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    ev = data["ev_wtw_carbon"]
    dyno = data["epa_testcar_2020_2027"]
    taut = data["v1_tautology_audit"]
    wti = data["wti_retail_passthrough"]
    rf_g = wti["rockets_and_feathers_gas"]
    rf_d = wti["rockets_and_feathers_diesel"]

    grid_rows = "".join(
        f"<tr><td class='txt'><strong>{html.escape(g['grid'].replace('_', ' '))}</strong></td>"
        f"<td class='num'>{g['grid_gco2_kwh']:.1f}</td>"
        f"<td class='num em'>{g['bev_wtw_gco2_mi']:.1f}</td>"
        f"<td class='num'>{g['hev_wtw_gco2_mi']:.1f}</td>"
        f"<td class='num'>{g['ice_wtw_gco2_mi']:.1f}</td>"
        f"<td class='num gold'>-{g['bev_vs_ice_reduction_pct']:.1f}%</td>"
        f"<td class='num em'>-{g['bev_vs_hev_reduction_pct']:.1f}%</td>"
        f"<td class='txt mut'>{html.escape(g['source'])}</td></tr>"
        for g in ev["regional_wtw_comparison"]
    )

    js_anchors = json.dumps(
        {
            "bev_kwh_100mi": float(ev["median_bev_dyno_kwh_per_100mi"]),
            "ice_mpg": float(ev["median_std_ice_dyno_mpg"]),
            "hev_mpg": float(ev["median_high_eff_hev_dyno_mpg"]),
            "cold_20f_inc": float(ev["cold_20f_energy_increase_pct"]) / 100.0,
            "gas_gco2_gal": float(ev["assumptions"]["epa_ttw_gco2_per_gal"]),
            "wtw_gas_mult": float(ev["assumptions"]["wtw_gas_upstream_mult"]),
            "wtw_ev_mult": float(ev["assumptions"]["wtw_ev_charging_td_mult"]),
            "wh_per_1000lbs": float(ev["bev_physics_model"]["coef_wh_per_1000lbs"]),
        }
    )

    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>EPA Fuel Economy &amp; EV Energy Physics Explorer v4 — Motomachi Terminal</title>
<style>
:root{{--bg:#080b10;--s1:#0f141d;--s2:#161d2a;--bd:rgba(255,255,255,.08);--bdg:rgba(212,168,83,.35);
--ink:#f1f5f9;--ink2:#cbd5e1;--mut:#7c8ba1;--gold:#d4a853;--em:#34d399;--sky:#60a5fa;--rose:#f87171}}
*{{box-sizing:border-box}}
body{{font-family:system-ui,-apple-system,'Segoe UI',sans-serif;background:radial-gradient(ellipse at top,#111927 0%,var(--bg) 64%);color:var(--ink);margin:0;line-height:1.5}}
.shell{{max-width:1360px;margin:0 auto;padding:24px 22px 56px}}
.masthead{{border-bottom:1px solid var(--bdg);padding-bottom:14px;margin-bottom:18px}}
.kicker{{font-size:11px;letter-spacing:.2em;text-transform:uppercase;color:var(--gold);font-weight:700;margin-bottom:4px}}
h1,h2,h3{{font-family:Georgia,'Palatino Linotype',serif;color:#fff;margin:0 0 10px}}
h1{{font-size:27px}} h2{{font-size:19px}} h3{{font-size:15px;color:var(--gold)}}
.kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(175px,1fr));gap:10px;margin-bottom:18px}}
.kpi{{background:linear-gradient(180deg,var(--s1),rgba(15,20,29,.84));border:1px solid var(--bd);border-top:2px solid var(--gold);border-radius:10px;padding:13px}}
.kpi .v{{font-family:Georgia,serif;font-size:22px;font-weight:700;color:#fff;font-variant-numeric:tabular-nums}}
.kpi .l{{font-size:10.8px;color:var(--mut);text-transform:uppercase;letter-spacing:.06em;margin-top:4px}}
.panel{{background:var(--s1);border:1px solid var(--bd);border-radius:12px;padding:18px 20px;margin-bottom:18px}}
.two-col{{display:grid;grid-template-columns:repeat(auto-fit,minmax(450px,1fr));gap:16px}}
.presets{{display:flex;flex-wrap:wrap;gap:6px;margin-bottom:12px}}
.pbtn{{background:var(--s2);border:1px solid var(--bd);color:var(--ink2);border-radius:7px;padding:5px 10px;font-size:11.5px;cursor:pointer}}
.pbtn:hover,.pbtn.active{{border-color:var(--gold);color:var(--gold);background:rgba(212,168,83,.14)}}
.ctrl-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px;margin-bottom:14px}}
.ctrl-grid label{{display:flex;flex-direction:column;gap:5px;font-size:12px;color:var(--ink2);background:var(--s2);border:1px solid var(--bd);border-radius:8px;padding:10px 12px}}
input[type=range]{{accent-color:var(--gold);cursor:pointer}}
.out-box{{margin-top:12px;padding:12px 14px;background:#0a0e15;border-left:3px solid var(--gold);border-radius:6px;font-size:13px}}
.tbl-wrap{{overflow:auto;border:1px solid var(--bd);border-radius:9px}}
table{{border-collapse:collapse;width:100%;font-size:12.4px;background:var(--s1)}}
th,td{{padding:8px 10px;border-bottom:1px solid rgba(255,255,255,.05);text-align:right;white-space:nowrap}}
th:first-child,td.txt{{text-align:left}}
th{{background:var(--s2);color:var(--gold);font-size:11px;text-transform:uppercase;letter-spacing:.05em}}
td.num{{font-family:'Cascadia Mono',Consolas,monospace;font-variant-numeric:tabular-nums}}
.em{{color:var(--em)}} .gold{{color:var(--gold)}} .mut{{color:var(--mut)}} .rose{{color:var(--rose)}}
</style></head><body>
<div class="shell">
<header class="masthead">
  <div class="kicker">EPA Fuel Economy &amp; Energy Physics Engine v4 &middot; Zero-Dependency Interactive Lab</div>
  <h1>MY2020&ndash;2027 BEV vs. HEV vs. ICE Well-to-Wheels Carbon &amp; Cold-Weather Explorer</h1>
  <p class="mut">Grounded in {dyno['n_clean_rows']:,} EPA dynamometer runs, {ev['n_ev_dyno_rows']:,} BEV dyno tests (+{ev['cold_20f_energy_increase_pct']:.1f}% 20&deg;F cold penalty), Mondrian CQR 90% PIs, and {wti['n_weeks']:,} weeks of EIA WTI-to-retail pass-through.</p>
</header>

<div class="kpis">
  <div class="kpi"><div class="v">{dyno['best_gpm_r2_trad']:.4f}</div><div class="l">MY26&ndash;27 OOS Dyno R&sup2; ({dyno['best_model']})</div></div>
  <div class="kpi"><div class="v">+{ev['cold_20f_energy_increase_pct']:.1f}%</div><div class="l">20&deg;F Cold BEV Energy Penalty (-{ev['cold_20f_range_loss_pct']:.0f}% Range)</div></div>
  <div class="kpi"><div class="v">{ev['breakeven_grid_vs_hev_gco2_kwh']:.0f} g/kWh</div><div class="l">Mild Grid Breakeven vs 50.9 MPG HEV</div></div>
  <div class="kpi"><div class="v">{taut['exact_match_pct']:.2f}%</div><div class="l">v1 Annual Fuel Cost Tautology Audit</div></div>
  <div class="kpi"><div class="v">p={rf_g['fast_2w_wald_p']:.4f}</div><div class="l">Gas Rockets &amp; Feathers (2W Wald)</div></div>
</div>

<section class="panel">
  <h2>1. Live Interactive Cold-Weather &amp; Grid Carbon Breakeven Simulator</h2>
  <div class="presets">
    <button class="pbtn active" onclick="setGrid(35, 0.30, 7.10, 44, this)">France RTE Nuclear (35 g/kWh)</button>
    <button class="pbtn" onclick="setGrid(63, 0.31, 6.80, 44, this)">UK NESO Live (63 g/kWh)</button>
    <button class="pbtn" onclick="setGrid(233, 0.13, 2.95, 47, this)">US ERCOT Texas (233 g/kWh)</button>
    <button class="pbtn" onclick="setGrid(289, 0.16, 3.25, 38, this)">US PJM Mid-Atlantic (289 g/kWh)</button>
    <button class="pbtn" onclick="setGrid(370, 0.17, 3.50, 68, this)">US eGRID Avg Mild (370 g/kWh)</button>
    <button class="pbtn" onclick="setGrid(320, 0.16, 3.25, 20, this)">US PJM 20&deg;F Cold Snap</button>
    <button class="pbtn" onclick="setGrid(650, 0.15, 3.50, 32, this)">Coal-Heavy Stress (650 g/kWh)</button>
  </div>
  <div class="ctrl-grid">
    <label>Ambient Temperature: <strong id="v-temp">44&deg;F</strong>
      <input id="s-temp" type="range" min="0" max="95" step="1" value="44" oninput="upd()">
    </label>
    <label>Grid Carbon Intensity: <strong id="v-grid">35 gCO2/kWh</strong>
      <input id="s-grid" type="range" min="20" max="850" step="5" value="35" oninput="upd()">
    </label>
    <label>Gasoline Retail Price: <strong id="v-gas">$7.10/gal</strong>
      <input id="s-gas" type="range" min="2.00" max="8.50" step="0.05" value="7.10" oninput="upd()">
    </label>
    <label>Retail Electricity Rate: <strong id="v-elec">$0.30/kWh</strong>
      <input id="s-elec" type="range" min="0.06" max="0.50" step="0.01" value="0.30" oninput="upd()">
    </label>
    <label>BEV Curb Weight (Physics): <strong id="v-wt">4,500 lbs</strong>
      <input id="s-wt" type="range" min="3200" max="7000" step="100" value="4500" oninput="upd()">
    </label>
    <label>Annual Driving Distance: <strong id="v-mi">15,000 mi/yr</strong>
      <input id="s-mi" type="range" min="5000" max="30000" step="1000" value="15000" oninput="upd()">
    </label>
  </div>
  <div class="two-col">
    <div>
      <h3>Well-to-Wheels Emissions (gCO2 / mile)</h3>
      <div id="svg-co2"></div>
    </div>
    <div>
      <h3>Annual Operating Energy Cost ($ / year)</h3>
      <div id="svg-cost"></div>
    </div>
  </div>
  <div id="verdict" class="out-box"></div>
</section>

<section class="panel">
  <h2>2. Verified Regional Grid Well-to-Wheels Comparison (Mild 68&deg;F EPA Dyno Baseline)</h2>
  <div class="tbl-wrap"><table>
    <thead><tr><th>Grid Region</th><th>Grid gCO2/kWh</th><th>BEV WTW g/mi</th><th>HEV WTW g/mi</th><th>ICE WTW g/mi</th><th>BEV vs ICE</th><th>BEV vs HEV</th><th>Primary Source</th></tr></thead>
    <tbody>{grid_rows}</tbody>
  </table></div>
</section>

<section class="panel">
  <h2>3. WTI-to-Retail Asymmetric Pass-Through (&ldquo;Rockets &amp; Feathers&rdquo;, 1994&ndash;2026)</h2>
  <div class="kpis" style="margin-bottom:0">
    <div class="kpi"><div class="v">+${rf_g['fast_2w_pos_per_10bbl']:.3f} vs -${rf_g['fast_2w_neg_per_10bbl']:.3f}</div><div class="l">Gas 2W Pass-Through per $10/bbl WTI (p={rf_g['fast_2w_wald_p']:.4f})</div></div>
    <div class="kpi"><div class="v">+${rf_d['fast_2w_pos_per_10bbl']:.3f} vs -${rf_d['fast_2w_neg_per_10bbl']:.3f}</div><div class="l">Diesel 2W Pass-Through per $10/bbl WTI (p={rf_d['fast_2w_wald_p']:.4f})</div></div>
    <div class="kpi"><div class="v">${wti['household_annual_cost_var95_usd']:.0f} / ${wti['household_annual_cost_var99_usd']:.0f}</div><div class="l">Household Annual Fuel VaR95 / VaR99 (15k mi)</div></div>
  </div>
</section>
</div>
<script>
const A = {js_anchors};
function setGrid(g, e, gas, t, btn){{
  document.querySelectorAll('.pbtn').forEach(b=>b.classList.remove('active'));
  if(btn) btn.classList.add('active');
  document.getElementById('s-grid').value = g;
  document.getElementById('s-elec').value = e;
  document.getElementById('s-gas').value = gas;
  document.getElementById('s-temp').value = t;
  upd();
}}
function renderBars(elId, rows, unit){{
  const mx = Math.max(...rows.map(r=>r.v), 1) * 1.15;
  let svg = '<svg viewBox="0 0 540 164" width="100%" style="background:#0a0e15;border:1px solid rgba(255,255,255,.07);border-radius:8px">';
  rows.forEach((r,i)=>{{
    const y = 16 + i*36, w = Math.max(5, Math.round((r.v/mx)*285));
    svg += `<text x="10" y="${{y+16}}" fill="#cbd5e1" font-size="11.5" font-family="system-ui,sans-serif">${{r.l}}</text>`;
    svg += `<rect x="160" y="${{y}}" width="285" height="22" rx="4" fill="#161d2a"/>`;
    svg += `<rect x="160" y="${{y}}" width="${{w}}" height="22" rx="4" fill="${{r.c}}" fill-opacity="0.88"/>`;
    svg += `<text x="453" y="${{y+16}}" fill="#f8fafc" font-size="11.5" font-family="Consolas,monospace">${{r.txt}}</text>`;
  }});
  svg += '</svg>';
  document.getElementById(elId).innerHTML = svg;
}}
function upd(){{
  const temp = +document.getElementById('s-temp').value;
  const grid = +document.getElementById('s-grid').value;
  const gas  = +document.getElementById('s-gas').value;
  const elec = +document.getElementById('s-elec').value;
  const wt   = +document.getElementById('s-wt').value;
  const mi   = +document.getElementById('s-mi').value;
  document.getElementById('v-temp').innerHTML = temp + '&deg;F';
  document.getElementById('v-grid').textContent = grid + ' gCO2/kWh';
  document.getElementById('v-gas').textContent = '$' + gas.toFixed(2) + '/gal';
  document.getElementById('v-elec').textContent = '$' + elec.toFixed(2) + '/kWh';
  document.getElementById('v-wt').textContent = wt.toLocaleString() + ' lbs';
  document.getElementById('v-mi').textContent = mi.toLocaleString() + ' mi/yr';

  // Cold-temperature multiplier interpolated from EPA 20F cold-dyno test (+56.3%)
  const coldFrac = temp >= 68 ? 0 : Math.min(1.42, (68 - temp) / (68 - 20));
  const coldMult = 1.0 + coldFrac * A.cold_20f_inc;
  // Curb weight adjustment around 4,500 lb median BEV using verified EPA regression (+18.88 Wh/mi per 1,000 lbs)
  const wtAdjKwh100 = A.bev_kwh_100mi + ((wt - 4500) / 1000.0) * (A.wh_per_1000lbs / 10.0);
  const kwhMiMild = (wtAdjKwh100 / 100.0) * A.wtw_ev_mult;
  const kwhMiTemp = kwhMiMild * coldMult;

  const bevCo2Mild = kwhMiMild * grid;
  const bevCo2Temp = kwhMiTemp * grid;
  const hevCo2 = (A.gas_gco2_gal * A.wtw_gas_mult) / A.hev_mpg;
  const iceCo2 = (A.gas_gco2_gal * A.wtw_gas_mult) / A.ice_mpg;
  const beGridHev = hevCo2 / kwhMiTemp;

  const bevYr = kwhMiTemp * elec * mi;
  const bevMildYr = kwhMiMild * elec * mi;
  const hevYr = (mi / A.hev_mpg) * gas;
  const iceYr = (mi / A.ice_mpg) * gas;

  renderBars('svg-co2', [
    {{l:`BEV (${{temp}}°F Cold-Adj)`, v:bevCo2Temp, c:bevCo2Temp < hevCo2 ? '#34d399' : '#f87171', txt:bevCo2Temp.toFixed(1)+' g/mi'}},
    {{l:'BEV (Mild 68°F)', v:bevCo2Mild, c:'#60a5fa', txt:bevCo2Mild.toFixed(1)+' g/mi'}},
    {{l:'50.9 MPG HEV', v:hevCo2, c:'#d4a853', txt:hevCo2.toFixed(1)+' g/mi'}},
    {{l:'30.2 MPG Std ICE', v:iceCo2, c:'#94a3b8', txt:iceCo2.toFixed(1)+' g/mi'}}
  ]);
  renderBars('svg-cost', [
    {{l:`BEV (${{temp}}°F)`, v:bevYr, c:bevYr < hevYr ? '#34d399' : '#f59e0b', txt:'$'+Math.round(bevYr).toLocaleString()+'/yr'}},
    {{l:'BEV (Mild 68°F)', v:bevMildYr, c:'#60a5fa', txt:'$'+Math.round(bevMildYr).toLocaleString()+'/yr'}},
    {{l:'50.9 MPG HEV', v:hevYr, c:'#d4a853', txt:'$'+Math.round(hevYr).toLocaleString()+'/yr'}},
    {{l:'30.2 MPG Std ICE', v:iceYr, c:'#94a3b8', txt:'$'+Math.round(iceYr).toLocaleString()+'/yr'}}
  ]);
  const co2Diff = ((hevCo2 - bevCo2Temp)/hevCo2 * 100);
  const yrSaveHev = hevYr - bevYr;
  document.getElementById('verdict').innerHTML =
    `<strong>Cold Energy Multiplier at ${{temp}}&deg;F:</strong> ${{coldMult.toFixed(2)}}x &nbsp;|&nbsp; ` +
    `<strong>WTW Carbon vs 50.9 MPG HEV:</strong> <strong class="${{co2Diff>=0?'em':'rose'}}">${{co2Diff>=0?'-':'+'}}${{Math.abs(co2Diff).toFixed(1)}}%</strong> ` +
    `(Grid Breakeven at ${{temp}}&deg;F: <strong>${{Math.round(beGridHev)}} gCO2/kWh</strong>)<br>` +
    `<strong>Annual Cost vs HEV:</strong> <strong class="${{yrSaveHev>=0?'em':'rose'}}">${{yrSaveHev>=0?'Saves $':'Costs +$'}}${{Math.abs(Math.round(yrSaveHev)).toLocaleString()}}/yr</strong> ` +
    `&nbsp;|&nbsp; <strong>10-Year Savings vs ICE:</strong> <strong class="gold">$${{Math.round((iceYr-bevYr)*10).toLocaleString()}}</strong>`;
}}
upd();
</script></body></html>"""

    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(page, encoding="utf-8")
    return out_html


if __name__ == "__main__":
    p = build_interactive_ev_explorer()
    print(f"Built Motomachi EV Physics Explorer -> {p} ({p.stat().st_size:,} bytes)")
