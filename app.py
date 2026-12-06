"""DSI490 — Motor insurance policy recommendation (XGBClassifier from Model_9_FE_FS_v3)."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Policy Recommender", page_icon="🚗", layout="wide")

CLASS_COLORS = {"CC": "#6676ee", "COMP_E": "#20b9a9", "COMP_N": "#efb04c", "TP": "#a68be2", "TPG": "#ea8096"}
WEAK_CLASSES = {"COMP_N", "TP"}
LABELS = {
    "year": "Year (year)",
    "business_type": "Business type (business_type)",
    "driver_age": "Driver age (driver_age)",
    "vehicle_age": "Vehicle age (vehicle_age)",
    "age_driving_licence": "Years licensed (age_driving_licence)",
    "fuel_type": "Fuel type (fuel_type)",
    "vehicle_value": "Vehicle value (vehicle_value)",
    "seats": "Seats (seats)",
    "power_to_weight_ratio": "Power-to-weight ratio (power_to_weight_ratio)",
    "vehicle_brand": "Vehicle brand (vehicle_brand)",
    "municipality_type": "Municipality type (municipality_type)",
    "circulation_area": "Circulation area (circulation_area)",
    "value_per_seat": "Value per seat (value_per_seat)",
    "licence_experience_ratio": "Licence experience ratio (licence_experience_ratio)",
}
INPUT_COLS = ["year", "business_type", "driver_age", "vehicle_age", "age_driving_licence", "fuel_type",
              "vehicle_value", "seats", "power_to_weight_ratio", "vehicle_brand",
              "municipality_type", "circulation_area"]


@st.cache_resource
def load_model():
    # preprocessing (encoder + scaler) lives in joblib; XGBoost is stored as JSON, which loads on every OS
    from sklearn.pipeline import Pipeline
    from xgboost import XGBClassifier

    b = joblib.load(ROOT / "model" / "preprocess.joblib")
    xgb = XGBClassifier()
    xgb.load_model(ROOT / "model" / "xgb_model.json")
    b["pipeline"] = Pipeline(b.pop("preprocess").steps + [("model", xgb)])
    return b


@st.cache_data
def load_json(name):
    return json.loads((ROOT / "data" / name).read_text(encoding="utf-8"))


bundle = load_model()
PIPE, CLASSES, FEATURES = bundle["pipeline"], np.array(bundle["classes"]), bundle["model_features"]
DASH = load_json("dashboard.json")
DIST = load_json("distributions.json")


def add_ratio_features(d):
    d = d.copy()
    d["value_per_seat"] = d["vehicle_value"] / d["seats"]
    d["licence_experience_ratio"] = d["age_driving_licence"] / d["driver_age"]
    return d


def prepare(df):
    df = df.copy()
    for c in ["year", "business_type", "fuel_type", "vehicle_brand", "municipality_type", "circulation_area"]:
        if c != "year":
            df[c] = df[c].astype(str)
    for c in ["driver_age", "vehicle_age", "age_driving_licence", "vehicle_value", "seats", "power_to_weight_ratio"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["year"] = pd.to_numeric(df["year"], errors="coerce").astype("Int64")
    return add_ratio_features(df)[FEATURES]


def predict(df):
    proba = PIPE.predict_proba(prepare(df))
    order = np.argsort(-proba, axis=1)
    return proba, order


# ---------------------------------------------------------------- explanation helpers (SHAP + Knowledge Graph)
# SHAP uses XGBoost's built-in TreeSHAP (pred_contribs) on the same XGBClassifier that ranks the policies,
# so the explanation always matches the ranking shown. Values are contributions to the raw class score
# (log-odds before softmax), not probabilities.
PROFILE_FEATURES = ("driver_age", "age_driving_licence", "business_type", "municipality_type", "circulation_area")
VEHICLE_FEATURES = ("vehicle_age", "vehicle_value", "seats", "power_to_weight_ratio", "fuel_type", "vehicle_brand")
SHAP_NAMES = {
    "driver_age": "Driver age", "age_driving_licence": "Years licensed", "vehicle_age": "Vehicle age",
    "vehicle_value": "Vehicle value", "seats": "Seats", "power_to_weight_ratio": "Power-to-weight ratio",
    "business_type": "Business type", "fuel_type": "Fuel type", "vehicle_brand": "Vehicle brand",
    "municipality_type": "Municipality type", "circulation_area": "Circulation area",
    "licence_experience_ratio": "Licence experience ratio", "value_per_seat": "Value per seat", "year": "Year",
}


def _source_feature(encoded_name):
    """'categorical__vehicle_brand_TOYOTA' -> 'vehicle_brand' ; 'numeric__seats' -> 'seats'."""
    name = encoded_name.split("__", 1)[1]
    for c in sorted(bundle["categorical_cols"], key=len, reverse=True):
        if name == c or name.startswith(c + "_"):
            return c
    return name


@st.cache_data(show_spinner=False)
def shap_table(row_records):
    """SHAP per original feature (rows) x policy (columns) for one customer, plus the base value row."""
    import xgboost as xgb

    row = pd.DataFrame(row_records)
    x = PIPE[:-1].transform(prepare(row))
    contrib = PIPE[-1].get_booster().predict(xgb.DMatrix(x), pred_contribs=True)[0]  # (classes, encoded + 1)
    encoded = PIPE.named_steps["encoder"].get_feature_names_out()
    by_feature = pd.DataFrame(contrib[:, :-1].T, index=[_source_feature(n) for n in encoded], columns=CLASSES)
    table = by_feature.groupby(level=0).sum().reindex(FEATURES)
    base = pd.Series(contrib[:, -1], index=CLASSES)
    return table, base


def feature_value_text(feature, prepared_row):
    v = prepared_row[feature]
    if isinstance(v, (float, np.floating)):
        return f"{v:,.2f}".rstrip("0").rstrip(".")
    return str(v)


# Knowledge Graph for one request, adapted from the team's Apps Script page (gas/Index.html):
# Customer -> Profile / Vehicle -> each entered value. Built in memory from the form input only; nothing is stored.
# business_type stays a model input but is not drawn, following the agreed KG scope.
KG_HTML = r"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
*{box-sizing:border-box}body{margin:0;background:transparent;color:#1b3047;font:13px/1.55 'Inter','Segoe UI','Noto Sans Thai',sans-serif}
.wrap{display:grid;grid-template-columns:1fr;gap:12px}
.graph{border:1px solid #e1e8ef;border-radius:12px;background:#fbfcfe;overflow:hidden}
.graph svg{width:100%;height:auto;display:block}
.side{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;align-items:start}
.detail,.group{border:1px solid #e1e8ef;border-radius:12px;background:#fff;padding:12px 14px}
.detail h3,.group h3{margin:0 0 6px;font-size:13px;color:#102033}
.detail p,.group p{margin:3px 0;color:#4f6680;font-size:12px}
.detail{min-height:170px;border-color:#cce9e6;background:#f2fbf9}
.kicker{font-size:9px;letter-spacing:1.8px;font-weight:800;color:#08a89b;margin-bottom:4px}
.edge{fill:none;stroke:#9aabbd;stroke-width:1.6;pointer-events:none}
.edge-hit{fill:none;stroke:transparent;stroke-width:20;cursor:pointer;pointer-events:stroke}
.edge-group:hover .edge,.edge-group.active .edge{stroke:#15978f;stroke-width:2.4}
.edge-label{font:12px 'Inter','Segoe UI','Noto Sans Thai',sans-serif;fill:#4f6680;pointer-events:none;paint-order:stroke;stroke:#fbfcfe;stroke-width:4px;stroke-linejoin:round}
.node{cursor:pointer}.node:hover ellipse,.node.active ellipse{stroke:#15978f;stroke-width:2.5}
.node-label{font:600 15px 'Inter','Segoe UI','Noto Sans Thai',sans-serif;pointer-events:none}
.node-sub{font:11px 'Inter','Segoe UI','Noto Sans Thai',sans-serif;fill:#6d7f93;pointer-events:none}
.legend{display:flex;gap:14px;flex-wrap:wrap;margin:0 0 10px;color:#6d7f93;font-size:11px}
.dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:5px;vertical-align:-1px;border:1px solid #c9d4df}
@media(max-width:760px){.side{grid-template-columns:1fr}}
</style></head><body>
<div class="legend"><span><i class="dot" style="background:#15978f"></i>Customer</span><span><i class="dot" style="background:#e4e7fd"></i>Profile</span><span><i class="dot" style="background:#112037"></i>Vehicle</span><span><i class="dot" style="background:#f3f1ff"></i>Profile values</span><span><i class="dot" style="background:#e6f6f4"></i>Vehicle values</span></div>
<div class="wrap"><div id="graph" class="graph"></div><div class="side"><div id="detail" class="detail"></div><div id="gProfile" class="group"></div><div id="gVehicle" class="group"></div></div></div>
<script>
const DATA = __KG_DATA__;
const profile = DATA.profile, vehicle = DATA.vehicle;
function esc(s){return String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))}
const TH = {driver_age:'Driver age',age_driving_licence:'Years licensed',municipality_type:'Municipality type',circulation_area:'Circulation area',vehicle_age:'Vehicle age',vehicle_value:'Declared vehicle value',seats:'Seats',power_to_weight_ratio:'Power-to-weight ratio',fuel_type:'Fuel type',vehicle_brand:'Vehicle brand'};
const NAMES = {municipality_type:{I:'Inland',C:'Coastal',IS:'Islands'},circulation_area:{U:'Urban',R:'Rural'},fuel_type:{D:'Diesel',G:'Gasoline'}};
const shown = (k,v)=>(NAMES[k]&&NAMES[k][v])?NAMES[k][v]+' ('+v+')':(k==='vehicle_value'?Number(v).toLocaleString():v);
const profileDefs=[
  {key:'age_driving_licence',label:'has licence duration',fmt:v=>v+' years'},
  {key:'municipality_type',label:'lives in municipality type',fmt:v=>shown('municipality_type',v)},
  {key:'circulation_area',label:'uses vehicle in area',fmt:v=>shown('circulation_area',v)},
  {key:'driver_age',label:'has driver age',fmt:v=>v+' years old'}];
const vehicleDefs=[
  {key:'fuel_type',label:'uses fuel type',fmt:v=>shown('fuel_type',v)},
  {key:'vehicle_brand',label:'has brand',fmt:v=>v},
  {key:'power_to_weight_ratio',label:'has power-to-weight ratio',fmt:v=>v+' kg/hp'},
  {key:'vehicle_age',label:'has vehicle age',fmt:v=>v+' years'},
  {key:'vehicle_value',label:'has declared value',fmt:v=>Number(v).toLocaleString()},
  {key:'seats',label:'has seat count',fmt:v=>v+' seats'}];
const core=[
  {id:'Customer',label:'Customer',x:365,y:130,rx:88,ry:70,fill:'#15978f',ink:'#ffffff'},
  {id:'Profile',label:'Profile',x:700,y:270,rx:115,ry:58,fill:'#e4e7fd',ink:'#26306b'},
  {id:'Vehicle',label:'Vehicle',x:365,y:545,rx:115,ry:58,fill:'#112037',ink:'#ffffff'}];
const attrs=[];
profileDefs.forEach((d,i)=>attrs.push({id:'Profile:'+d.key,label:d.fmt(profile[d.key]),feature:d.key,relation:d.label,group:'Profile',value:profile[d.key],x:1010,y:70+i*110,rx:112,ry:40,fill:'#f3f1ff',ink:'#26306b'}));
vehicleDefs.forEach((d,i)=>{const left=i<3,slot=i%3;attrs.push({id:'Vehicle:'+d.key,label:d.fmt(vehicle[d.key]),feature:d.key,relation:d.label,group:'Vehicle',value:vehicle[d.key],x:left?130:680,y:420+slot*125,rx:112,ry:40,fill:'#e6f6f4',ink:'#0b5e58'})});
const edges=[{source:'Customer',target:'Profile',label:'has profile'},{source:'Customer',target:'Vehicle',label:'provides vehicle'},
  ...profileDefs.map(d=>({source:'Profile',target:'Profile:'+d.key,label:d.label,feature:d.key,value:profile[d.key]})),
  ...vehicleDefs.map(d=>({source:'Vehicle',target:'Vehicle:'+d.key,label:d.label,feature:d.key,value:vehicle[d.key]}))];
const nodes=[...core,...attrs], byId=Object.fromEntries(nodes.map(n=>[n.id,n]));
function edgePath(e,i){const a=byId[e.source],b=byId[e.target];const dx=b.x-a.x,dy=b.y-a.y,len=Math.hypot(dx,dy)||1,ux=dx/len,uy=dy/len;
  const ra=1/Math.sqrt(ux*ux/(a.rx*a.rx)+uy*uy/(a.ry*a.ry)),rb=1/Math.sqrt(ux*ux/(b.rx*b.rx)+uy*uy/(b.ry*b.ry));
  const sx=a.x+ux*(ra+5),sy=a.y+uy*(ra+5),ex=b.x-ux*(rb+11),ey=b.y-uy*(rb+11),vx=ex-sx,vy=ey-sy,nx=-vy/len,ny=vx/len;
  const bend=Math.sign(dy||((i%2)?1:-1))*Math.min(30,12+Math.abs(dx)*.016);
  const c1x=sx+vx*.34+nx*bend,c1y=sy+vy*.34+ny*bend,c2x=sx+vx*.72+nx*bend,c2y=sy+vy*.72+ny*bend,t=.5,m=1-t;
  const mx=m*m*m*sx+3*m*m*t*c1x+3*m*t*t*c2x+t*t*t*ex,my=m*m*m*sy+3*m*m*t*c1y+3*m*t*t*c2y+t*t*t*ey;
  const tx=3*m*m*(c1x-sx)+6*m*t*(c2x-c1x)+3*t*t*(ex-c2x),ty=3*m*m*(c1y-sy)+6*m*t*(c2y-c1y)+3*t*t*(ey-c2y);
  let ang=Math.atan2(ty,tx)*180/Math.PI;if(ang>90||ang<-90)ang+=180;
  return {d:`M ${sx} ${sy} C ${c1x} ${c1y}, ${c2x} ${c2y}, ${ex} ${ey}`,mx,my:my-8,ang}}
const marker='<defs><marker id="arr" markerWidth="9" markerHeight="9" refX="7" refY="4" orient="auto"><path d="M0 0L8 4L0 8Z" fill="#9aabbd"/></marker></defs>';
const paths=edges.map((e,i)=>edgePath(e,i));
const edgeSvg=edges.map((e,i)=>{const p=paths[i];return `<g class="edge-group" data-edge="${i}"><path class="edge" d="${p.d}" marker-end="url(#arr)"/><path class="edge-hit" d="${p.d}"/></g>`}).join('');
const labelSvg=edges.map((e,i)=>{const p=paths[i];return `<text class="edge-label" x="${p.mx}" y="${p.my}" text-anchor="middle" transform="rotate(${p.ang} ${p.mx} ${p.my})">${esc(e.label)}</text>`}).join('');
const nodeSvg=nodes.map(n=>{const sub=n.feature?`<text class="node-sub" x="${n.x}" y="${n.y+20}" text-anchor="middle">${esc(n.feature)}</text>`:'';const dy=n.feature?-2:5;
  return `<g class="node" tabindex="0" role="button" data-node="${esc(n.id)}"><ellipse cx="${n.x}" cy="${n.y}" rx="${n.rx}" ry="${n.ry}" fill="${n.fill}" stroke="#c9d4df" stroke-width="1"/><text class="node-label" x="${n.x}" y="${n.y+dy}" text-anchor="middle" fill="${n.ink}">${esc(n.label)}</text>${sub}</g>`}).join('');
document.getElementById('graph').innerHTML=`<svg viewBox="0 0 1200 760" role="img" aria-label="Customer Knowledge Graph: Customer, Profile, Vehicle and entered values">${marker}${edgeSvg}${nodeSvg}${labelSvg}</svg>`;
const detail=document.getElementById('detail');
function clearActive(){document.querySelectorAll('.active').forEach(x=>x.classList.remove('active'))}
function list(keys,props){return keys.map(k=>`<p><b>${esc(TH[k]||k)}</b>: ${esc(shown(k,props[k]))}</p>`).join('')}
function showNode(id){clearActive();const g=document.querySelector(`[data-node="${CSS.escape(id)}"]`);if(g)g.classList.add('active');
  if(id==='Customer'){detail.innerHTML='<div class="kicker">NODE</div><h3>Customer</h3><p>The data entered to request this recommendation</p><p>Linked to Profile and Vehicle</p>';return}
  if(id==='Profile'){detail.innerHTML='<div class="kicker">NODE · PROFILE</div><h3>Profile</h3>'+list(profileDefs.map(d=>d.key),profile);return}
  if(id==='Vehicle'){detail.innerHTML='<div class="kicker">NODE · VEHICLE</div><h3>Vehicle</h3>'+list(vehicleDefs.map(d=>d.key),vehicle);return}
  const a=byId[id];detail.innerHTML=`<div class="kicker">NODE · ${esc(a.group.toUpperCase())} VALUE</div><h3>${esc(TH[a.feature]||a.feature)}</h3><p>Feature: <b>${esc(a.feature)}</b></p><p>Entered value: <b>${esc(a.label)}</b></p><p>Relation: ${esc(a.group)} → ${esc(a.relation)}</p>`}
function showEdge(i){clearActive();const e=edges[i];document.querySelector(`[data-edge="${i}"]`).classList.add('active');
  const extra=e.feature?`<p>Feature: <b>${esc(e.feature)}</b></p><p>Entered value: <b>${esc(shown(e.feature,e.value))}</b></p>`:'';
  detail.innerHTML=`<div class="kicker">EDGE</div><h3>${esc(e.label)}</h3><p><b>${esc(e.source)}</b> → <b>${esc(e.target)}</b></p>${extra}`}
document.querySelectorAll('.edge-group').forEach(g=>g.addEventListener('click',()=>showEdge(Number(g.dataset.edge))));
document.querySelectorAll('.node').forEach(n=>{const go=()=>showNode(n.dataset.node);n.addEventListener('click',go);n.addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();go()}})});
document.getElementById('gProfile').innerHTML=`<div class="kicker">PROFILE</div>${list(profileDefs.map(d=>d.key),profile)}`;
document.getElementById('gVehicle').innerHTML=`<div class="kicker">VEHICLE</div>${list(vehicleDefs.map(d=>d.key),vehicle)}`;
showNode('Customer');
</script></body></html>"""


def kg_html(row_record):
    import json as _json

    def clean(v):
        if isinstance(v, (np.integer,)):
            return int(v)
        if isinstance(v, (np.floating, float)):
            v = round(float(v), 2)
            return int(v) if v.is_integer() else v
        return str(v)

    profile = {k: clean(row_record[k]) for k in ("driver_age", "age_driving_licence", "municipality_type", "circulation_area")}
    vehicle = {k: clean(row_record[k]) for k in VEHICLE_FEATURES}
    data = _json.dumps({"profile": profile, "vehicle": vehicle}, ensure_ascii=False).replace("</", "<\\/")
    return KG_HTML.replace("__KG_DATA__", data)


# ---------------------------------------------------------------- sidebar

st.sidebar.markdown("""

<style>

  [data-testid="stSidebar"] {background: #112037 !important; color: #c9d6e5;}

  [data-testid="stSidebar"] > div:first-child {padding-top: 1.0rem;}

  [data-testid="stSidebar"] *:not([data-testid="stIconMaterial"]) {font-family: 'Inter', 'Segoe UI', sans-serif;}

  [data-testid="stSidebar"] [data-testid="stIconMaterial"] {color:#8da2bd;}

  [data-testid="stSidebar"] hr {border-color: #294056;}

  [data-testid="stSidebar"] .mw-logo {display:flex;align-items:center;gap:12px;margin:8px 3px 26px;}

  [data-testid="stSidebar"] .mw-logo-symbol {width:39px;height:39px;border-radius:13px;background:linear-gradient(145deg,#55d8d0,#2776c1);display:flex;align-items:center;justify-content:center;font-size:23px;box-shadow:0 4px 12px #142d4870;}

  [data-testid="stSidebar"] .mw-logo-name {font-size:20px;font-weight:850;line-height:1.05;letter-spacing:-.7px;color:#fff;}

  [data-testid="stSidebar"] .mw-logo-sub {font-size:9px;letter-spacing:2.5px;color:#8da2bd;font-weight:800;margin-top:4px;}

  [data-testid="stSidebar"] .mw-nav-label {font-size:10px;letter-spacing:2px;color:#8194b0;font-weight:800;margin:0 8px 10px;}

  [data-testid="stSidebar"] div[role="radiogroup"] {gap:5px;}

  [data-testid="stSidebar"] div[role="radiogroup"] > label {

    padding: 10px 12px; min-height: 39px; border-radius: 9px;

    color:#bbcbdd; transition: background .15s ease;

  }

  [data-testid="stSidebar"] div[role="radiogroup"] > label:hover {background:#1a3049;}

  [data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {

    background:#27435f !important; border-left:3px solid #34d6bb;

    padding-left:9px;color:#fff;font-weight:700;

  }

  [data-testid="stSidebar"] div[role="radiogroup"] > label > div:first-child {display:none !important;}

  [data-testid="stSidebar"] div[role="radiogroup"] > label:nth-child(2) {margin-top:30px;position:relative;}

  [data-testid="stSidebar"] div[role="radiogroup"] > label:nth-child(2):before {

    content:'MODEL & TOOLS'; position:absolute;left:6px;top:-24px;font-size:9px;

    font-weight:850;letter-spacing:1.9px;color:#8194b0;

  }

  /* Streamlit >= 1.50: radio options are label[data-testid="stRadioOption"] inside a wrapper div */

  [data-testid="stSidebar"] div[role="radiogroup"] > div {width:100%;}

  [data-testid="stSidebar"] [data-testid="stRadioOption"] {

    width:100%; padding:10px 12px; min-height:39px; border-radius:9px;

    transition: background .15s ease; box-sizing:border-box;

  }

  [data-testid="stSidebar"] [data-testid="stRadioOption"] p {color:#bbcbdd; font-size:14px;}

  [data-testid="stSidebar"] [data-testid="stRadioOption"]:hover {background:#1a3049;}

  [data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] {

    background:#27435f !important; border-left:3px solid #34d6bb; padding-left:9px;

  }

  [data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] p {color:#fff; font-weight:700;}

  [data-testid="stSidebar"] [data-testid="stRadioOption"] > div > div:first-child {display:none !important;}

  [data-testid="stSidebar"] div[role="radiogroup"] > div:nth-child(2) {margin-top:30px; position:relative;}

  [data-testid="stSidebar"] div[role="radiogroup"] > div:nth-child(2):before {

    content:'MODEL & TOOLS'; position:absolute; left:6px; top:-24px; font-size:9px;

    font-weight:850; letter-spacing:1.9px; color:#8194b0;

  }












</style>

<div class="mw-logo">

  <div class="mw-logo-symbol">🚘</div>

  <div><div class="mw-logo-name">motorwise</div><div class="mw-logo-sub">INSURANCE ANALYTICS</div></div>

</div>

<div class="mw-nav-label">WORKSPACE</div>

""", unsafe_allow_html=True)

# Three-page navigation: Overview + two recommenders.
_mw_nav_options = [
    "Dashboard: ภาพรวมข้อมูล",
    "แนะนำรายบุคคล",
    "แนะนำหลายราย (CSV)",
]
_mw_nav_labels = {
    "Dashboard: ภาพรวมข้อมูล": "▦   Overview",
    "แนะนำรายบุคคล": "◉   Individual Recommendation",
    "แนะนำหลายราย (CSV)": "▤   Bulk Recommendation (CSV)",
}

# Safely reset the previously selected navigation page when upgrading.
if st.session_state.get("mw_navigation") not in _mw_nav_options:
    st.session_state["mw_navigation"] = _mw_nav_options[0]

_mw_selected = st.sidebar.radio(
    "Workspace navigation",
    _mw_nav_options,
    key="mw_navigation",
    label_visibility="collapsed",
    format_func=lambda value: _mw_nav_labels[value],
)
page = _mw_selected

# Model metrics (used by the Individual page chip).
m80 = DASH["metrics_reproduced"]["80:20"]


# ---------------------------------------------------------------- shared theme (all pages)
# Same look as the Overview page: light canvas, crumb + kicker + title header, white KPI cards,
# bordered card containers, teal primary buttons. Overview CSS is reused so every page matches.
from html import escape as _mw_escape

st.markdown("""
<style>
      [data-testid="stAppViewContainer"] {background:#f4f7fb;color:#1b3047;}
      [data-testid="stMainBlockContainer"] {padding-top:1.4rem;max-width:1500px;padding-left:2rem;padding-right:2rem;}
      .mw-crumb {font-size:12px;color:#8294aa;letter-spacing:.1px;margin-bottom:8px;}
      .mw-crumb b {color:#283d57;}
      .mw-kicker {font-size:10px;letter-spacing:2.4px;color:#08a89b;font-weight:900;margin-top:7px;}
      .mw-title {font-size:33px;font-weight:850;letter-spacing:-1.1px;color:#1c314a;line-height:1.22;margin:9px 0;}
      .mw-title em {font-style:normal;color:#15978f;}
      .mw-subtitle {font-size:13px;color:#8192a7;margin-bottom:18px;}
      .mw-chiptop {display:inline-flex;align-items:center;gap:5px;padding:7px 11px;border-radius:25px;border:1px solid #cce9e6;background:#ecf9f6;color:#187d77;font-size:10px;font-weight:750;white-space:nowrap;}
      .mw-kpi {background:#fff;border:1px solid #e4eaf1;border-radius:15px;padding:18px 20px;min-height:135px;box-shadow:0 3px 10px #1a3a6010;}
      .mw-kpi-label {color:#7489a2;font-size:10px;font-weight:800;line-height:1.4;letter-spacing:.3px;}
      .mw-kpi-value {font-size:29px;line-height:1.2;color:#1b3047;font-weight:850;letter-spacing:-.7px;margin-top:19px;}
      .mw-kpi-foot {font-size:10px;color:#8fa0b3;margin-top:5px;white-space:normal;}
      .mw-kpi-icon {float:right;background:#e9f4f2;color:#20a89f;padding:6px 9px;border-radius:9px;font-size:15px;}
      .mw-card-title {font-weight:800;font-size:15px;color:#213750;margin:2px 0 2px;}
      .mw-card-sub {font-size:11px;color:#8192a5;margin-bottom:8px;}
      .mw-tag {float:right;border-radius:7px;background:#f2f6fa;padding:5px 8px;font-size:9px;letter-spacing:.1px;font-weight:750;color:#8193a8;}
      .mw-dist-row {display:flex;gap:12px;align-items:center;margin:13px 0;}
      .mw-dot {width:9px;height:9px;border-radius:50%;display:inline-block;margin-right:7px;flex-shrink:0;}
      .mw-dist-name {flex:0 0 72px;font-weight:800;font-size:11px;color:#324a63;}
      .mw-dist-track {height:11px;border-radius:12px;background:#eff3f7;flex:1;overflow:hidden;}
      .mw-dist-bar {height:11px;border-radius:12px;}
      .mw-dist-number {width:85px;text-align:right;white-space:nowrap;font-size:10px;color:#5e7287;}
      .mw-info {background:#edf8f5;border:1px solid #d8eee8;border-radius:10px;color:#32867f;padding:12px 14px;font-size:11px;line-height:1.55;margin-top:14px;}
      .mw-note {background:#152e44;color:#eaf4fa;border-radius:14px;padding:20px 22px;font-size:12px;line-height:1.9;margin:8px 0 15px;}
      .mw-note b {color:#68e1c9;}
      .mw-feature-grid {display:grid;grid-template-columns:repeat(2,minmax(0,1fr));column-gap:22px;row-gap:7px;padding-top:6px;}
      .mw-feature-row {min-width:0;padding:5px 0;font-size:11px;}
      .mw-feature-line {display:flex;align-items:center;justify-content:space-between;gap:6px;margin-bottom:7px;}
      .mw-feature-name {color:#5e728b;font-weight:700;overflow-wrap:anywhere;}
      .mw-feature-status {white-space:nowrap;color:#159b8b;font-size:9px;font-weight:800;}
      .mw-feature-track {height:5px;background:#e8eff4;border-radius:4px;overflow:hidden;}
      .mw-feature-fill {height:5px;background:#22b6a8;border-radius:4px;}
      .mw-footline {font-size:10px;color:#91a0b2;padding:9px 0 18px;}
      /* Border containers are native Streamlit widgets, not fake HTML chart wrappers. */
      div[data-testid="stVerticalBlockBorderWrapper"] > div {border-radius:15px !important;border-color:#e4eaf1 !important;box-shadow:0 3px 9px #1a3a600c;}
      [data-testid="stAppViewContainer"] .stSelectbox label p {color:#71869e;font-size:10px;font-weight:800;letter-spacing:.6px;}
      [data-testid="stAppViewContainer"] .stButton button, [data-testid="stAppViewContainer"] .stDownloadButton button {border-radius:9px;}
      [data-testid="stAppViewContainer"] div[data-testid="stMetric"] {border-radius:12px;}
  .mw-section {font-size:10px;letter-spacing:2px;color:#08a89b;font-weight:900;margin:2px 0 4px;}
  .mw-warn {background:#fff7e8;border:1px solid #f4dfb5;border-radius:10px;color:#8a5d0c;padding:12px 14px;font-size:11px;line-height:1.55;margin-top:10px;}
  .mw-colchips {display:flex;flex-wrap:wrap;gap:6px;margin:4px 0 12px;}
  .mw-colchip {font-family:ui-monospace,Consolas,monospace;font-size:10px;color:#2f5f74;background:#eef4f8;border:1px solid #dde8ef;border-radius:6px;padding:3px 7px;}
  .mw-rank {display:inline-flex;align-items:center;gap:8px;}
  .mw-rank .mw-dot {width:12px;height:12px;margin-right:0;}
  [data-testid="stAppViewContainer"] button[data-testid^="stBaseButton-primary"] {background:#15978f;border-color:#15978f;color:#fff;}
  [data-testid="stAppViewContainer"] button[data-testid^="stBaseButton-primary"]:hover {background:#0f7f78;border-color:#0f7f78;color:#fff;}
  [data-testid="stAppViewContainer"] [data-testid="stForm"] {border:none;padding:0;}
  [data-testid="stAppViewContainer"] [data-testid="stWidgetLabel"] p {color:#4f6680;font-size:12px;}
</style>
""", unsafe_allow_html=True)

MW_COLORS = CLASS_COLORS


def mw_header(crumb, title_html, subtitle, chip=None):
    left, right = st.columns([5, 2], vertical_alignment="center")
    with left:
        st.markdown(
            f'<div class="mw-crumb">Research workspace　/　<b>{_mw_escape(crumb)}</b></div>'
            '<div class="mw-kicker">MODEL &amp; TOOLS</div>'
            f'<div class="mw-title">{title_html}</div>'
            f'<div class="mw-subtitle">{_mw_escape(subtitle)}</div>', unsafe_allow_html=True)
    if chip:
        with right:
            st.markdown(f'<div style="text-align:right"><span class="mw-chiptop">● &nbsp; {_mw_escape(chip)}</span></div>',
                        unsafe_allow_html=True)


def mw_kpis(items):
    """items = [(label, value_html, foot, icon), ...] -> row of Overview-style KPI cards."""
    for col, (label, value, foot, icon) in zip(st.columns(len(items), gap="medium"), items):
        with col:
            st.markdown(
                f'<div class="mw-kpi"><span class="mw-kpi-icon">{icon}</span>'
                f'<div class="mw-kpi-label">{_mw_escape(label)}</div>'
                f'<div class="mw-kpi-value">{value}</div>'
                f'<div class="mw-kpi-foot">{_mw_escape(foot)}</div></div>', unsafe_allow_html=True)


def mw_card(title, subtitle, badge):
    st.markdown(
        f'<span class="mw-tag">{_mw_escape(badge)}</span>'
        f'<div class="mw-card-title">{_mw_escape(title)}</div>'
        f'<div class="mw-card-sub">{_mw_escape(subtitle)}</div>', unsafe_allow_html=True)


def mw_fig(fig, height=290, legend=False):
    fig.update_layout(
        template="plotly_white", height=height, autosize=True,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Arial, sans-serif", size=11, color="#71859c"),
        margin=dict(l=5, r=15, t=18, b=12), showlegend=legend,
        legend=dict(orientation="h", y=-.22, x=.5, xanchor="center", font=dict(size=10), title_text=""),
    )
    fig.update_xaxes(showline=False, zeroline=False, gridcolor="#edf2f6", tickfont=dict(size=10))
    fig.update_yaxes(showline=False, zeroline=False, gridcolor="#edf2f6", tickfont=dict(size=10))
    return fig


def mw_chart(fig):
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def mw_rank_value(cls):
    return (f'<span class="mw-rank"><span class="mw-dot" style="background:{MW_COLORS.get(cls, "#8296ac")}"></span>'
            f'{_mw_escape(str(cls))}</span>')


# ---------------------------------------------------------------- page 1 · Individual Recommendation
if page == "แนะนำรายบุคคล":
    mw_header("Individual Recommendation", "Individual <em>Recommendation</em>",
              "Enter one customer's driver and vehicle profile to rank all five policy types with XGBClassifier.",
              chip=f"XGBClassifier · NDCG@3 {m80['NDCG@3']:.4f}")
    opt, rng = DASH["options"], DASH["ranges"]

    with st.container(border=True):
        mw_card("Customer Profile", "12 model inputs · value_per_seat and licence_experience_ratio are computed automatically",
                "INPUT · 12 FIELDS")
        with st.form("one", border=False):
            c1, c2, c3 = st.columns(3, gap="medium")
            with c1:
                st.markdown('<div class="mw-section">DRIVER</div>', unsafe_allow_html=True)
                driver_age = st.number_input(LABELS["driver_age"], int(rng["driver_age"]["min"]),
                                             int(rng["driver_age"]["max"]), int(rng["driver_age"]["median"]))
                age_lic = st.number_input(LABELS["age_driving_licence"], int(rng["age_driving_licence"]["min"]),
                                          int(rng["age_driving_licence"]["max"]), int(rng["age_driving_licence"]["median"]))
                business_type = st.selectbox(LABELS["business_type"], opt["business_type"])
                year = st.selectbox(LABELS["year"], opt["year"], index=len(opt["year"]) - 1,
                                    help="For a new customer, use the latest year in the data")
            with c2:
                st.markdown('<div class="mw-section">VEHICLE</div>', unsafe_allow_html=True)
                brands = opt["vehicle_brand"]
                vehicle_brand = st.selectbox(LABELS["vehicle_brand"], brands,
                                             index=brands.index("VOLKSWAGEN") if "VOLKSWAGEN" in brands else 0)
                fuel_type = st.selectbox(LABELS["fuel_type"], opt["fuel_type"])
                vehicle_age = st.number_input(LABELS["vehicle_age"], int(rng["vehicle_age"]["min"]),
                                              int(rng["vehicle_age"]["max"]), int(rng["vehicle_age"]["median"]))
                seats = st.number_input(LABELS["seats"], int(rng["seats"]["min"]), int(rng["seats"]["max"]),
                                        int(rng["seats"]["median"]))
            with c3:
                st.markdown('<div class="mw-section">VALUE &amp; AREA</div>', unsafe_allow_html=True)
                vehicle_value = st.number_input(LABELS["vehicle_value"], float(rng["vehicle_value"]["min"]),
                                                float(rng["vehicle_value"]["max"]),
                                                float(round(rng["vehicle_value"]["median"])), step=500.0)
                ptw = st.number_input(LABELS["power_to_weight_ratio"], float(rng["power_to_weight_ratio"]["min"]),
                                      float(rng["power_to_weight_ratio"]["max"]),
                                      float(rng["power_to_weight_ratio"]["median"]), step=0.1)
                municipality_type = st.selectbox(LABELS["municipality_type"], opt["municipality_type"])
                circulation_area = st.selectbox(LABELS["circulation_area"], opt["circulation_area"])
            submitted = st.form_submit_button("Get recommendations", type="primary", width="stretch")

    if submitted:
        st.session_state.pop("mw_shap_policy", None)   # new customer -> explain rank 1 again
        st.session_state["mw_indiv_row"] = {
            "year": year, "business_type": business_type, "driver_age": driver_age, "vehicle_age": vehicle_age,
            "age_driving_licence": age_lic, "fuel_type": fuel_type, "vehicle_value": vehicle_value, "seats": seats,
            "power_to_weight_ratio": ptw, "vehicle_brand": vehicle_brand,
            "municipality_type": municipality_type, "circulation_area": circulation_area,
        }
    _rec = st.session_state.get("mw_indiv_row")
    if _rec is not None:
        row = pd.DataFrame([_rec])
        proba, order = predict(row)
        p, o = proba[0], order[0]
        top3 = [CLASSES[o[r]] for r in range(3)]

        mw_kpis([
            (f"Rank {r + 1}", mw_rank_value(top3[r]),
             f"Probability {p[o[r]]:.1%}" + (" · low-accuracy class" if top3[r] in WEAK_CLASSES else ""), f"#{r + 1}")
            for r in range(3)
        ] + [("Top-3 Coverage", f"{p[o[:3]].sum():.1%}", "Combined probability of the three picks", "◇")])

        res_l, res_r = st.columns([1.12, 1], gap="medium")
        with res_l:
            with st.container(border=True):
                mw_card("Policy Probabilities", "Predicted probability for all five policy types", "OUTPUT · predict_proba")
                fig = go.Figure(go.Bar(
                    x=p[o][::-1], y=CLASSES[o][::-1], orientation="h",
                    marker_color=[MW_COLORS[c] for c in CLASSES[o][::-1]],
                    text=[f"{v:.1%}" for v in p[o][::-1]], textposition="outside", textfont=dict(size=10)))
                fig.update_layout(xaxis_tickformat=".0%", xaxis_range=[0, min(1, p.max() * 1.25)], bargap=.35)
                mw_fig(fig, height=270)
                mw_chart(fig)
                weak = [c for c in top3 if c in WEAK_CLASSES]
                if weak:
                    st.markdown(f'<div class="mw-warn">⚠ &nbsp; <b>{", ".join(weak)}</b> is in the Top-3, but the model '
                                'ranks this class poorly (test NDCG@3: TP 0.10, COMP_N 0.30). Treat it with extra caution.</div>',
                                unsafe_allow_html=True)
                else:
                    st.markdown(f'<div class="mw-info">ⓘ &nbsp; Rank 1 is <b>{top3[0]}</b> at <b>{p[o[0]]:.1%}</b>. '
                                'Probabilities sum to 100% across the five policies.</div>', unsafe_allow_html=True)
        with res_r:
            with st.container(border=True):
                mw_card("Model Inputs", "Exact values sent to the model, including derived ratios", "FEATURES · 14")
                st.dataframe(prepare(row).T.rename(columns={0: "value"}).astype(str),
                             width="stretch", height=330)

        # ---- SHAP: why this recommendation (XGBoost TreeSHAP on the same model)
        table, base = shap_table([_rec])
        prepared = prepare(row).iloc[0]
        class_list = list(CLASSES)
        rank_of = {CLASSES[o[r]]: r + 1 for r in range(len(CLASSES))}
        with st.container(border=True):
            mw_card("Why This Recommendation? (SHAP)",
                    "How each input pushes the model's raw score for one policy up or down · same XGBClassifier as the ranking",
                    "EXPLAIN · SHAP")
            pick = st.selectbox("Policy to explain", list(CLASSES[o]), key="mw_shap_policy",
                                format_func=lambda c: f"{c} · rank {rank_of[c]} · {p[class_list.index(c)]:.1%}")
            s = table[pick].sort_values(key=np.abs, ascending=False)
            top = s.head(10)[::-1]
            labels = [f"{SHAP_NAMES.get(f, f)} = {feature_value_text(f, prepared)}" for f in top.index]
            fig = go.Figure(go.Bar(
                x=top.values, y=labels, orientation="h",
                marker_color=["#15978f" if v > 0 else "#d0695e" for v in top.values],
                text=[f"{v:+.3f}" for v in top.values], textposition="outside", textfont=dict(size=10),
                customdata=list(top.index), hovertemplate="%{customdata}: %{x:+.4f}<extra></extra>"))
            lim = max(float(np.abs(top.values).max()) * 1.35, 0.05)
            fig.update_layout(xaxis_range=[-lim, lim], bargap=.3, xaxis_title=f"SHAP · raw score of {pick}")
            fig.add_vline(x=0, line_color="#9aabbd", line_width=1)
            mw_fig(fig, height=390)

            chart_col, text_col = st.columns([1.35, 1], gap="medium")
            with chart_col:
                mw_chart(fig)
            with text_col:
                def _reason(f, v):
                    word = "raises" if v > 0 else "lowers"
                    return (f'<p style="margin:0 0 7px;font-size:12px;color:#38506a"><b>{_mw_escape(SHAP_NAMES.get(f, f))}</b> '
                            f'({_mw_escape(feature_value_text(f, prepared))}) {word} the {pick} score by '
                            f'<b style="color:{"#0f7f78" if v > 0 else "#b4544a"}">{v:+.3f}</b></p>')
                ups, downs = s[s > 1e-8].head(3), s[s < -1e-8].head(3)
                html = '<div class="mw-section">Pushing the score up most</div>'
                html += "".join(_reason(f, v) for f, v in ups.items()) or '<p style="font-size:12px">—</p>'
                html += '<div class="mw-section" style="margin-top:12px">Pulling the score down most</div>'
                html += "".join(_reason(f, v) for f, v in downs.items()) or '<p style="font-size:12px">—</p>'
                st.markdown(html, unsafe_allow_html=True)
            with st.expander("▸ SHAP values for all five policies"):
                full = table.copy()
                full.insert(0, "value", [feature_value_text(f, prepared) for f in full.index])
                full.index = [f"{SHAP_NAMES.get(f, f)} ({f})" for f in full.index]
                full.loc["Base value"] = ["–"] + list(base.values)
                st.dataframe(full.style.format({c: "{:+.4f}" for c in CLASSES}), width="stretch", height=560)

        # ---- Knowledge Graph of this request (adapted from the team's Apps Script page)
        with st.container(border=True):
            mw_card("Customer Knowledge Graph",
                    "Customer → Profile / Vehicle → the values entered in this request · click a node or an edge for details",
                    "KG · THIS REQUEST")
            components.html(kg_html(_rec), height=900, scrolling=False)


# ---------------------------------------------------------------- page 2 · Bulk Recommendation
elif page == "แนะนำหลายราย (CSV)":
    mw_header("Bulk Recommendation", "Bulk <em>Recommendation</em>",
              "Upload a CSV of customers to rank policies for every row, then download the Top-3 results.",
              chip="CSV in · CSV out")

    with st.container(border=True):
        mw_card("Upload Customers", "The file must contain these 12 columns. Extra columns such as insured_id are kept.",
                "INPUT · CSV")
        st.markdown('<div class="mw-colchips">' + "".join(f'<span class="mw-colchip">{c}</span>' for c in INPUT_COLS)
                    + '</div>', unsafe_allow_html=True)
        up_l, up_r = st.columns([3, 1], vertical_alignment="center")
        with up_l:
            up = st.file_uploader("CSV file", type="csv", label_visibility="collapsed")
        with up_r:
            sample = (ROOT / "data" / "sample_customers.csv").read_bytes()
            st.download_button("↓ Sample CSV (200 rows)", sample, "sample_customers.csv", "text/csv",
                               width="stretch")
            use_sample = st.checkbox("Use the sample file", value=up is None)

    df_in = pd.read_csv(up) if up is not None else (pd.read_csv(ROOT / "data" / "sample_customers.csv") if use_sample else None)

    if df_in is None:
        st.markdown('<div class="mw-info">ⓘ &nbsp; Upload a CSV or tick <b>Use the sample file</b> to see recommendations.</div>',
                    unsafe_allow_html=True)
    else:
        missing = [c for c in INPUT_COLS if c not in df_in.columns]
        if missing:
            st.markdown('<div class="mw-warn">⚠ &nbsp; Missing columns: <b>' + ", ".join(missing) + '</b>. '
                        'Add them to the file and upload again.</div>', unsafe_allow_html=True)
            st.stop()
        proba, order = predict(df_in)
        out = df_in.copy()
        for r in range(3):
            out[f"rank{r + 1}"] = CLASSES[order[:, r]]
            out[f"rank{r + 1}_prob"] = proba[np.arange(len(out)), order[:, r]].round(4)

        top_cls = out["rank1"].mode()[0]
        if "policy_type" in df_in.columns:
            y = df_in["policy_type"].astype(str).to_numpy()
            ranks = np.argmax(CLASSES[order] == y[:, None], axis=1) + 1
            ok = np.isin(y, CLASSES)
            ndcg = np.where(ranks <= 3, 1 / np.log2(ranks + 1), 0)[ok].mean()
            eval_kpi = ("NDCG@3 vs Actual", f"{ndcg:.4f}", f"Hit@3 {(ranks[ok] <= 3).mean():.1%} · {ok.sum():,} labelled rows", "✓")
        else:
            eval_kpi = ("NDCG@3 vs Actual", "—", "Add a policy_type column to evaluate", "✓")
        mw_kpis([
            ("Customers Scored", f"{len(out):,}", "Rows in the uploaded file", "▤"),
            ("Most Common Rank 1", mw_rank_value(top_cls), f"{(out['rank1'] == top_cls).mean():.1%} of customers", "▥"),
            ("Mean Rank-1 Probability", f"{out['rank1_prob'].mean():.1%}", "Average confidence of the top pick", "◇"),
            eval_kpi,
        ])

        row_l, row_r = st.columns([1.12, 1], gap="medium")
        with row_l:
            with st.container(border=True):
                mw_card("Rank-1 Recommendation Mix", "How many customers get each policy as the top pick", "OUTPUT · rank1")
                cnt = out["rank1"].value_counts().reindex(CLASSES, fill_value=0)
                fig = go.Figure(go.Bar(x=list(cnt.index), y=cnt.values, marker_color=[MW_COLORS[c] for c in cnt.index],
                                       text=[f"{v:,}" for v in cnt.values], textposition="outside", textfont=dict(size=10)))
                fig.update_layout(bargap=.35, yaxis_title="Customers", yaxis_range=[0, max(cnt.max(), 1) * 1.18])
                mw_fig(fig, height=280)
                mw_chart(fig)
        with row_r:
            with st.container(border=True):
                mw_card("Rank-1 Confidence", "Distribution of the top pick's probability", "OUTPUT · rank1_prob")
                fig = go.Figure(go.Histogram(x=out["rank1_prob"], nbinsx=20, marker_color="#22b6a8"))
                fig.update_layout(bargap=.08, xaxis_tickformat=".0%", xaxis_title="Rank-1 probability",
                                  yaxis_title="Customers")
                mw_fig(fig, height=280)
                mw_chart(fig)

        with st.container(border=True):
            mw_card("Recommendations", "Input columns plus rank1–rank3 and their probabilities", f"{len(out):,} ROWS")
            st.dataframe(out, width="stretch", height=380)
            st.download_button("↓ Download results (CSV)", out.to_csv(index=False).encode("utf-8-sig"),
                               "recommendations.csv", "text/csv", type="primary")


# ---------------------------------------------------------------- Overview dashboard

elif page == "Dashboard: ภาพรวมข้อมูล":

    # This page uses existing DASH/DIST summaries; no synthetic counts are introduced.

    from html import escape as _mw_escape

    _mw_colors = {

        "CC": "#6676ee", "COMP_E": "#20b9a9", "COMP_N": "#efb04c",

        "TP": "#a68be2", "TPG": "#ea8096",

    }

    _mw_class_order = [c for c in ["CC", "COMP_E", "COMP_N", "TP", "TPG"] if c in DASH["class_dist"]]

    _mw_class_order.extend(c for c in DASH["class_dist"] if c not in _mw_class_order)

    _mw_base_dist = pd.Series(DASH["class_dist"], dtype=float).reindex(_mw_class_order).fillna(0)

    _mw_base_total = float(_mw_base_dist.sum())

    # dashboard.json may represent class_by_year as class->year or year->class.

    _mw_year_table = pd.DataFrame(DASH["class_by_year"])

    if any(str(c) in _mw_class_order for c in _mw_year_table.index):

        _mw_year_table = _mw_year_table.T

    _mw_year_table.index = _mw_year_table.index.map(str)

    _mw_year_table.columns = _mw_year_table.columns.map(str)

    _mw_year_table = _mw_year_table.apply(pd.to_numeric, errors="coerce").fillna(0)

    _mw_year_table = _mw_year_table.reindex(columns=_mw_class_order, fill_value=0).sort_index()

    _mw_years = _mw_year_table.index.tolist()

    st.markdown("""

    <style>

      [data-testid="stAppViewContainer"] {background:#f4f7fb;color:#1b3047;}

      [data-testid="stMainBlockContainer"] {padding-top:1.4rem;max-width:1500px;padding-left:2rem;padding-right:2rem;}

      .mw-crumb {font-size:12px;color:#8294aa;letter-spacing:.1px;margin-bottom:8px;}

      .mw-crumb b {color:#283d57;}

      .mw-kicker {font-size:10px;letter-spacing:2.4px;color:#08a89b;font-weight:900;margin-top:7px;}

      .mw-title {font-size:33px;font-weight:850;letter-spacing:-1.1px;color:#1c314a;line-height:1.22;margin:9px 0;}

      .mw-title em {font-style:normal;color:#15978f;}

      .mw-subtitle {font-size:13px;color:#8192a7;margin-bottom:18px;}

      .mw-chiptop {display:inline-flex;align-items:center;gap:5px;padding:7px 11px;border-radius:25px;border:1px solid #cce9e6;background:#ecf9f6;color:#187d77;font-size:10px;font-weight:750;white-space:nowrap;}

      .mw-kpi {background:#fff;border:1px solid #e4eaf1;border-radius:15px;padding:18px 20px;min-height:135px;box-shadow:0 3px 10px #1a3a6010;}

      .mw-kpi-label {color:#7489a2;font-size:10px;font-weight:800;line-height:1.4;letter-spacing:.3px;}

      .mw-kpi-value {font-size:29px;line-height:1.2;color:#1b3047;font-weight:850;letter-spacing:-.7px;margin-top:19px;}

      .mw-kpi-foot {font-size:10px;color:#8fa0b3;margin-top:5px;white-space:normal;}

      .mw-kpi-icon {float:right;background:#e9f4f2;color:#20a89f;padding:6px 9px;border-radius:9px;font-size:15px;}

      .mw-card-title {font-weight:800;font-size:15px;color:#213750;margin:2px 0 2px;}

      .mw-card-sub {font-size:11px;color:#8192a5;margin-bottom:8px;}

      .mw-tag {float:right;border-radius:7px;background:#f2f6fa;padding:5px 8px;font-size:9px;letter-spacing:.1px;font-weight:750;color:#8193a8;}

      .mw-dist-row {display:flex;gap:12px;align-items:center;margin:13px 0;}

      .mw-dot {width:9px;height:9px;border-radius:50%;display:inline-block;margin-right:7px;flex-shrink:0;}

      .mw-dist-name {flex:0 0 72px;font-weight:800;font-size:11px;color:#324a63;}

      .mw-dist-track {height:11px;border-radius:12px;background:#eff3f7;flex:1;overflow:hidden;}

      .mw-dist-bar {height:11px;border-radius:12px;}

      .mw-dist-number {width:85px;text-align:right;white-space:nowrap;font-size:10px;color:#5e7287;}

      .mw-info {background:#edf8f5;border:1px solid #d8eee8;border-radius:10px;color:#32867f;padding:12px 14px;font-size:11px;line-height:1.55;margin-top:14px;}

      .mw-note {background:#152e44;color:#eaf4fa;border-radius:14px;padding:20px 22px;font-size:12px;line-height:1.9;margin:8px 0 15px;}

      .mw-note b {color:#68e1c9;}

      .mw-feature-grid {display:grid;grid-template-columns:repeat(2,minmax(0,1fr));column-gap:22px;row-gap:7px;padding-top:6px;}

      .mw-feature-row {min-width:0;padding:5px 0;font-size:11px;}

      .mw-feature-line {display:flex;align-items:center;justify-content:space-between;gap:6px;margin-bottom:7px;}

      .mw-feature-name {color:#5e728b;font-weight:700;overflow-wrap:anywhere;}

      .mw-feature-status {white-space:nowrap;color:#159b8b;font-size:9px;font-weight:800;}

      .mw-feature-track {height:5px;background:#e8eff4;border-radius:4px;overflow:hidden;}

      .mw-feature-fill {height:5px;background:#22b6a8;border-radius:4px;}

      .mw-footline {font-size:10px;color:#91a0b2;padding:9px 0 18px;}

      /* Border containers are native Streamlit widgets, not fake HTML chart wrappers. */

      div[data-testid="stVerticalBlockBorderWrapper"] > div {border-radius:15px !important;border-color:#e4eaf1 !important;box-shadow:0 3px 9px #1a3a600c;}

      [data-testid="stAppViewContainer"] .stSelectbox label p {color:#71869e;font-size:10px;font-weight:800;letter-spacing:.6px;}

      [data-testid="stAppViewContainer"] .stButton button, [data-testid="stAppViewContainer"] .stDownloadButton button {border-radius:9px;}

      [data-testid="stAppViewContainer"] div[data-testid="stMetric"] {border-radius:12px;}

    </style>

    """, unsafe_allow_html=True)

    _mw_focus_title = "Motor Policy <em>Overview</em>"
    _mw_simple_title = "Overview"

    _mw_head_l, _mw_head_r = st.columns([5, 2], vertical_alignment="center")

    with _mw_head_l:

        st.markdown(

            '<div class="mw-crumb">Research workspace　/　<b>' + _mw_simple_title + '</b></div>'

            '<div class="mw-kicker">INSURANCE DATA INTELLIGENCE</div>'

            '<div class="mw-title">' + _mw_focus_title + '</div>'

            '<div class="mw-subtitle">Explore policy composition, customer profiles, and model input readiness using existing research summaries.</div>',

            unsafe_allow_html=True,

        )

    with _mw_head_r:

        st.markdown('<div style="text-align:right"><span class="mw-chiptop">● &nbsp; Research dataset · Actual summaries</span></div>', unsafe_allow_html=True)

        _mw_exports = _mw_year_table.copy().reset_index().rename(columns={"index": "year"})

        _mw_exports.columns.name = None

        _mw_export_l, _mw_export_r = st.columns(2)

        with _mw_export_l:

            st.download_button("↓ Export", _mw_exports.to_csv(index=False).encode("utf-8-sig"),

                               file_name="motorwise_policy_by_year.csv", mime="text/csv", width="stretch")

        with _mw_export_r:

            st.button("↑ Import CSV", key="mw_go_csv", width="stretch",

                      on_click=lambda: st.session_state.update(mw_navigation="แนะนำหลายราย (CSV)"))

    # Filters are based on class-by-year aggregates, so no unsupported per-year customer/profile claims.

    _mw_dimension_options = list(DIST.keys())

    _mw_default_dim = "driver_age" if "driver_age" in _mw_dimension_options else (

        _mw_dimension_options[0] if _mw_dimension_options else None)

    _mw_pretty = {"driver_age": "Driver Age", "vehicle_age": "Vehicle Age", "vehicle_value": "Vehicle Value",

                  "seats": "Number of Seats", "power_to_weight_ratio": "Power / Weight",

                  "age_driving_licence": "Years Licensed", "value_per_seat": "Value per Seat",

                  "licence_experience_ratio": "Licence / Driver Age"}

    def _mw_reset_filters():

        st.session_state["mw_year_filter"] = "All years"

        st.session_state["mw_policy_filter"] = "All policy types"

        if _mw_default_dim is not None:

            st.session_state["mw_segment_filter"] = _mw_default_dim

    with st.container(border=True):

        _mw_filter_cols = st.columns([1.3, 1.3, 1.3, .9, 1.3], vertical_alignment="bottom")

        with _mw_filter_cols[0]:

            _mw_year_choice = st.selectbox("POLICY YEAR", ["All years"] + _mw_years, key="mw_year_filter")

        with _mw_filter_cols[1]:

            _mw_policy_choice = st.selectbox("POLICY CATEGORY", ["All policy types"] + _mw_class_order,

                                             key="mw_policy_filter")

        with _mw_filter_cols[2]:

            _mw_dimension = st.selectbox("SEGMENT DIMENSION", _mw_dimension_options,

                                         index=_mw_dimension_options.index(_mw_default_dim) if _mw_default_dim else 0,

                                         key="mw_segment_filter", format_func=lambda f: _mw_pretty.get(f, f)) if _mw_dimension_options else None

        with _mw_filter_cols[3]:

            st.button("Reset filters", key="mw_reset", on_click=_mw_reset_filters, width="stretch")

        _mw_filter_classes = (_mw_class_order if _mw_policy_choice == "All policy types" else [_mw_policy_choice])

        if _mw_year_choice == "All years":

            _mw_current = _mw_base_dist.copy()

        else:

            _mw_current = _mw_year_table.loc[_mw_year_choice].reindex(_mw_class_order).fillna(0).astype(float)

        if _mw_policy_choice != "All policy types":

            _mw_current = _mw_current.where(_mw_current.index == _mw_policy_choice, 0)

        _mw_total = float(_mw_current.sum())

        with _mw_filter_cols[4]:

            st.caption(f"{_mw_total:,.0f} of {_mw_base_total:,.0f} policy records")

    _mw_is_all = _mw_year_choice == "All years" and _mw_policy_choice == "All policy types"

    _mw_biggest = _mw_current.idxmax() if _mw_total else "—"

    _mw_biggest_pct = float(_mw_current.max() / _mw_total) if _mw_total else 0

    _mw_clean = float(DASH["clean_rows"])

    _mw_raw = float(DASH["raw_rows"])

    _mw_retention = _mw_clean / _mw_raw if _mw_raw else 0

    _mw_kpis = [

        ("Total Policy Records", f"{_mw_total:,.0f}", "Selected records · after cleaning", "▤"),

        ("Unique Insured", f"{DASH['n_customers']:,}", "Overall dataset · not filter-specific", "♙"),

        ("Largest Policy Class", _mw_biggest, f"{_mw_biggest_pct:.1%} of selected records", "▥"),

        ("Rows Retained", f"{_mw_retention:.1%}", f"{_mw_clean:,.0f} cleaned / {_mw_raw:,.0f} raw rows", "◇"),

    ]

    _mw_kpi_cols = st.columns(4, gap="medium")

    for _mw_col, (_mw_kl, _mw_kv, _mw_kf, _mw_ki) in zip(_mw_kpi_cols, _mw_kpis):

        with _mw_col:

            st.markdown(

                f'<div class="mw-kpi"><span class="mw-kpi-icon">{_mw_ki}</span>'

                f'<div class="mw-kpi-label">{_mw_kl}</div>'

                f'<div class="mw-kpi-value">{_mw_escape(str(_mw_kv))}</div>'

                f'<div class="mw-kpi-foot">{_mw_escape(_mw_kf)}</div></div>', unsafe_allow_html=True,

            )

    def _mw_card_header(title, subtitle, badge):

        st.markdown(

            f'<span class="mw-tag">{_mw_escape(badge)}</span>'

            f'<div class="mw-card-title">{_mw_escape(title)}</div>'

            f'<div class="mw-card-sub">{_mw_escape(subtitle)}</div>', unsafe_allow_html=True)

    def _mw_style(fig, height=290, legend=False):

        fig.update_layout(

            template="plotly_white", height=height, autosize=True,

            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",

            font=dict(family="Arial, sans-serif", size=11, color="#71859c"),

            margin=dict(l=5, r=15, t=18, b=12),

            showlegend=legend,

            legend=dict(orientation="h", y=-.22, x=.5, xanchor="center", font=dict(size=10)),

        )

        fig.update_xaxes(showline=False, zeroline=False, gridcolor="#edf2f6", tickfont=dict(size=10))

        fig.update_yaxes(showline=False, zeroline=False, gridcolor="#edf2f6", tickfont=dict(size=10))

        return fig


    _mw_row_1 = st.columns([1.12, 1], gap="medium")

    with _mw_row_1[0]:

        with st.container(border=True):

            _mw_card_header("Policy Type Distribution", "Class balance across the five policy categories", "TARGET · policy_type")

            _mw_max = max(float(_mw_current.max()), 1)

            _mw_bar_html = ""

            for _mw_cls in _mw_class_order:

                _mw_n = float(_mw_current.get(_mw_cls, 0))

                _mw_share = _mw_n / _mw_total if _mw_total else 0

                _mw_bar_html += (

                    '<div class="mw-dist-row">'

                    f'<div class="mw-dist-name"><span class="mw-dot" style="background:{_mw_colors.get(_mw_cls,"#7f91aa")}"></span>{_mw_escape(_mw_cls)}</div>'

                    f'<div class="mw-dist-track"><div class="mw-dist-bar" style="width:{100*_mw_n/_mw_max:.2f}%;background:{_mw_colors.get(_mw_cls,"#7f91aa")}"></div></div>'

                    f'<div class="mw-dist-number"><b>{_mw_n:,.0f}</b> &nbsp; {_mw_share:.0%}</div></div>'

                )

            st.markdown(_mw_bar_html, unsafe_allow_html=True)

            if _mw_total:

                st.markdown(f'<div class="mw-info">ⓘ &nbsp; <b>{_mw_escape(_mw_biggest)}</b> accounts for '

                            f'<b>{_mw_biggest_pct:.1%}</b> of selected policy records. Check class balance '

                            'before evaluating recommendations.</div>', unsafe_allow_html=True)

            else:

                st.info("No records match the selected filters.")

    with _mw_row_1[1]:

        with st.container(border=True):

            _mw_card_header("Policy Volume by Year", "Yearly policy counts grouped by class", "METADATA · year")

            _mw_vol = _mw_year_table.copy()

            if _mw_year_choice != "All years":

                _mw_vol = _mw_vol.loc[[_mw_year_choice]]

            _mw_vol = _mw_vol[_mw_filter_classes]

            _mw_show_share = st.toggle("Show composition (%)", value=False, key="mw_year_share")

            if _mw_show_share:

                _mw_row_totals = _mw_vol.sum(axis=1)

                _mw_vol = _mw_vol.div(_mw_row_totals.replace(0, np.nan), axis=0).fillna(0) * 100

            _mw_fig = go.Figure()

            for _mw_cls in _mw_filter_classes:

                _mw_fig.add_bar(x=_mw_vol.index.tolist(), y=_mw_vol[_mw_cls].to_numpy(),

                                name=_mw_cls, marker_color=_mw_colors.get(_mw_cls, "#8296ac"))

            _mw_fig.update_layout(barmode="stack", bargap=.29,

                                  yaxis_title="Share (%)" if _mw_show_share else "Records")

            if _mw_show_share:

                _mw_fig.update_yaxes(range=[0, 100], ticksuffix="%")

            _mw_style(_mw_fig, height=297, legend=True)

            st.plotly_chart(_mw_fig, width="stretch", config={"displayModeBar": False})

    # Numeric distributions are full-period, P1–P99-trimmed aggregates. Year selection cannot slice them.

    _mw_segment_data = DIST.get(_mw_dimension, {}) if _mw_dimension else {}

    _mw_age_data = DIST.get("driver_age", {})

    _mw_vehicle_data = DIST.get("vehicle_value", {})

    def _mw_hist_arrays(dist, cls):

        try:

            bounds = np.asarray(dist["bins"], dtype=float)

            counts = np.asarray(dist["counts"][cls], dtype=float)

            if len(bounds) != len(counts) + 1:

                return None, None

            return bounds, counts

        except (KeyError, ValueError, TypeError):

            return None, None


    _mw_row_2 = st.columns([1.12, 1], gap="medium")

    with _mw_row_2[0]:

        with st.container(border=True):

            _mw_card_header("Policy Mix by Customer Segment",

                            f"Binned {_mw_pretty.get(_mw_dimension, str(_mw_dimension))} distribution across policies",

                            "100% STACKED · P1–P99")

            if _mw_segment_data and _mw_filter_classes:

                _mw_first_bounds, _ = _mw_hist_arrays(_mw_segment_data, _mw_filter_classes[0])

                if _mw_first_bounds is not None and len(_mw_first_bounds) > 1:

                    _mw_idx_groups = np.array_split(np.arange(len(_mw_first_bounds) - 1), min(4, len(_mw_first_bounds) - 1))

                    _mw_segment_labels = []

                    _mw_segment_counts = {cl: [] for cl in _mw_filter_classes}

                    for _mw_indices in _mw_idx_groups:

                        _mw_lo = float(_mw_first_bounds[_mw_indices[0]])

                        _mw_hi = float(_mw_first_bounds[_mw_indices[-1] + 1])

                        _mw_prec = 0 if max(abs(_mw_lo), abs(_mw_hi)) >= 10 else 2

                        _mw_segment_labels.append(f"{_mw_lo:,.{_mw_prec}f} – {_mw_hi:,.{_mw_prec}f}")

                        for _mw_cls in _mw_filter_classes:

                            _, _mw_counts = _mw_hist_arrays(_mw_segment_data, _mw_cls)

                            _mw_segment_counts[_mw_cls].append(float(_mw_counts[_mw_indices].sum()) if _mw_counts is not None else 0)

                    _mw_seg_total = np.sum(np.array(list(_mw_segment_counts.values())), axis=0)

                    _mw_fig = go.Figure()

                    for _mw_cls in _mw_filter_classes:

                        _mw_vals = np.asarray(_mw_segment_counts[_mw_cls])

                        _mw_pct = np.divide(_mw_vals * 100, _mw_seg_total, out=np.zeros_like(_mw_vals), where=_mw_seg_total > 0)

                        _mw_fig.add_bar(y=_mw_segment_labels[::-1], x=_mw_pct[::-1], orientation="h",

                                        name=_mw_cls, marker_color=_mw_colors.get(_mw_cls, "#8296ac"),

                                        hovertemplate=f"{_mw_cls}: %{{x:.1f}}%<extra></extra>")

                    _mw_fig.update_layout(barmode="stack", xaxis=dict(range=[0, 100], ticksuffix="%"),

                                          bargap=.38)

                    _mw_style(_mw_fig, height=275, legend=True)

                    st.plotly_chart(_mw_fig, width="stretch", config={"displayModeBar": False})

                else:

                    st.info("Segment histogram is not available in distributions.json.")

            else:

                st.info("No numeric distribution for the selected feature.")

            st.caption("Based on 1st–99th percentile histogram bins · across all years (year filter does not apply here).")

    with _mw_row_2[1]:

        with st.container(border=True):

            _mw_card_header("Driver Age Profile", "Non-missing ages, grouped from existing histogram bins", "DRIVER PROFILE")

            _mw_age_bounds, _ = _mw_hist_arrays(_mw_age_data, _mw_class_order[0]) if _mw_class_order else (None, None)

            if _mw_age_bounds is not None:

                _mw_age_groups = ["<25", "25–34", "35–44", "45–54", "55–64", "65+"]

                _mw_ages = np.zeros(6, dtype=float)

                for _mw_cls in _mw_filter_classes:

                    _mw_b, _mw_cnt = _mw_hist_arrays(_mw_age_data, _mw_cls)

                    if _mw_cnt is None:

                        continue

                    _mw_mid = (_mw_b[:-1] + _mw_b[1:]) / 2

                    _mw_bins_id = np.select([_mw_mid < 25, _mw_mid < 35, _mw_mid < 45,

                                              _mw_mid < 55, _mw_mid < 65], [0, 1, 2, 3, 4], default=5)

                    for _mw_i in range(6):

                        _mw_ages[_mw_i] += float(_mw_cnt[_mw_bins_id == _mw_i].sum())

                _mw_fig = go.Figure(go.Bar(x=_mw_age_groups, y=_mw_ages,

                    marker_color="#8496f4", text=[f"{n:,.0f}" for n in _mw_ages],

                    textposition="outside", textfont=dict(size=10, color="#526782")))

                _mw_fig.update_layout(bargap=.25, yaxis_title="Records")

                _mw_style(_mw_fig, height=275)

                st.plotly_chart(_mw_fig, width="stretch", config={"displayModeBar": False})

                st.caption("Age group assignment approximated from bin midpoints · all years.")

            else:

                st.info("Driver-age histogram is unavailable.")


    _mw_row_3 = st.columns([1.12, 1], gap="medium")

    with _mw_row_3[0]:

        with st.container(border=True):

            _mw_card_header("Median Vehicle Value by Policy", "Approximate median from trimmed vehicle-value histograms", "VEHICLE PROFILE")

            _mw_vehicle_means = {}

            for _mw_cls in _mw_filter_classes:

                _mw_bins, _mw_counts = _mw_hist_arrays(_mw_vehicle_data, _mw_cls)

                if _mw_counts is not None and _mw_counts.sum() > 0:

                    _mw_cumsum = np.cumsum(_mw_counts)

                    _mw_loc = min(int(np.searchsorted(_mw_cumsum, _mw_counts.sum()/2)), len(_mw_counts)-1)

                    _mw_prev = float(_mw_cumsum[_mw_loc - 1]) if _mw_loc > 0 else 0

                    _mw_fraction = float((_mw_counts.sum()/2 - _mw_prev)/_mw_counts[_mw_loc]) if _mw_counts[_mw_loc] else .5

                    _mw_vehicle_means[_mw_cls] = float(_mw_bins[_mw_loc] + _mw_fraction * (_mw_bins[_mw_loc + 1]-_mw_bins[_mw_loc]))

            if _mw_vehicle_means:

                _mw_vals = np.array(list(_mw_vehicle_means.values()))

                _mw_names = list(_mw_vehicle_means)

                _mw_fig = go.Figure(go.Bar(x=_mw_vals[::-1], y=_mw_names[::-1], orientation="h",

                    marker_color=[_mw_colors.get(c, "#8296ac") for c in _mw_names[::-1]],

                    text=[f"{v:,.0f}" for v in _mw_vals[::-1]], textposition="outside",

                    textfont=dict(size=10)))

                _mw_fig.update_layout(xaxis_range=[0, max(_mw_vals)*1.22], xaxis_title="Vehicle value (source units)")

                _mw_style(_mw_fig, height=260)

                st.plotly_chart(_mw_fig, width="stretch", config={"displayModeBar": False})

            else:

                st.info("Vehicle-value histogram unavailable; no median estimates are shown.")

            st.caption("Estimated from histogram bins; not exact raw-data medians · all years.")

    with _mw_row_3[1]:

        with st.container(border=True):

            _mw_card_header("Candidate Feature Readiness", "Features used in the recommendation model", "DATA QUALITY")

            _mw_columns = list(dict.fromkeys(FEATURES))

            _mw_ready_html = '<div class="mw-feature-grid">'

            for _mw_feature in _mw_columns:

                _mw_available = _mw_feature in DIST

                _mw_status = "Histogram ready" if _mw_available else "No histogram"

                _mw_status_color = "#159b8b" if _mw_available else "#8da0b0"

                _mw_ready_html += (

                    '<div class="mw-feature-row"><div class="mw-feature-line">'

                    f'<span class="mw-feature-name">{_mw_escape(_mw_feature)}</span>'

                    f'<span class="mw-feature-status" style="color:{_mw_status_color}">{_mw_status}</span>'

                    '</div><div class="mw-feature-track">'

                    f'<div class="mw-feature-fill" style="width:{100 if _mw_available else 0}%"></div>'

                    '</div></div>'

                )

            st.markdown(_mw_ready_html + '</div>', unsafe_allow_html=True)

            st.caption("Histogram availability ≠ non-missing feature completeness. Exact missingness is not in the available summaries.")

    _mw_note_share = (float(_mw_base_dist.max()) / _mw_base_total) if _mw_base_total else 0

    st.markdown(

        '<div class="mw-note">✦ &nbsp; <strong>Analytical Notes</strong><br>'

        f'<b>{_mw_escape(str(_mw_base_dist.idxmax() if _mw_base_total else "—"))}</b> is the largest class in the overall dataset '

        f'(<b>{_mw_note_share:.1%}</b> of records). '

        f'There are <b>{DASH["n_customers"]:,}</b> distinct insured IDs and <b>{DASH["clean_rows"]:,}</b> cleaned rows. '

        'Use class balance when interpreting recommendation performance; histogram-based panels are trimmed to P1–P99. '

        'Individual insured counts and numeric profiles cannot be filtered by year without record-level data.'

        '</div>', unsafe_allow_html=True)

    # Page 4 follows the new MotorWise overview layout only.

    # The original standalone feature-explorer chart is intentionally omitted.

    with st.expander("▸ Dataset requirements & interpretation"):

        st.markdown(f"""- **Raw rows:** {DASH['raw_rows']:,}  

- **Cleaned rows:** {DASH['clean_rows']:,}  

- **Distinct insured IDs:** {DASH['n_customers']:,} (overall, not filtered)  

- **Candidate inputs:** {len(INPUT_COLS)}; model features (including derived features): {len(FEATURES)}  

- **Policy / year filters:** use `dashboard.json` aggregated counts.  

- **Driver / vehicle profiles:** use `distributions.json` P1–P99 histograms, which do not contain a year breakdown.  

- **Feature completeness:** cannot be determined without actual missing-value counts for each feature.  

- **Research interpretation:** descriptive comparisons are not model predictions or causal evidence.""")

    st.markdown('<div class="mw-footline">Dashboard scope: policy_type + insured_id + year + model input features &nbsp; · &nbsp; Visualized from project summary files, not synthetic demo values.</div>',

                unsafe_allow_html=True)
