"""Dashboard: Comunicación en niños con TEA (NSCH 2016–2025).

Datos: National Survey of Children's Health (U.S. Census Bureau / HRSA-MCHB), microdatos públicos.
- data/nsch_solo_tea_limpio.csv: un registro por niño de 3 a 17 años con TEA actual.
- data/nsch_prevalencia_agregada.csv: sumas de pesos de todos los niños de 3 a 17 años, para la prevalencia.
Todos los porcentajes son ponderados con el peso muestral (fwc). IC 95 % por linealización de Taylor.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots
import streamlit as st

st.set_page_config(page_title="Comunicación en niños con TEA · NSCH", page_icon="🧩", layout="wide")

DATA = Path(__file__).parent / "data"


TEAL, TERRACOTA, OCRE = "#0a8f88", "#c4552f", "#d9a21b"
CARBON, TEXTO_2, GRID, LINEA = "#2f3640", "#7a7f87", "#eceae6", "#d9d4cd"
RAMPA_TEAL = ["#5fb8b0", "#16837a", "#0d4a46"]               # ordinal: claro → oscuro
RAMPA_NEUTRA = ["#b8afa5", "#8f867c", "#655d55", "#3b3631"]  # ordinal neutra cálida
GRIS_CALIDO = RAMPA_NEUTRA[0]
COL_IND = {"Trastorno de habla o lenguaje": TERRACOTA, "Problemas de conducta": OCRE, "Ansiedad": TEAL}
SEV_COLOR = dict(zip(["Leve", "Moderada", "Severa"], RAMPA_TEAL))
HABLA_COLOR = {"Con trastorno de habla/lenguaje": TERRACOTA, "Sin trastorno de habla/lenguaje": GRIS_CALIDO}
ESCALA_MAPA = [[0, "#e6f3f1"], [0.5, RAMPA_TEAL[0]], [1, RAMPA_TEAL[2]]]
ERROR = "rgba(47,54,64,0.45)"

pio.templates["tablero"] = go.layout.Template(layout=dict(
    font=dict(family="'Source Sans 3', 'Source Sans Pro', 'Segoe UI', sans-serif", size=13, color=CARBON),
    separators=",.",  # decimales con coma y miles con punto, como en el resto del tablero
    colorway=[TEAL, TERRACOTA, OCRE], paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    xaxis=dict(gridcolor=GRID, linecolor=LINEA, zerolinecolor=LINEA, tickfont=dict(color=TEXTO_2), title_font=dict(color=TEXTO_2)),
    yaxis=dict(gridcolor=GRID, linecolor=LINEA, zerolinecolor=LINEA, tickfont=dict(color=TEXTO_2), title_font=dict(color=TEXTO_2)),
    hoverlabel=dict(bgcolor="white", bordercolor=LINEA, font=dict(color=CARBON, size=13)),
    legend=dict(font=dict(color=CARBON)), coloraxis=dict(colorbar=dict(tickfont=dict(color=TEXTO_2)))))
pio.templates.default = "plotly_white+tablero"
ORDEN_SEV = ["Leve", "Moderada", "Severa"]
ORDEN_POB = ["<100% FPL", "100-199% FPL", "200-399% FPL", "400%+ FPL"]
# Línea de pobreza federal de EE. UU. (FPL) 2025 para una familia de 4 personas: 32.150 USD al año (HHS)
ETQ_POB = {"<100% FPL": "En pobreza (menos de 32 mil USD)", "100-199% FPL": "Ingreso bajo (32 a 64 mil USD)",
           "200-399% FPL": "Ingreso medio (64 a 129 mil USD)", "400%+ FPL": "Ingreso alto (129 mil USD o más)"}
POB_COLOR = dict(zip(ORDEN_POB, RAMPA_NEUTRA))  # ingreso: rampa neutra (más oscuro, más ingreso)
NOTA_POB = ("Ingreso anual de una familia de 4 personas, con la línea de pobreza federal de EE. UU. de 2025 (32.150 USD); "
            "el umbral cambia según el tamaño del hogar y el año.")
ORDEN_EDAD = ["3-5", "6-11", "12-17"]
NOMBRE_ESTADO = {
    "AL": "Alabama", "AK": "Alaska", "AZ": "Arizona", "AR": "Arkansas", "CA": "California", "CO": "Colorado",
    "CT": "Connecticut", "DE": "Delaware", "DC": "Distrito de Columbia", "FL": "Florida", "GA": "Georgia", "HI": "Hawái",
    "ID": "Idaho", "IL": "Illinois", "IN": "Indiana", "IA": "Iowa", "KS": "Kansas", "KY": "Kentucky", "LA": "Luisiana",
    "ME": "Maine", "MD": "Maryland", "MA": "Massachusetts", "MI": "Míchigan", "MN": "Minnesota", "MS": "Misisipi",
    "MO": "Misuri", "MT": "Montana", "NE": "Nebraska", "NV": "Nevada", "NH": "Nuevo Hampshire", "NJ": "Nueva Jersey",
    "NM": "Nuevo México", "NY": "Nueva York", "NC": "Carolina del Norte", "ND": "Dakota del Norte", "OH": "Ohio",
    "OK": "Oklahoma", "OR": "Oregón", "PA": "Pensilvania", "RI": "Rhode Island", "SC": "Carolina del Sur",
    "SD": "Dakota del Sur", "TN": "Tennessee", "TX": "Texas", "UT": "Utah", "VT": "Vermont", "VA": "Virginia",
    "WA": "Washington", "WV": "Virginia Occidental", "WI": "Wisconsin", "WY": "Wyoming"}
HABLA = {"TEA + trastorno habla/lenguaje": "Con trastorno de habla/lenguaje",
         "TEA sin trastorno habla/lenguaje": "Sin trastorno de habla/lenguaje"}
CONDS = {"habla_lenguaje_actual": "Trastorno de habla o lenguaje", "conducta_actual": "Problemas de conducta",
         "ansiedad_actual": "Ansiedad", "tdah_actual": "TDAH", "retraso_desarrollo_actual": "Retraso del desarrollo",
         "discapacidad_intelectual_actual": "Discapacidad intelectual", "depresion_actual": "Depresión"}
BOOL = list(CONDS) + ["tea_tratamiento_conductual", "tea_medicacion", "terapia_especial",
                      "amigos_mucha_dificultad", "comparte_ideas_no_bien", "explica_pocas_veces"]
LAYOUT = dict(margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=-0.18))
N_MIN = 30


@st.cache_data
def cargar():
    tea = pd.read_csv(DATA / "nsch_solo_tea_limpio.csv")
    for c in BOOL:
        tea[c] = tea[c].map({True: 1.0, False: 0.0, "True": 1.0, "False": 0.0})
    tea["habla"] = tea["tea_x_habla"].map(HABLA)
    tea["severidad"] = tea["tea_severidad"]
    tea["ingreso"] = tea["pobreza"]
    tea["ingreso_veces"] = tea["fpl_i1"] / 100  # ingreso en veces la línea de pobreza
    agg = pd.read_csv(DATA / "nsch_prevalencia_agregada.csv")
    return tea, agg


TEA, AGG = cargar()
ANIOS = sorted(TEA["anio"].unique().tolist())
ESTADOS = sorted(AGG["estado"].dropna().unique().tolist(), key=lambda e: NOMBRE_ESTADO.get(e, e))
RAZAS = sorted(TEA["raza_etnia"].dropna().unique().tolist())


def est(d, col, valor=None):
    """% ponderado (fwc) de col == 1 (o == valor), IC 95 % por linealización de Taylor y n sin ponderar."""
    s = d[d[col].notna()]
    n = len(s)
    if n == 0:
        return dict(pct=np.nan, lo=np.nan, hi=np.nan, n=0, ok=False)
    y = (s[col] == valor).astype(float) if valor is not None else s[col].astype(float)
    w = s["fwc"].astype(float)
    W = w.sum()
    p = float((w * y).sum() / W)
    z = w * (y - p) / W
    h = s["estrato_diseno"]
    nh = z.groupby(h).transform("size")
    dev2 = (z - z.groupby(h).transform("mean")) ** 2
    var = float((dev2 * nh / (nh - 1)).where(nh > 1, 0).sum())
    se = np.sqrt(var)
    return dict(pct=100 * p, lo=100 * max(p - 1.96 * se, 0), hi=100 * min(p + 1.96 * se, 1), n=n,
                ok=bool(n >= N_MIN and (p == 0 or se / p <= 0.3)))


def fmt_pct(v, d=1):
    return "—" if v is None or pd.isna(v) else f"{v:,.{d}f} %".replace(",", "X").replace(".", ",").replace("X", ".")


def fmt_num(v):
    return "—" if pd.isna(v) else f"{v:,.0f}".replace(",", ".")


DEFAULTS = {"f_anios": (ANIOS[0], ANIOS[-1]), "f_anio": None, "f_estado": [], "f_edad": [], "f_sexo": [], "f_raza": [],
            "f_ingreso": [], "f_sev": [], "f_habla": [], "f_cond": "Todas"}
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)
st.session_state.setdefault("ver", 0)


def refrescar():
    st.session_state.ver += 1


def cambio_periodo():
    st.session_state.f_anio = None  # mover el periodo quita el año elegido en el gráfico
    refrescar()


def quitar_anio():
    st.session_state.f_anio = None
    refrescar()


def limpiar():
    for k, v in DEFAULTS.items():
        st.session_state[k] = v
    refrescar()


def anios_activos():
    """Años que filtran el tablero: el año elegido en el gráfico o, si no hay, el rango del periodo."""
    s = st.session_state
    return (s.f_anio, s.f_anio) if s.f_anio else tuple(s.f_anios)


def clave(nombre):
    return f"{nombre}_{st.session_state.ver}"


def filtrar_tea(excepto=()):
    s, d = st.session_state, TEA
    a0, a1 = anios_activos()
    if "anio" not in excepto:
        d = d[d["anio"].between(a0, a1)]
    for clave, col in [("f_estado", "estado"), ("f_edad", "grupo_edad"), ("f_sexo", "sexo"), ("f_raza", "raza_etnia"),
                       ("f_ingreso", "ingreso"), ("f_sev", "severidad"), ("f_habla", "habla")]:
        if s[clave] and clave not in excepto:
            d = d[d[col].isin(s[clave])]
    if s.f_cond != "Todas" and "f_cond" not in excepto:
        col = {v: k for k, v in CONDS.items()}[s.f_cond]
        d = d[d[col] == 1]
    return d


def filtrar_agg(excepto=()):
    s, d = st.session_state, AGG
    a0, a1 = anios_activos()
    if "anio" not in excepto:
        d = d[d["anio"].between(a0, a1)]
    for clave, col in [("f_estado", "estado"), ("f_edad", "grupo_edad"), ("f_sexo", "sexo"), ("f_raza", "raza_etnia"),
                       ("f_ingreso", "pobreza")]:
        if s[clave] and clave not in excepto:
            d = d[d[col].isin(s[clave])]
    return d


def al_seleccionar(nombre, filtro):
    """Clic en un elemento -> filtra todo el tablero por ese valor. Clic de nuevo en el mismo elemento -> quita el filtro."""
    k = clave(nombre)

    def cb():
        pts = st.session_state[k].selection.points
        vals = []
        for p in pts:
            cd = p.get("customdata")
            v = cd.get("0") if isinstance(cd, dict) else cd[0] if isinstance(cd, (list, tuple)) else cd
            if v is not None and v not in vals:
                vals.append(v)
        s = st.session_state
        if filtro == "f_anio":
            nuevo = int(float(vals[0])) if vals else None
            s.f_anio = None if nuevo == s.f_anio else nuevo
        elif filtro == "f_cond":
            nuevo = vals[0] if vals else "Todas"
            s.f_cond = "Todas" if nuevo == s.f_cond else nuevo
        else:
            nuevo = vals[:1]
            s[filtro] = [] if nuevo == list(s[filtro]) else nuevo
        refrescar()
    return k, cb


def opac(valor, seleccion):
    return 1.0 if not seleccion or valor in seleccion else 0.25


# ================================================================ ENCABEZADO
c1, c2 = st.columns([5, 1])
with c1:
    st.title("Comunicación en niños con TEA")
    st.caption("¿Cuántos niños con trastorno del espectro autista (TEA) tienen además dificultades de habla o lenguaje, "
               "cómo se relaciona eso con su conducta, su ansiedad y su comunicación diaria, y quién recibe apoyo? "
               "Encuesta Nacional de Salud Infantil de EE. UU. (NSCH), 2016–2025.")
with c2:
    with st.popover("Acerca de / ayuda", width="stretch"):
        st.markdown(
            "**Cómo usarlo**\n"
            "- Acota con los filtros de arriba.\n"
            "- **Haz clic** en una barra, un estado del mapa o un punto de la línea para filtrar todo el tablero; "
            "**clic de nuevo** en el mismo elemento para quitar ese filtro. Todo lo que se elige en un gráfico "
            "aparece también en los filtros de arriba, y viceversa.\n"
            "- Pasa el cursor para ver el valor, su IC 95 % y el número de niños en la muestra.\n\n"
            "**Cómo leer los números**\n"
            "- Todos los porcentajes están **ponderados** con el peso muestral: representan a la población de EE. UU.\n"
            "- Las barras tenues y los puntos huecos tienen pocos casos (n < 30) o un error alto: tómalos con cautela.\n"
            "- El IC 95 % es el margen de error de cada porcentaje. Cuanto más estrecho el filtro (por ejemplo, un solo "
            "estado), menos niños quedan por año y más ancho es el intervalo.\n"
            "- «Trastorno de habla o lenguaje» es la mejor aproximación disponible a la dificultad de comunicación; "
            "no equivale a «no verbal».\n"
            "- Datos de reporte parental, transversales: muestran asociaciones, no causas.")

# FILTROS
with st.container(border=True):
    f = st.columns([1.6, 1.6, 1, 1, 1.3, 1.4, 1.1, 1.4, 1.3, 0.9])
    f[0].slider("Periodo", ANIOS[0], ANIOS[-1], key="f_anios", on_change=cambio_periodo)
    if st.session_state.f_anio:
        f[0].button(f"Solo {st.session_state.f_anio}  ✕", on_click=quitar_anio, type="primary",
                    help="Año elegido en el gráfico de evolución. Clic para volver al periodo completo.")
    f[1].multiselect("Estado", ESTADOS, key="f_estado", placeholder="Todos", format_func=lambda e: NOMBRE_ESTADO.get(e, e),
                     on_change=refrescar)
    f[2].multiselect("Edad", ORDEN_EDAD, key="f_edad", placeholder="Todas", format_func=lambda v: f"{v} años", on_change=refrescar)
    f[3].multiselect("Sexo", ["Masculino", "Femenino"], key="f_sexo", placeholder="Ambos", on_change=refrescar)
    f[4].multiselect("Raza o etnia", RAZAS, key="f_raza", placeholder="Todas", on_change=refrescar)
    f[5].multiselect("Ingreso del hogar", ORDEN_POB, key="f_ingreso", placeholder="Todos", format_func=ETQ_POB.get,
                     on_change=refrescar)
    f[6].multiselect("Severidad TEA", ORDEN_SEV, key="f_sev", placeholder="Todas", on_change=refrescar)
    f[7].multiselect("Habla o lenguaje", list(HABLA_COLOR), key="f_habla", placeholder="Todos",
                     format_func=lambda v: "Con trastorno" if v.startswith("Con") else "Sin trastorno", on_change=refrescar)
    f[8].selectbox("Condición asociada", ["Todas"] + list(CONDS.values()), key="f_cond", on_change=refrescar)
    f[9].markdown("<div style='height:1.75rem'></div>", unsafe_allow_html=True)
    f[9].button("Limpiar", on_click=limpiar, width="stretch")

SEL = filtrar_tea()
SEL_AGG = filtrar_agg()
a0, a1 = anios_activos()
n_anios = a1 - a0 + 1

# INDICADORES
def prevalencia(d):
    return 100 * d["peso_tea"].sum() / d["peso_total"].sum() if d["peso_total"].sum() else np.nan


k = st.columns(5)
habla_sel, habla_tot = est(SEL, "habla_lenguaje_actual"), est(TEA, "habla_lenguaje_actual")
sev_sel = est(SEL[SEL["tea_grupo"].notna()].assign(_ms=lambda x: (x["tea_grupo"] != "TEA leve").astype(float)), "_ms")
sev_tot = est(TEA[TEA["tea_grupo"].notna()].assign(_ms=lambda x: (x["tea_grupo"] != "TEA leve").astype(float)), "_ms")
prev_sel, prev_tot = prevalencia(SEL_AGG), prevalencia(AGG)
k[0].metric("Registros (niños con TEA en la muestra)", fmt_num(len(SEL)),
            help="Número de niños encuestados con TEA actual que cumplen los filtros (sin ponderar).")
pob = SEL['fwc'].sum() / n_anios
k[1].metric("Niños con TEA representados por año",
            (f"{pob / 1e6:,.2f} M" if pob >= 1e5 else f"{pob / 1e3:,.1f} mil").replace(".", ","),
            help="Suma de pesos muestrales dividida entre los años del periodo: población de EE. UU. que representan.")
k[2].metric("Prevalencia de TEA (3 a 17 años)", fmt_pct(prev_sel, 2),
            delta=None if np.isclose(prev_sel, prev_tot) else f"{prev_sel - prev_tot:+.2f}".replace(".", ",") + " pp frente al total",
            delta_color="off", help="% ponderado de niños de 3 a 17 años con TEA actual. No cambia con los filtros de severidad, habla ni condición.")
k[3].metric("Con trastorno de habla o lenguaje", fmt_pct(habla_sel["pct"]),
            delta=None if np.isclose(habla_sel["pct"], habla_tot["pct"], equal_nan=True) else f"{habla_sel['pct'] - habla_tot['pct']:+.1f}".replace(".", ",") + " pp frente al total",
            delta_color="off", help=f"IC 95 %: {fmt_pct(habla_sel['lo'])} a {fmt_pct(habla_sel['hi'])}")
k[4].metric("TEA moderado o severo", fmt_pct(sev_sel["pct"]),
            delta=None if np.isclose(sev_sel["pct"], sev_tot["pct"], equal_nan=True) else f"{sev_sel['pct'] - sev_tot['pct']:+.1f}".replace(".", ",") + " pp frente al total",
            delta_color="off", help=f"IC 95 %: {fmt_pct(sev_sel['lo'])} a {fmt_pct(sev_sel['hi'])}")

if len(SEL) < N_MIN:
    st.warning(f"La selección tiene solo {len(SEL)} niños con TEA: amplía los filtros para obtener estimaciones confiables.")
else:
    p_ini = prevalencia(filtrar_agg(("anio",)).query("anio == @a0"))
    p_fin = prevalencia(filtrar_agg(("anio",)).query("anio == @a1"))
    mayores = SEL[SEL["edad"] >= 6]
    ci = est(mayores[mayores["habla"] == "Con trastorno de habla/lenguaje"], "comparte_ideas_no_bien")
    si = est(mayores[mayores["habla"] == "Sin trastorno de habla/lenguaje"], "comparte_ideas_no_bien")
    texto = (f"Entre **{a0}** y **{a1}**, la prevalencia de TEA en la selección pasó de **{fmt_pct(p_ini, 2)}** a "
             f"**{fmt_pct(p_fin, 2)}**. " if a0 != a1 else f"En **{a0}**, la prevalencia de TEA en la selección fue **{fmt_pct(p_fin, 2)}**. ")
    texto += (f"De los niños con TEA, **{fmt_pct(habla_sel['pct'])}** tiene además un trastorno de habla o lenguaje; entre los de 6 a 17 años "
              f"con ese trastorno, **{fmt_pct(ci['pct'])}** no logra compartir ideas con sus padres, frente a **{fmt_pct(si['pct'])}** sin él.")
    st.markdown(f"<div style='background:#eef6f5;border-left:4px solid {TEAL};border-radius:6px;padding:0.8rem 1rem;"
                f"color:{CARBON};margin-bottom:1rem'>"
                + re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", texto) + "</div>", unsafe_allow_html=True)

#  VISTA PRINCIPAL + MAPA
izq, der = st.columns([7, 5])
with izq:
    with st.container(border=True):
        st.subheader("Evolución en el tiempo")
        r0, r1 = st.session_state.f_anios
        st.caption(f"Periodo {r0}–{r1}. Arriba: prevalencia de TEA. Abajo: % de niños con TEA con cada condición "
                   "(banda: IC 95 %; puntos huecos: menos de 30 casos). Clic en un punto para ver solo ese año; clic de nuevo para quitarlo.")
        base = filtrar_agg(("anio",))
        base = base[base["anio"].between(r0, r1)]
        prev_anio = base.groupby("anio").apply(lambda g: pd.Series({"prev": prevalencia(g), "n": g["n_tea"].sum()}),
                                               include_groups=False).reset_index()
        # cada línea ignora el filtro que la define (si no, filtrar «con trastorno de habla» la dejaría en 100 %)
        INDIC = [("habla_lenguaje_actual", "Trastorno de habla o lenguaje", ("anio", "f_habla")),
                 ("conducta_actual", "Problemas de conducta", ("anio",)), ("ansiedad_actual", "Ansiedad", ("anio",))]
        filas = []
        for col, nombre, excl in INDIC:
            if st.session_state.f_cond == nombre:
                excl = excl + ("f_cond",)
            t = filtrar_tea(excl)
            t = t[t["anio"].between(r0, r1)]
            for a in range(r0, r1 + 1):
                filas.append(dict(anio=a, indicador=nombre, **est(t[t["anio"] == a], col)))
        cond_t = pd.DataFrame(filas)
        sel_a = [st.session_state.f_anio] if st.session_state.f_anio else []
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.38, 0.62], vertical_spacing=0.08)
        fig.add_trace(go.Scatter(x=prev_anio["anio"], y=prev_anio["prev"], mode="lines+markers", name="Prevalencia de TEA", legendgroup="prev",
                                 line=dict(color=CARBON, width=3), customdata=prev_anio[["anio", "n"]],
                                 marker=dict(size=9, color=CARBON, opacity=[opac(a, sel_a) for a in prev_anio["anio"]]),
                                 hovertemplate="%{x}: %{y:.2f} % de los niños de 3 a 17 años<br>Niños con TEA en la muestra: %{customdata[1]:,}<extra></extra>"),
                      row=1, col=1)
        # etiquetas de valor en un trace aparte, sin hover (no clicable) y del mismo grupo de leyenda
        tope = (prev_anio["prev"].max() or 1) * 1.3
        fig.add_trace(go.Scatter(x=prev_anio["anio"], y=prev_anio["prev"] + tope * 0.04, mode="text", text=[fmt_pct(v, 1) for v in prev_anio["prev"]],
                                 textposition="top center", textfont=dict(size=12, color=CARBON), legendgroup="prev",
                                 showlegend=False, hoverinfo="skip"), row=1, col=1)
        for nombre, color in COL_IND.items():
            d = cond_t[cond_t["indicador"] == nombre]
            fig.add_trace(go.Scatter(x=list(d["anio"]) + list(d["anio"][::-1]), y=list(d["hi"]) + list(d["lo"][::-1]),
                                     fill="toself", fillcolor=color, opacity=0.12, line=dict(width=0), hoverinfo="skip",
                                     showlegend=False, legendgroup=nombre), row=2, col=1)
            nota = ["" if ok else "<br><i>Pocos casos: estimación poco confiable</i>" for ok in d["ok"]]
            fig.add_trace(go.Scatter(x=d["anio"], y=d["pct"], mode="lines+markers", name=nombre, legendgroup=nombre, line=dict(color=color, width=2.5),
                                     marker=dict(size=[7 + 7 * min(n, 2000) / 2000 for n in d["n"]], color=color,
                                                 symbol=["circle" if ok else "circle-open" for ok in d["ok"]],
                                                 line=dict(width=2, color=color),
                                                 opacity=[opac(a, sel_a) for a in d["anio"]]),
                                     customdata=np.stack([d["anio"], d["lo"], d["hi"], d["n"], nota], axis=1),
                                     hovertemplate=nombre + " · %{x}: %{y:.1f} %<br>IC 95 %: %{customdata[1]:.1f} a %{customdata[2]:.1f} %"
                                                   "<br>Niños en la muestra: %{customdata[3]:,}%{customdata[4]}<extra></extra>"), row=2, col=1)
        fig.update_yaxes(title_text="% de niños 3–17", ticksuffix=" %", row=1, col=1, range=[0, tope])
        fig.update_yaxes(title_text="% de niños con TEA", ticksuffix=" %", range=[0, 100], row=2, col=1)
        fig.update_xaxes(dtick=1, range=[r0 - 0.5, r1 + 0.5])
        fig.update_layout(height=520, **LAYOUT)
        k_, cb_ = al_seleccionar("g_tiempo", "f_anio")
        st.plotly_chart(fig, width="stretch", theme=None, key=k_, on_select=cb_, selection_mode="points")

with der:
    with st.container(border=True):
        st.subheader("Prevalencia de TEA por estado")
        st.caption((f"Promedio {a0}–{a1}." if a0 != a1 else f"Año {a0}.") + " Pasa el cursor para ver el estado; clic para filtrar, clic de nuevo para quitarlo.")
        m = filtrar_agg(("f_estado",)).groupby("estado").agg(peso_tea=("peso_tea", "sum"), peso_total=("peso_total", "sum"),
                                                             n_tea=("n_tea", "sum"), n=("n_ninos", "sum")).reset_index()
        m["prev"] = 100 * m["peso_tea"] / m["peso_total"]
        m["nota"] = np.where(m["n_tea"] < N_MIN, "<br><i>Pocos casos: estimación poco confiable</i>", "")
        m["nombre"] = m["estado"].map(NOMBRE_ESTADO).fillna(m["estado"])
        fig = go.Figure(go.Choropleth(
            locations=m["estado"], z=m["prev"], locationmode="USA-states", colorscale=ESCALA_MAPA,
            marker_line_color=[CARBON if e in st.session_state.f_estado else "white" for e in m["estado"]],
            marker_line_width=[2 if e in st.session_state.f_estado else 0.6 for e in m["estado"]],
            colorbar=dict(title=dict(text="Prevalencia", font=dict(color=TEXTO_2)), ticksuffix=" %", thickness=12, len=0.7,
                          tickfont=dict(color=TEXTO_2), outlinewidth=0),
            customdata=m[["estado", "n_tea", "nota", "nombre"]],
            hovertemplate="<b>%{customdata[3]}</b> (%{customdata[0]})<br>Prevalencia de TEA: %{z:.2f} %"
                          "<br>Niños con TEA en la muestra: %{customdata[1]:,}%{customdata[2]}<extra></extra>"))
        fig.update_layout(geo=dict(scope="usa", bgcolor="rgba(0,0,0,0)", lakecolor="rgba(0,0,0,0)"), height=520, **LAYOUT)
        k_, cb_ = al_seleccionar("g_mapa", "f_estado")
        st.plotly_chart(fig, width="stretch", theme=None, key=k_, on_select=cb_, selection_mode="points")

v1, v2, v3 = st.columns(3)
with v1:
    with st.container(border=True):
        st.subheader("Severidad del TEA")
        st.caption("% de niños con TEA según la severidad que reportan sus padres (línea fina: IC 95 %). Clic en una barra para filtrar.")
        base = filtrar_tea(("f_sev",))
        d = pd.DataFrame([dict(sev=s, n_cat=int((base["severidad"] == s).sum()), **est(base, "severidad", s)) for s in ORDEN_SEV])
        etq_x = [f"<b>{s}</b><br><span style='color:#7a7f87'>{fmt_num(n)} niños</span>" for s, n in zip(d["sev"], d["n_cat"])]
        fig = go.Figure(go.Bar(x=etq_x, y=d["pct"], marker_color=[SEV_COLOR[s] for s in d["sev"]],
                               marker_opacity=[opac(s, st.session_state.f_sev) for s in d["sev"]], marker_line_width=0,
                               error_y=dict(type="data", symmetric=False, array=d["hi"] - d["pct"], arrayminus=d["pct"] - d["lo"],
                                            color=ERROR, thickness=1.5, width=5),
                               customdata=d[["sev", "n_cat", "lo", "hi"]],
                               hovertemplate="TEA %{customdata[0]}: %{y:.1f} %<br>IC 95 %: %{customdata[2]:.1f} a %{customdata[3]:.1f} %"
                                             "<br>Niños en la muestra: %{customdata[1]:,}<extra></extra>"))
        # etiquetas como anotaciones: un trace con `text` impide que Streamlit reciba el clic
        for x_, hi_, v_ in zip(etq_x, d["hi"], d["pct"]):
            fig.add_annotation(x=x_, y=hi_, text=f"<b>{fmt_pct(v_)}</b>", showarrow=False, yshift=14,
                               font=dict(size=16, color=CARBON))
        fig.update_layout(height=330, bargap=0.38, barcornerradius=6,
                          yaxis=dict(visible=False, range=[0, max(60, (d["hi"].max() or 0) * 1.2)]),
                          xaxis=dict(showline=True, linecolor=LINEA, tickfont=dict(size=13)), **LAYOUT)
        k_, cb_ = al_seleccionar("g_sev", "f_sev")
        st.plotly_chart(fig, width="stretch", theme=None, key=k_, on_select=cb_, selection_mode="points")

with v2:
    with st.container(border=True):
        st.subheader("Condiciones asociadas según severidad")
        st.caption("% con cada condición en TEA leve frente a moderado o severo. Clic para ver solo a esos niños.")
        base = filtrar_tea(("f_cond",))
        filas = []
        for col, nombre in CONDS.items():
            for g, etq in [("TEA leve", "Leve"), ("TEA moderado/severo", "Moderado o severo")]:
                filas.append(dict(cond=nombre, grupo=etq, **est(base[base["tea_grupo"] == g], col)))
        d = pd.DataFrame(filas)
        orden = d[d["grupo"] == "Moderado o severo"].sort_values("pct")["cond"].tolist()
        fig = go.Figure()
        for etq, color in [("Leve", SEV_COLOR["Leve"]), ("Moderado o severo", SEV_COLOR["Severa"])]:
            g = d[d["grupo"] == etq].set_index("cond").loc[orden].reset_index()
            fig.add_trace(go.Bar(y=g["cond"], x=g["pct"], orientation="h", name=etq, marker_color=color,
                                 marker_opacity=[opac(c, [] if st.session_state.f_cond == "Todas" else [st.session_state.f_cond]) * (1 if ok else 0.45)
                                                 for c, ok in zip(g["cond"], g["ok"])],
                                 customdata=np.stack([g["cond"], g["lo"], g["hi"], g["n"]], axis=1),
                                 hovertemplate="%{y} · " + etq + ": %{x:.1f} %<br>IC 95 %: %{customdata[1]:.1f} a %{customdata[2]:.1f} %"
                                               "<br>Niños en la muestra: %{customdata[3]:,}<extra></extra>"))
        for gi, etq in enumerate(["Leve", "Moderado o severo"]):
            g = d[d["grupo"] == etq].set_index("cond").loc[orden]
            for yi, v_ in enumerate(g["pct"]):
                fig.add_annotation(x=v_, y=yi + (-0.2 if gi == 0 else 0.2), text=fmt_pct(v_, 0), showarrow=False,
                                   xanchor="left", xshift=4, font=dict(size=11))
        fig.update_layout(barmode="group", height=330, xaxis=dict(ticksuffix=" %", range=[0, 100]), **LAYOUT)
        k_, cb_ = al_seleccionar("g_cond", "f_cond")
        st.plotly_chart(fig, width="stretch", theme=None, key=k_, on_select=cb_, selection_mode="points")

with v3:
    with st.container(border=True):
        st.subheader("Distribuciones")
        var = st.radio("Variable", ["Edad al diagnóstico", "Edad actual", "Ingreso del hogar"], horizontal=True,
                       label_visibility="collapsed", key="v_hist")
        col, xt, bins = {"Edad al diagnóstico": ("tea_edad_diagnostico", "Años", dict(start=0.5, end=15.5, size=1)),
                         "Edad actual": ("edad", "Años", dict(start=2.5, end=17.5, size=1)),
                         "Ingreso del hogar": ("ingreso_veces", "Ingreso anual del hogar (familia de 4, USD de 2025)",
                                               dict(start=0.5, end=4.25, size=0.25))}[var]
        st.caption("Histograma ponderado (% de niños con TEA), apilado por severidad.")
        d = SEL[SEL[col].notna() & SEL["severidad"].notna()]
        W = d["fwc"].sum()
        fig = go.Figure()
        for s in ORDEN_SEV:
            g = d[d["severidad"] == s]
            fig.add_trace(go.Histogram(x=g[col], y=100 * g["fwc"] / W if W else None, histfunc="sum", xbins=bins, name=s,
                                       marker_color=SEV_COLOR[s], marker_line_color="white", marker_line_width=0.8,
                                       hovertemplate=s + ": %{y:.1f} % en %{x}<extra></extra>"))
        if var == "Ingreso del hogar":
            fig.update_xaxes(tickvals=[1, 2, 3, 4.125], ticktext=["32 mil<br>(pobreza)", "64 mil", "96 mil", "129 mil<br>o más"])
        fig.update_layout(barmode="stack", height=320, xaxis_title=xt, yaxis=dict(ticksuffix=" %"),
                          **{**LAYOUT, "legend": dict(orientation="h", y=-0.4, traceorder="normal"), "margin": dict(l=10, r=10, t=30, b=50)})
        st.plotly_chart(fig, width="stretch", theme=None, key="g_hist")

w1, w2 = st.columns([6, 5])
with w1:
    with st.container(border=True):
        st.subheader("¿Cuánto les cuesta comunicarse en el día a día?")
        st.caption("% de niños con TEA con dificultad en cada situación, según tengan o no además un trastorno de habla o lenguaje. "
                   "Lo responden los padres. Clic en una barra para ver solo ese grupo.")
        base = filtrar_tea(("f_habla",))
        P = [("k8q21_etiqueta", "No logra compartir ideas<br>con sus padres <span style='color:#7a7f87'>(6 a 17 años)</span>",
              ["No muy bien", "Nada bien"]),
             ("makefriend_etiqueta", "Le cuesta hacer o<br>mantener amigos <span style='color:#7a7f87'>(6 a 17 años)</span>",
              ["Alguna dificultad", "Mucha dificultad"]),
             ("clearexp_etiqueta", "Rara vez explica lo que<br>vio o hizo <span style='color:#7a7f87'>(3 a 5 años, desde 2022)</span>",
              ["A veces", "Nunca"])]
        filas = []
        for col, preg, malas in P:
            b_ = base[base[col].notna()].copy()
            b_["_dif"] = b_[col].isin(malas).astype(float)
            for h in HABLA_COLOR:
                filas.append(dict(preg=preg, habla=h, **est(b_[b_["habla"] == h], "_dif")))
        d = pd.DataFrame(filas)
        orden_y = [p[1] for p in P][::-1]
        fig = go.Figure()
        grupos = list(HABLA_COLOR)[::-1]  # el primer trace queda abajo: "Con trastorno" arriba en cada pregunta
        for gi, h in enumerate(grupos):
            g = d[d["habla"] == h].set_index("preg").loc[orden_y].reset_index()
            nombre = "Con trastorno de habla o lenguaje" if h.startswith("Con") else "Sin trastorno de habla o lenguaje"
            fig.add_trace(go.Bar(y=g["preg"], x=g["pct"], orientation="h", name=nombre, marker_color=HABLA_COLOR[h], marker_line_width=0,
                                 marker_opacity=[opac(h, st.session_state.f_habla) * (1 if ok else 0.45) for ok in g["ok"]],
                                 error_x=dict(type="data", symmetric=False, array=g["hi"] - g["pct"], arrayminus=g["pct"] - g["lo"],
                                              color=ERROR, thickness=1.2, width=3),
                                 customdata=np.stack([g["habla"], g["lo"], g["hi"], g["n"]], axis=1),
                                 hovertemplate=nombre + ": %{x:.1f} %<br>IC 95 %: %{customdata[1]:.1f} a %{customdata[2]:.1f} %"
                                               "<br>Niños en la muestra: %{customdata[3]:,}<extra></extra>"))
            for yi, (v_, hi_) in enumerate(zip(g["pct"], g["hi"])):
                if pd.notna(v_):
                    fig.add_annotation(x=hi_, y=yi + (-0.2 if gi == 0 else 0.2), text=f"<b>{fmt_pct(v_, 0)}</b>", showarrow=False,
                                       xanchor="left", xshift=6, font=dict(size=13, color=CARBON))
        fig.update_layout(barmode="group", bargap=0.3, barcornerradius=4, height=430,
                          yaxis=dict(categoryorder="array", categoryarray=orden_y, tickfont=dict(size=13)),
                          xaxis=dict(range=[0, 100], ticksuffix=" %", gridcolor=GRID),
                          **{**LAYOUT, "legend": dict(orientation="h", y=-0.12, traceorder="reversed")})
        k_, cb_ = al_seleccionar("g_likert", "f_habla")
        st.plotly_chart(fig, width="stretch", theme=None, key=k_, on_select=cb_, selection_mode="points")

with w2:
    with st.container(border=True):
        st.subheader("¿Quién recibe apoyo? Servicios según el ingreso del hogar")
        st.caption("% de niños con TEA que recibe cada servicio; cada tono de gris es un nivel de ingreso (más oscuro, más ingreso). "
                   + NOTA_POB + " Clic en una barra para filtrar por ingreso.")
        base = filtrar_tea(("f_ingreso",))
        SERV = [("tea_tratamiento_conductual", "Tratamiento conductual<br>para el TEA <span style='color:#7a7f87'>(últimos 12 meses)</span>"),
                ("terapia_especial", "Terapia física, ocupacional<br>o de habla <span style='color:#7a7f87'>(necesita o recibe)</span>"),
                ("tea_medicacion", "Medicación para el TEA<br><span style='color:#7a7f87'>(actual)</span>")]
        filas = []
        for p in ORDEN_POB:
            g = base[base["ingreso"] == p]
            for col, nombre in SERV:
                filas.append(dict(ingreso=p, serv=nombre, **est(g, col)))
        d = pd.DataFrame(filas)
        orden_y = [s_[1] for s_ in SERV][::-1]
        fig = go.Figure()
        offs = [-0.3, -0.1, 0.1, 0.3]
        for gi, p in enumerate(ORDEN_POB[::-1]):  # el primer trace queda abajo: "En pobreza" arriba en cada servicio
            g = d[d["ingreso"] == p].set_index("serv").loc[orden_y].reset_index()
            fig.add_trace(go.Bar(y=g["serv"], x=g["pct"], orientation="h", name=ETQ_POB[p], marker_color=POB_COLOR[p], marker_line_width=0,
                                 marker_opacity=[opac(p, st.session_state.f_ingreso) * (1 if ok else 0.45) for ok in g["ok"]],
                                 customdata=np.stack([g["ingreso"], g["n"], g["lo"], g["hi"]], axis=1),
                                 hovertemplate=ETQ_POB[p] + "<br>%{x:.1f} % recibe el servicio<br>IC 95 %: %{customdata[2]:.1f} a %{customdata[3]:.1f} %"
                                               "<br>Niños en la muestra: %{customdata[1]:,}<extra></extra>"))
            for yi, v_ in enumerate(g["pct"]):
                if pd.notna(v_):
                    fig.add_annotation(x=v_, y=yi + offs[gi], text=fmt_pct(v_, 0), showarrow=False, xanchor="left", xshift=4,
                                       font=dict(size=11, color=CARBON))
        fig.update_layout(barmode="group", bargap=0.25, barcornerradius=3, height=470,
                          yaxis=dict(categoryorder="array", categoryarray=orden_y, tickfont=dict(size=13)),
                          xaxis=dict(range=[0, 100], ticksuffix=" %", gridcolor=GRID),
                          **{**LAYOUT, "legend": dict(orientation="h", y=-0.1, traceorder="reversed", font=dict(size=12))})
        k_, cb_ = al_seleccionar("g_serv", "f_ingreso")
        st.plotly_chart(fig, width="stretch", theme=None, key=k_, on_select=cb_, selection_mode="points")

with st.container(border=True):
    st.subheader("Detalle explorable")
    mostrar = st.toggle("Mostrar tabla de datos de la selección", value=False)
    if mostrar:
        tabla = SEL[["anio", "estado", "edad", "sexo", "raza_etnia", "ingreso", "severidad", "habla", "tea_edad_diagnostico",
                     "habla_lenguaje_actual", "conducta_actual", "ansiedad_actual", "tea_tratamiento_conductual",
                     "terapia_especial", "fwc"]].rename(columns={
            "anio": "Año", "estado": "Estado", "edad": "Edad", "sexo": "Sexo", "raza_etnia": "Raza o etnia",
            "ingreso": "Ingreso", "severidad": "Severidad TEA", "habla": "Habla o lenguaje",
            "tea_edad_diagnostico": "Edad al diagnóstico", "habla_lenguaje_actual": "Trastorno de habla",
            "conducta_actual": "Conducta", "ansiedad_actual": "Ansiedad", "tea_tratamiento_conductual": "Tratamiento conductual",
            "terapia_especial": "Terapia", "fwc": "Peso muestral"})
        tabla["Ingreso"] = tabla["Ingreso"].map(ETQ_POB)
        st.dataframe(tabla, width="stretch", hide_index=True, height=320)
        st.download_button("Descargar selección (CSV)", tabla.to_csv(index=False).encode("utf-8-sig"),
                           file_name="seleccion_tea_nsch.csv", mime="text/csv")
    else:
        st.caption(f"{fmt_num(len(SEL))} registros en la selección actual. Activa el interruptor para consultarlos y descargarlos.")

st.caption("Fuente: National Survey of Children's Health (NSCH) 2016–2025, U.S. Census Bureau y HRSA-MCHB, microdatos públicos "
           "(census.gov/programs-surveys/nsch). · Porcentajes ponderados con el peso muestral; IC 95 % por linealización de Taylor. · "
           "Notas: reporte parental; datos de EE. UU.; los ítems de 3 a 5 años sobre comunicación solo son comparables desde 2022.")
