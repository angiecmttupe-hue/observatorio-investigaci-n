# -*- coding: utf-8 -*-
# ============================================================
# DASHBOARD DE INVESTIGACIÓN – NARIÑO
# Efecto de la penetración de internet fijo sobre la tasa de
# homicidios en los municipios de Nariño (2019-2023)
# Panel: 64 municipios × 5 años (N = 320)
# Autoras: Jimena Buesaquillo, Angie Cabezas y María Fernanda González
# Ejecutar con:  streamlit run app.py
# ============================================================
import warnings
import gdown
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy.optimize import minimize, approx_fprime

st.set_page_config(
    page_title="Internet y Homicidios – Nariño",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded"
)

warnings.filterwarnings("ignore")
np.random.seed(42)
sns.set_style("whitegrid")

# ============================================================
# 2b. FUNCIONES ESPACIALES (SAR / SDM)
# ============================================================
def two_way_within(df, cols):
    out = df.copy()
    means_i = out.groupby('cod_dane')[cols].transform('mean')
    means_t = out.groupby('year')[cols].transform('mean')
    means_g = out[cols].mean()
    for c in cols:
        out[c] = out[c] - means_i[c] - means_t[c] + means_g[c]
    return out

def panel_spatial_ml(y, X, W, N, T, is_sdm=False, WX=None):
    NT = N * T
    Z = np.hstack([X, WX]) if is_sdm else X.copy()

    def nll(theta):
        rho = theta[0]
        if abs(rho) >= 0.99: return 1e10
        e = y.copy()
        for t in range(T):
            sl = slice(t*N, (t+1)*N)
            e[sl] = y[sl] - rho * (W @ y[sl])
        try:
            b = np.linalg.lstsq(Z, e, rcond=None)[0]
        except Exception:
            return 1e10
        resid = e - Z @ b
        s2 = np.dot(resid, resid) / NT
        if s2 <= 0: return 1e10
        sign, logdet = np.linalg.slogdet(np.eye(N) - rho * W)
        if sign <= 0: return 1e10
        return -(-0.5 * NT * (np.log(2*np.pi) + 1 + np.log(s2)) + T * logdet)

    best = None
    for r0 in np.linspace(-0.8, 0.8, 17):
        res = minimize(nll, x0=[r0], method='L-BFGS-B', bounds=[(-0.99, 0.99)])
        if best is None or res.fun < best.fun:
            best = res
    rho_hat = float(best.x[0])

    e = y.copy()
    for t in range(T):
        sl = slice(t*N, (t+1)*N)
        e[sl] = y[sl] - rho_hat * (W @ y[sl])
    b_hat = np.linalg.lstsq(Z, e, rcond=None)[0]
    ll = -best.fun

    def nll_full(th):
        rho, b = th[0], th[1:]
        e = y.copy()
        for t in range(T):
            sl = slice(t*N, (t+1)*N)
            e[sl] = y[sl] - rho * (W @ y[sl])
        resid = e - Z @ b
        s2 = np.dot(resid, resid) / NT
        if s2 <= 0 or abs(rho) >= 0.99: return 1e10
        sign, logdet = np.linalg.slogdet(np.eye(N) - rho * W)
        if sign <= 0: return 1e10
        return -(-0.5 * NT * (np.log(2*np.pi) + 1 + np.log(s2)) + T * logdet)

    th0 = np.hstack([rho_hat, b_hat])
    eps = 1e-5
    H = np.zeros((len(th0), len(th0)))
    for i in range(len(th0)):
        def f_i(x): return approx_fprime(x, nll_full, eps)[i]
        H[i, :] = approx_fprime(th0, f_i, eps)
    try:
        V = np.linalg.inv(H)
        if np.any(np.linalg.eigvalsh(V) < 0):
            V = np.linalg.pinv(H)
    except Exception:
        V = np.eye(len(th0)) * 0.01

    return {'rho': rho_hat, 'betas': b_hat, 'll': ll, 'V': V, 'is_sdm': is_sdm}

def lesage_pace_sim(model, W, X_vars, n_sim=600, seed=42):
    np.random.seed(seed)
    rho, b, V = model['rho'], model['betas'], 0.5*(model['V']+model['V'].T)
    K, is_sdm, Nloc = len(X_vars), model['is_sdm'], W.shape[0]
    th = np.hstack([rho, b])
    try:
        draws = np.random.multivariate_normal(th, V, size=n_sim)
    except Exception:
        draws = np.tile(th, (n_sim, 1)) + 1e-4*np.random.randn(n_sim, len(th))

    I = np.eye(Nloc)
    dir_s = np.zeros((n_sim, K))
    ind_s = np.zeros((n_sim, K))
    tot_s = np.zeros((n_sim, K))

    for s in range(n_sim):
        r = np.clip(draws[s, 0], -0.99, 0.99)
        beta = draws[s, 1:1+K]
        theta = draws[s, 1+K:1+2*K] if is_sdm else np.zeros(K)
        try:
            S = np.linalg.inv(I - r * W)
        except Exception:
            continue
        for k in range(K):
            M = S @ (beta[k]*I + theta[k]*W)
            d = np.mean(np.diag(M))
            t = np.mean(M.sum(axis=1))
            dir_s[s,k], tot_s[s,k], ind_s[s,k] = d, t, t-d

    out = {}
    for k, v in enumerate(X_vars):
        out[v] = {
            'direct':   (np.nanmean(dir_s[:,k]), np.nanstd(dir_s[:,k])),
            'indirect': (np.nanmean(ind_s[:,k]), np.nanstd(ind_s[:,k])),
            'total':    (np.nanmean(tot_s[:,k]), np.nanstd(tot_s[:,k])),
        }
    return out


# ============================================================
# CARGA Y ESTIMACIÓN (con caché: se ejecuta una sola vez)
# ============================================================
@st.cache_resource(show_spinner="Descargando datos y estimando modelos (1-3 min la primera vez)...")
def cargar_y_estimar():
    CSV_ID  = "1E8aY9LFLvWDsCkp_C3lgEvFPILlQVR7H"
    GPKG_ID = "1hhWjVQBpxawTOJ7ynA_heLke_215147y"

    gdown.download(f"https://drive.google.com/uc?id={CSV_ID}", "panel_narino.csv", quiet=True)
    gdown.download(f"https://drive.google.com/uc?id={GPKG_ID}", "municipios_narino.gpkg", quiet=True)

    panel = pd.read_csv("panel_narino.csv")
    gdf   = gpd.read_file("municipios_narino.gpkg")

    panel['cod_dane'] = panel['cod_dane'].astype(str).str.zfill(5)

    possible_code_cols = ['cod_dane', 'COD_DANE', 'CODIGO_DANE', 'MPIO_CCDGO', 'COD_MPIO', 'codigo', 'CODIGO']
    code_col = next((c for c in possible_code_cols if c in gdf.columns), None)
    gdf[code_col] = gdf[code_col].astype(str).str.zfill(5)
    gdf_mun = gdf[[code_col, 'geometry']].drop_duplicates(code_col).rename(columns={code_col: 'cod_dane'})


    # ============================================================
    # 2. OBJETOS BASE
    # ============================================================
    from libpysal.weights import Queen
    from esda.moran import Moran
    from linearmodels.panel import PanelOLS
    import statsmodels.api as sm

    gdf_w = gdf_mun.sort_values('cod_dane').reset_index(drop=True)
    ids = gdf_w['cod_dane'].tolist()
    years = sorted(panel['year'].unique())
    N, T = len(ids), len(years)

    w_queen = Queen.from_dataframe(gdf_w, ids=ids)
    w_queen.transform = 'r'
    W = w_queen.full()[0]

    avg = panel.groupby('cod_dane').agg({
        'tasa_homicidios': 'mean',
        'internet_fijo_x1000': 'mean',
        'pct_rural': 'mean',
        'ln_va_pc': 'mean',
        'tasa_hurtos': 'mean',
        'ln_ha_coca': 'mean',
        'municipio': 'first'
    }).reset_index()
    map_df = gdf_mun.merge(avg, on='cod_dane', how='left')

    # Modelo FE principal + especificaciones
    panel_est = panel.set_index(['cod_dane', 'year']).sort_index()
    X_vars = ['internet_fijo_x1000', 'ln_va_pc', 'tasa_hurtos', 'ln_ha_coca']

    specs_fe = {
        'Solo Internet': ['internet_fijo_x1000'],
        'Internet + Coca': ['internet_fijo_x1000', 'ln_ha_coca'],
        'Internet + VA + Hurtos': ['internet_fijo_x1000', 'ln_va_pc', 'tasa_hurtos'],
        'Modelo Completo': X_vars,
    }
    results_fe = {}
    for name, vars_x in specs_fe.items():
        X_s = sm.add_constant(panel_est[vars_x])
        results_fe[name] = PanelOLS(panel_est['tasa_homicidios'], X_s,
                                    entity_effects=True, time_effects=True).fit(
                                        cov_type='clustered', cluster_entity=True)
    res_fe = results_fe['Modelo Completo']

    # % de ceros en la variable dependiente (corrección del profesor)
    pct_ceros = (panel['tasa_homicidios'] == 0).mean() * 100


    panel_o = panel.copy()
    panel_o['cod_dane'] = panel_o['cod_dane'].astype(str).str.zfill(5)
    panel_o = (panel_o.set_index(['year','cod_dane'])
               .reindex(pd.MultiIndex.from_product([years, ids], names=['year','cod_dane']))
               .reset_index())

    panel_w = two_way_within(panel_o, ['tasa_homicidios'] + X_vars)
    WX_raw = np.vstack([W @ panel_o.loc[panel_o['year']==t, X_vars].values for t in years])
    panel_wx = panel_o[['year','cod_dane']].copy()
    for k,v in enumerate(X_vars):
        panel_wx[f'W_{v}'] = WX_raw[:,k]
    panel_wx = two_way_within(panel_wx, [f'W_{v}' for v in X_vars])

    y_star = panel_w['tasa_homicidios'].values.astype(float)
    X_star = panel_w[X_vars].values.astype(float)
    WX_star = panel_wx[[f'W_{v}' for v in X_vars]].values.astype(float)

    sar = panel_spatial_ml(y_star, X_star, W, N, T, is_sdm=False)
    sdm = panel_spatial_ml(y_star, X_star, W, N, T, is_sdm=True, WX=WX_star)
    eff_sdm = lesage_pace_sim(sdm, W, X_vars, n_sim=600)


    return dict(panel=panel, gdf_mun=gdf_mun, map_df=map_df, ids=ids, years=years,
                N=N, T=T, w_queen=w_queen, W=W, results_fe=results_fe, res_fe=res_fe,
                pct_ceros=pct_ceros, sar=sar, sdm=sdm, eff_sdm=eff_sdm, X_vars=X_vars)

_d = cargar_y_estimar()
panel, gdf_mun, map_df = _d['panel'], _d['gdf_mun'], _d['map_df']
ids, years, N, T = _d['ids'], _d['years'], _d['N'], _d['T']
w_queen, W = _d['w_queen'], _d['W']
results_fe, res_fe = _d['results_fe'], _d['res_fe']
pct_ceros = _d['pct_ceros']
sar, sdm, eff_sdm, X_vars = _d['sar'], _d['sdm'], _d['eff_sdm'], _d['X_vars']
from esda.moran import Moran

# ============================================================
# 3. FUNCIONES DE INTERFAZ (adaptadas a Streamlit)
# ============================================================
lista_municipios = sorted(panel['municipio'].dropna().unique().tolist())

def get_descriptivas():
    vars_desc = ['tasa_homicidios','internet_fijo_x1000','ln_va_pc','tasa_hurtos','ln_ha_coca','pct_rural']
    desc = panel[vars_desc].describe().T[['count','mean','std','min','max']].round(3)
    desc.columns = ['N','Media','Desv. Est.','Mínimo','Máximo']
    corr = panel[['tasa_homicidios','internet_fijo_x1000','ln_va_pc','tasa_hurtos','ln_ha_coca','pct_rural']].corr().round(3)
    extra = f"\n\n**Nota**: El {pct_ceros:.1f}% de las observaciones tiene tasa de homicidios = 0. Por eso se complementa el modelo lineal con PPML de efectos fijos."
    return desc, corr, extra

def mapa_homicidios():
    fig, ax = plt.subplots(figsize=(8,8))
    map_df.plot(column='tasa_homicidios', cmap='YlOrRd', scheme='quantiles', k=5,
                legend=True, legend_kwds={'title':'Tasa homicidios\n(promedio)','loc':'lower left'},
                edgecolor='white', linewidth=0.4, ax=ax)
    ax.set_title('Tasa promedio de homicidios – Nariño 2019-2023', fontsize=13, fontweight='bold')
    ax.set_axis_off()
    plt.tight_layout()
    return fig

def mapa_internet():
    fig, ax = plt.subplots(figsize=(8,8))
    map_df.plot(column='internet_fijo_x1000', cmap='Blues', scheme='quantiles', k=5,
                legend=True, legend_kwds={'title':'Internet fijo\nx 1000 hab.','loc':'lower left'},
                edgecolor='white', linewidth=0.4, ax=ax)
    ax.set_title('Penetración de internet fijo – Nariño (promedio 2019-2023)', fontsize=13, fontweight='bold')
    ax.set_axis_off()
    plt.tight_layout()
    return fig

def mapa_por_anio(variable, anio):
    try:
        if anio == "Promedio 2019-2023":
            d = map_df.copy()
            titulo = f"{variable} – promedio 2019-2023"
        else:
            d = panel[panel['year']==int(anio)].merge(gdf_mun[['cod_dane','geometry']], on='cod_dane', how='left')
            d = gpd.GeoDataFrame(d, geometry='geometry')
            titulo = f"{variable} – {anio}"

        if variable not in d.columns:
            raise ValueError(f"Variable '{variable}' no encontrada")
        d = d.dropna(subset=[variable,'geometry'])
        if len(d)==0 or d[variable].nunique()<2:
            fig, ax = plt.subplots(figsize=(8,8))
            ax.text(0.5,0.5,f"Sin variación suficiente\npara {variable} en {anio}",ha='center',va='center')
            ax.set_axis_off()
            return fig

        cmap = 'YlOrRd' if 'homicidio' in variable else 'Blues' if 'internet' in variable else 'Greens' if 'rural' in variable else 'Oranges'
        fig, ax = plt.subplots(figsize=(8,8))
        try:
            d.plot(column=variable, cmap=cmap, scheme='quantiles', k=5, legend=True,
                   legend_kwds={'loc':'lower left','title':variable}, edgecolor='white', linewidth=0.4, ax=ax)
        except Exception:
            d.plot(column=variable, cmap=cmap, legend=True, legend_kwds={'loc':'lower left'},
                   edgecolor='white', linewidth=0.4, ax=ax)
        ax.set_title(titulo, fontsize=13, fontweight='bold')
        ax.set_axis_off()
        plt.tight_layout()
        return fig
    except Exception as e:
        fig, ax = plt.subplots(figsize=(8,8))
        ax.text(0.5,0.5,f"Error:\n{str(e)[:100]}",ha='center',va='center',color='darkred')
        ax.set_axis_off()
        return fig

def serie_municipio(municipio, variable):
    d = panel[panel['municipio']==municipio].sort_values('year')
    if d.empty:
        fig = go.Figure()
        fig.add_annotation(text="Sin datos", x=0.5, y=0.5, showarrow=False)
        return fig
    fig = px.line(d, x='year', y=variable, markers=True, title=f"{variable} – {municipio}", template="plotly_white")
    fig.update_layout(height=400, hovermode="x unified")
    return fig

def calcular_moran():
    y_moran = map_df.set_index('cod_dane').loc[ids, 'tasa_homicidios'].values
    mi = Moran(y_moran, w_queen, permutations=999)
    return f"""
### Índice de Moran Global
- **I de Moran** = {mi.I:.4f}
- **p-valor** = {mi.p_sim:.4f}
- Vecinos promedio (Queen) = {w_queen.mean_neighbors:.2f}

{'✅ Existe autocorrelación espacial positiva significativa.' if mi.p_sim < 0.05 else 'No se rechaza aleatoriedad espacial.'}
"""

def mostrar_fe():
    coef = res_fe.params['internet_fijo_x1000']
    se = res_fe.std_errors['internet_fijo_x1000']
    p = res_fe.pvalues['internet_fijo_x1000']
    lo, hi = res_fe.conf_int().loc['internet_fijo_x1000']
    return f"""
### Modelo principal: Efectos fijos de municipio y año

Esta es la **especificación prioritaria** del estudio (según las correcciones metodológicas).

| Variable | Coeficiente | EE | p-valor |
|----------|-------------|-----|---------|
| **internet_fijo_x1000** | **{coef:.4f}** | {se:.4f} | {p:.4f} |
| ln_va_pc | {res_fe.params['ln_va_pc']:.4f} | {res_fe.std_errors['ln_va_pc']:.4f} | {res_fe.pvalues['ln_va_pc']:.4f} |
| tasa_hurtos | {res_fe.params['tasa_hurtos']:.4f} | {res_fe.std_errors['tasa_hurtos']:.4f} | {res_fe.pvalues['tasa_hurtos']:.4f} |
| ln_ha_coca | {res_fe.params['ln_ha_coca']:.4f} | {res_fe.std_errors['ln_ha_coca']:.4f} | {res_fe.pvalues['ln_ha_coca']:.4f} |

**IC 95%**: [{lo:.4f}, {hi:.4f}]
**R² within**: {res_fe.rsquared_within:.4f} | N = {int(res_fe.nobs)}

> **Nota metodológica**: Los efectos fijos de municipio y año controlan por factores invariantes en el tiempo y shocks comunes.
> No se interpreta como efecto causal estricto; se reconocen limitaciones de identificación.
"""

def mostrar_comparacion_fe():
    rows = []
    for name, res in results_fe.items():
        c = res.params.get('internet_fijo_x1000', np.nan)
        se = res.std_errors.get('internet_fijo_x1000', np.nan)
        p = res.pvalues.get('internet_fijo_x1000', np.nan)
        star = '***' if p<0.01 else '**' if p<0.05 else '*' if p<0.10 else ''
        rows.append({'Especificación':name, 'Coef. Internet':f"{c:.4f}{star}", 'EE':f"({se:.4f})", 'p-valor':f"{p:.4f}"})
    return pd.DataFrame(rows)

def mostrar_espacial_real():
    d_m, d_se = eff_sdm['internet_fijo_x1000']['direct']
    i_m, i_se = eff_sdm['internet_fijo_x1000']['indirect']
    t_m, t_se = eff_sdm['internet_fijo_x1000']['total']
    lr = 2*(sdm['ll']-sar['ll'])
    return f"""
### SAR y SDM (complemento espacial)

Se estiman después de la transformación *within* de dos vías (municipio + año).

| Modelo | ρ | Log-lik |
|--------|------|---------|
| SAR | {sar['rho']:.4f} | {sar['ll']:.2f} |
| SDM | {sdm['rho']:.4f} | {sdm['ll']:.2f} |

**LR test (SDM vs SAR)**: {lr:.3f}

#### Efectos de internet (LeSage-Pace – SDM)

| Efecto | Coef. | EE |
|--------|-------|-----|
| **Directo** | **{d_m:.4f}** | {d_se:.4f} |
| Indirecto | {i_m:.4f} | {i_se:.4f} |
| **Total** | **{t_m:.4f}** | {t_se:.4f} |

> Estos resultados son complementarios al modelo FE. El efecto promedio sigue siendo débil; la heterogeneidad territorial es clave para interpretarlo.
"""

# ============================================================
# 4. INTERFAZ STREAMLIT
# ============================================================


# Estilos CSS personalizados
st.markdown("""
<style>
    .hero {
        background: linear-gradient(135deg, #0f766e 0%, #0e7490 55%, #1e3a8a 100%);
        padding: 28px 32px;
        border-radius: 16px;
        color: white;
        margin-bottom: 20px;
        box-shadow: 0 10px 25px -5px rgba(15, 118, 110, 0.25);
    }
    .kpi-card {
        background: white;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 16px 18px;
        text-align: center;
        box-shadow: 0 1px 3px rgba(0,0,0,0.04);
    }
    .kpi-value {
        font-size: 1.55rem;
        font-weight: 700;
        color: #0f766e;
        margin: 4px 0;
    }
    .kpi-label {
        font-size: 0.82rem;
        color: #64748b;
    }
    div[data-testid="stMetric"] {
        background: white;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 12px 16px;
    }
</style>
""", unsafe_allow_html=True)

# Hero
st.markdown("""
<div class="hero">
    <h1 style="margin:0; font-size:1.85rem; font-weight:700;">Internet Fijo y Homicidios en Nariño</h1>
    <p style="margin:8px 0 0 0; opacity:0.95; font-size:1.05rem;">
        Evidencia municipal 2019-2023 · Efectos fijos · Heterogeneidad territorial · PPML
    </p>
    <p style="margin:10px 0 0 0; font-size:0.9rem; opacity:0.85;">
        64 municipios · Panel balanceado · N = 320 · Prioridad: FE municipio + año
    </p>
</div>
""", unsafe_allow_html=True)

# KPIs
d_m = eff_sdm['internet_fijo_x1000']['direct'][0]
t_m = eff_sdm['internet_fijo_x1000']['total'][0]
coef_fe = res_fe.params['internet_fijo_x1000']

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Coef. FE (principal)", f"{coef_fe:.4f}", help="Internet → Homicidios")
with col2:
    st.metric("Efecto directo SDM", f"{d_m:.4f}", help="Complemento espacial")
with col3:
    st.metric("Ceros en homicidios", f"{pct_ceros:.1f}%", help="Motivo de usar PPML")
with col4:
    st.metric("Municipios · Años", "64 × 5", help="N = 320")

# Tabs
tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8 = st.tabs([
    "🏠 Inicio", "🗺️ Mapas", "📍 Municipio", "📊 Datos",
    "📈 Modelo FE", "🌐 Espacial", "🛡️ Robustez", "🧩 Heterogeneidad"
])

with tab1:
    st.markdown(f"""
    ### Pregunta de investigación
    ¿Cuál es el efecto de la penetración de internet fijo sobre la tasa de homicidios
    a nivel municipal en Nariño (2019-2023), controlando por economía, seguridad y cultivos ilícitos,
    y considerando la dependencia espacial?

    ### Enfoque metodológico (después de las correcciones)
    - **Modelo principal**: efectos fijos de municipio y año (errores clusterizados).
    - **Limitación causal**: no se interpreta como identificación causal estricta.
    - **Ceros en la variable dependiente** ({pct_ceros:.1f}% de observaciones): se complementa con **PPML de efectos fijos**.
    - **Heterogeneidad**: se evalúan interacciones con ruralidad y presencia de coca para entender por qué el efecto promedio no es estadísticamente significativo.
    - Modelos espaciales (SAR/SDM) y ejercicios de rezagos se presentan como **complementos / anexos exploratorios**.

    ---
    **Autoras**: Jimena Buesaquillo · Angie Cabezas · María Fernanda González
    Seminario de Investigación Regional II
    """)

with tab2:
    st.subheader("Mapas principales")
    col_m1, col_m2 = st.columns(2)
    with col_m1:
        if st.button("🗺️ Generar Mapa de Homicidios", type="primary", use_container_width=True):
            fig = mapa_homicidios()
            st.pyplot(fig)
            plt.close(fig)
    with col_m2:
        if st.button("🌐 Generar Mapa de Internet", type="primary", use_container_width=True):
            fig = mapa_internet()
            st.pyplot(fig)
            plt.close(fig)

    st.markdown("---")
    st.subheader("Explorar por año")
    col_v, col_a = st.columns(2)
    with col_v:
        var_anio = st.selectbox(
            "Variable",
            ['tasa_homicidios','internet_fijo_x1000','pct_rural','tasa_hurtos'],
            index=0
        )
    with col_a:
        anio_sel = st.selectbox(
            "Año",
            ["Promedio 2019-2023"] + [str(y) for y in years],
            index=0
        )
    if st.button("Generar mapa por año", type="secondary", use_container_width=True):
        fig = mapa_por_anio(var_anio, anio_sel)
        st.pyplot(fig)
        plt.close(fig)

with tab3:
    st.subheader("Evolución por municipio")
    col_mun, col_var = st.columns(2)
    with col_mun:
        mun_sel = st.selectbox("Municipio", lista_municipios, index=0)
    with col_var:
        var_sel = st.selectbox(
            "Variable",
            ['tasa_homicidios','internet_fijo_x1000','tasa_hurtos','ln_va_pc','ln_ha_coca'],
            index=0
        )
    if st.button("Ver evolución", type="primary", use_container_width=True):
        fig = serie_municipio(mun_sel, var_sel)
        st.plotly_chart(fig, use_container_width=True)

with tab4:
    st.subheader("Descriptivas y correlaciones")
    if st.button("Calcular descriptivas y correlaciones", type="primary", use_container_width=True):
        desc, corr, extra = get_descriptivas()
        st.markdown("#### Estadísticas descriptivas")
        st.dataframe(desc, use_container_width=True)
        st.markdown(extra)
        st.markdown("#### Matriz de correlaciones")
        st.dataframe(corr, use_container_width=True)

with tab5:
    st.subheader("Modelo de efectos fijos")
    if st.button("Resultado principal (FE municipio + año)", type="primary", use_container_width=True):
        st.markdown(mostrar_fe())

    st.markdown("---")
    st.subheader("Comparación de especificaciones anidadas")
    if st.button("Ver especificaciones", type="secondary", use_container_width=True):
        df_comp = mostrar_comparacion_fe()
        st.dataframe(df_comp, use_container_width=True, hide_index=True)

with tab6:
    st.markdown(mostrar_espacial_real())
    st.markdown("---")
    if st.button("Calcular Moran Global", type="secondary", use_container_width=True):
        st.markdown(calcular_moran())

with tab7:
    st.markdown(f"""
    ### Estrategia de robustez (alineada con las correcciones)

    **1. Tratamiento de ceros ({pct_ceros:.1f}% de observaciones)**
    - Modelo lineal de FE + **PPML con efectos fijos** (y control de log población).
    - La winsorización se usa solo como chequeo adicional, **no sustituye** el PPML.

    **2. Especificaciones FE de robustez** (sin pretender identificación causal):
    - FE completo (principal)
    - Sin el outlier de Belén
    - Tasa de homicidios winsorizada
    - Internet rezagado (t-1) como regresor (no como instrumento)
    - Logaritmo de internet

    **3. IV y Anderson-Hsiao**
    Se presentan únicamente como **anexo exploratorio**.
    No se justifica la exogeneidad del rezago como instrumento, por lo que **no se interpretan como evidencia causal**.

    El coeficiente de internet tiende a mantenerse negativo, pero la significancia es sensible a la especificación y al tratamiento de los ceros.
    """)

with tab8:
    st.markdown("""
    ### ¿Por qué el efecto promedio no es estadísticamente significativo?

    El modelo general (FE de dos vías) no encuentra un efecto robusto y significativo de la penetración de internet.
    Por eso se profundiza en **heterogeneidad territorial**:

    #### Dimensiones exploradas
    - **Alta vs baja ruralidad**
    - **Municipios con y sin presencia de coca**
    - **Interacciones continuas**:
      - internet × porcentaje de ruralidad (centrado)
      - internet × ln(ha de coca) (centrado)
      - ambas interacciones de forma conjunta
    - Efectos marginales en distintos percentiles de ruralidad y de intensidad de coca
    - Versión **PPML** de las mismas interacciones

    #### Lectura principal
    La relación entre conectividad e homicidios **no es homogénea**.
    En contextos de mayor ruralidad y/o mayor presencia de cultivos ilícitos el efecto puede diferir,
    lo que ayuda a explicar la falta de significancia en el modelo promedio.

    > Esta sección responde directamente a la observación del profesor sobre la necesidad de
    > evaluar interacciones para entender por qué la conectividad no muestra un efecto claro en el modelo general.
    """)

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align:center; padding:16px; color:#64748b; font-size:0.85rem;">
    Investigación: Internet fijo y homicidios en Nariño (2019-2023)<br>
    Jimena Buesaquillo · Angie Cabezas · María Fernanda González<br>
    <span style="font-size:0.78rem;">Versión alineada con las correcciones metodológicas del profesor</span>
</div>
""", unsafe_allow_html=True)