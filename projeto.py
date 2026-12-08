# painel do nível do rio negro em manaus (dados da ana, 2026)

import base64
from pathlib import Path

import numpy as np
import pandas as pd

PASTA_IMAGENS = Path(__file__).parent / "imagens"
ARQUIVO_DADOS = Path(__file__).parent / "dados" / "rio_negro_manaus_2026.csv"
# último dia de dados usados
DATA_FINAL = pd.Timestamp("2026-11-17 23:59:59")
ESTACAO = "ANA 14990000 - Rio Negro em Manaus"

TRIMESTRES = {1: "1º trimestre (jan–mar)", 2: "2º trimestre (abr–jun)",
              3: "3º trimestre (jul–set)", 4: "4º trimestre (out–dez)"}
PREVISAO = "Previsão (até 31/12)"
TEMPO_REAL = "Tempo real (ANA)"
ASSISTENTE = "pergunte sobre o nivel do rio"

# registros do porto de manaus (só para comparação)
REGISTROS_PORTO = [
    ("2026-01-01", 22.03), ("2026-01-31", 22.77),
    ("2026-06-01", 27.95), ("2026-06-21", 28.51), ("2026-06-28", 28.51),
    ("2026-10-01", 18.73), ("2026-10-27", 16.59),
]


# gráficos sem zoom: a navegação pelo ano é feita pela barra abaixo do gráfico
CONFIG_GRAFICO = {"scrollZoom": False, "doubleClick": False, "displayModeBar": False,
                  "modeBarButtonsToRemove": ["zoom2d", "pan2d", "zoomIn2d", "zoomOut2d",
                                             "select2d", "lasso2d", "autoScale2d",
                                             "resetScale2d"]}


# trava os eixos (sem zoom nem arraste); janela é o trecho de datas mostrado
def travar_eixos(fig, janela=None):
    fig.update_layout(dragmode=False)
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    if janela is not None:
        fig.update_xaxes(range=list(janela))
    return fig


# converte cm em texto em metros
def metros(cm: float, sinal: bool = False) -> str:
    texto = f"{cm / 100:+.2f}" if sinal else f"{cm / 100:.2f}"
    return texto.replace(".", ",") + " m"


# lê o csv da ana até a DATA_FINAL
def carregar_leituras() -> pd.DataFrame:
    df = pd.read_csv(ARQUIVO_DADOS, parse_dates=["data_hora"])
    df = df[df["data_hora"] <= DATA_FINAL].reset_index(drop=True)
    df["trimestre"] = df["data_hora"].dt.quarter
    return df


# marca leituras suspeitas (mediana móvel + mad)
def detectar_suspeitas(df: pd.DataFrame, w: int = 13, k: float = 5.0) -> pd.DataFrame:
    df = df.copy()
    janela = df["nivel_cm"].rolling(w, center=True, min_periods=3)
    df["mediana_movel"] = janela.median()
    df["mad"] = janela.apply(lambda v: np.median(np.abs(v - np.median(v))), raw=True)
    df["limite"] = k * df["mad"].clip(lower=0.5)
    df["desvio"] = (df["nivel_cm"] - df["mediana_movel"]).abs()
    df["suspeita"] = df["desvio"] > df["limite"]
    return df


# média de cada dia sem as leituras suspeitas
def niveis_diarios(df: pd.DataFrame) -> pd.Series:
    validas = df[~df["suspeita"]]
    diario = validas.groupby(validas["data_hora"].dt.normalize())["nivel_cm"].mean()
    return diario.asfreq("D").interpolate()


# resumo de cada trimestre
def resumo_trimestres(diario: pd.Series, df: pd.DataFrame) -> pd.DataFrame:
    linhas = []
    for t, s in diario.groupby(diario.index.quarter):
        fim_trimestre = pd.Timestamp(year=s.index[0].year, month=3 * t, day=1) + pd.offsets.MonthEnd()
        linhas.append({
            "trimestre": t,
            "data_ini": s.index[0], "data_fim": s.index[-1],
            "parcial": s.index[-1] < fim_trimestre,
            "inicio": s.iloc[0], "fim": s.iloc[-1],
            "maximo": s.max(), "data_max": s.idxmax(),
            "minimo": s.min(), "data_min": s.idxmin(),
            "variacao": s.iloc[-1] - s.iloc[0],
            "por_dia": (s.iloc[-1] - s.iloc[0]) / max(len(s) - 1, 1),
            "suspeitas": int(df.loc[df["trimestre"] == t, "suspeita"].sum()),
        })
    return pd.DataFrame(linhas).set_index("trimestre")


# previsão com regressão linear sobre os últimos 7 dias
def prever_nivel(serie: pd.Series, passos: int, lags: int = 7) -> np.ndarray:
    from sklearn.linear_model import LinearRegression

    x = serie.to_numpy()
    X = np.column_stack([x[i : len(x) - lags + i] for i in range(lags)])
    y = x[lags:]
    modelo = LinearRegression().fit(X, y)

    historico = list(x[-lags:])
    previsoes = []
    for _ in range(passos):
        p = modelo.predict(np.array(historico[-lags:]).reshape(1, -1))[0]
        previsoes.append(p)
        historico.append(p)
    return np.array(previsoes)


# erro médio da previsão escondendo os últimos dias
def erro_da_previsao(serie: pd.Series, passos: int) -> float:
    previsto = prever_nivel(serie.iloc[:-passos], passos)
    real = serie.iloc[-passos:].to_numpy()
    return float(np.mean(np.abs(previsto - real)))


# cores do tema (identidade: floresta amazônica e as águas escuras do rio negro)
VERDE_FLORESTA = "#173F31"
VERDE_FOLHA = "#1E6B4F"
VERDE_CLARO = "#8CC7A8"
AGUA_RIO = "#2A8C82"
TERRA = "#A68A64"
URUCUM = "#D9622B"

# tokens de interface usados no css e nos gráficos
TINTA = "#14231D"
TEXTO_SUAVE = "#5E6E66"
BORDA = "#E2E8E3"
GRADE = "#EEF2EE"
FONTE = "Inter, -apple-system, 'Segoe UI', Roboto, sans-serif"

# visual padrão dos gráficos plotly
ESTILO_GRAFICO = dict(
    plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF",
    font=dict(family=FONTE, color=TEXTO_SUAVE, size=12),
    title_font=dict(family=FONTE, color=TINTA, size=15),
    hoverlabel=dict(bgcolor="#FFFFFF", bordercolor=BORDA, font=dict(family=FONTE, color=TINTA)),
)


# ícone svg (traço) para usar como máscara no css
def icone(caminho: str) -> str:
    from urllib.parse import quote

    svg = ("<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' "
           "stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'>"
           f"{caminho}</svg>")
    return f'url("data:image/svg+xml;utf8,{quote(svg)}")'


ICONE_ANO = icone("<rect x='3' y='4.5' width='18' height='16.5' rx='2.5'/><path d='M16 3v3M8 3v3M3 10h18'/>")
ICONE_TRI = icone("<circle cx='12' cy='12' r='9'/><path d='M12 3v9h9'/>")
ICONE_PREV = icone("<path d='M3 17l6-6 4 4 8-8'/><path d='M15 7h6v6'/>")
ICONE_CHAT = icone("<path d='M21 11.5a8.4 8.4 0 0 1-12.3 7.4L3 21l2.1-5.6A8.5 8.5 0 1 1 21 11.5z'/>")
ICONE_VOLTAR = icone("<path d='M19 12H5M11 18l-6-6 6-6'/>")
ICONE_AO_VIVO = icone("<path d='M3 12h4l3-8 4 16 3-8h4'/>")

# css do tema
CSS_AMAZONICO = f"""
<style>
:root {{
    --tinta: {TINTA}; --suave: {TEXTO_SUAVE}; --borda: {BORDA};
    --verde: {VERDE_FOLHA}; --verde-escuro: {VERDE_FLORESTA}; --verde-claro: {VERDE_CLARO};
    --agua: {AGUA_RIO}; --urucum: {URUCUM};
    --sombra: 0 1px 2px rgba(16, 40, 30, .05), 0 1px 3px rgba(16, 40, 30, .04);
    --sombra-alta: 0 10px 28px -12px rgba(16, 40, 30, .22), 0 2px 6px rgba(16, 40, 30, .06);
    --suave-anim: cubic-bezier(.2, .7, .2, 1);
}}

/* ---------- área principal ---------- */
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stMainBlockContainer"] {{
    max-width: 1320px;
    padding: 3.25rem 2.5rem 4rem !important;
}}
[data-testid="stHeaderActionElements"] {{ display: none !important; }}

/* título principal vira um cabeçalho com a foto da floresta (ver css_fundo) */
[data-testid="stMainBlockContainer"] h1 {{
    color: #FFFFFF !important;
    font-size: clamp(1.6rem, 1.1rem + 1.6vw, 2.35rem);
    font-weight: 800;
    letter-spacing: -.012em;
    word-spacing: .06em;
    margin-bottom: .6rem;
    line-height: 1.15;
    padding: 2.4rem 2.25rem 2.2rem;
    border-radius: 20px;
    background-color: {VERDE_FLORESTA};
    background-image: var(--foto-hero, none);
    background-size: cover;
    background-position: center 45%;
    box-shadow: var(--sombra-alta);
    animation: surgir .5s var(--suave-anim) both;
}}
/* quando há a faixa da estação, ela fica por cima do cabeçalho, como etiqueta */
[data-testid="stElementContainer"]:has(.faixa-estacao) {{
    position: relative; z-index: 2;
    margin-bottom: -3.4rem;
    padding: 1.4rem 0 0 2.25rem;
}}
[data-testid="stElementContainer"]:has(.faixa-estacao) + [data-testid="stElementContainer"] h1 {{
    padding-top: 4.4rem;
}}
.faixa-estacao {{
    display: inline-flex; align-items: center; gap: .55rem;
    color: #E8F5EE;
    font-size: .78rem; font-weight: 600; letter-spacing: .04em; text-transform: uppercase;
    padding: .38rem .8rem .38rem .7rem;
    border-radius: 999px;
    background: rgba(255, 255, 255, .12);
    border: 1px solid rgba(255, 255, 255, .22);
    backdrop-filter: blur(6px);
    animation: surgir .5s var(--suave-anim) both;
}}
.faixa-estacao::before {{
    content: ""; width: .5rem; height: .5rem; border-radius: 50%;
    background: #7FD1AE; box-shadow: 0 0 0 0 rgba(127, 209, 174, .7);
    animation: pulsar 2.4s ease-out infinite;
}}

/* subtítulos de seção */
[data-testid="stMainBlockContainer"] h2,
[data-testid="stMainBlockContainer"] h3 {{
    color: var(--tinta) !important;
    font-size: 1.15rem !important;
    font-weight: 700;
    letter-spacing: 0;
    word-spacing: .05em;
    display: flex; align-items: center; gap: .6rem;
    padding: 1.4rem 0 .15rem;
}}
[data-testid="stMainBlockContainer"] h2::before,
[data-testid="stMainBlockContainer"] h3::before {{
    content: ""; flex: 0 0 4px; height: 1.05em; border-radius: 4px;
    background: linear-gradient(180deg, var(--verde-claro), var(--verde));
}}
[data-testid="stCaptionContainer"] {{ color: var(--suave) !important; font-size: .82rem; line-height: 1.5; }}

/* ---------- cartões de indicadores ---------- */
[data-testid="stMetric"] {{
    position: relative;
    min-height: 7.4rem;
    background: #FFFFFF;
    border: 1px solid var(--borda);
    border-radius: 16px;
    padding: 1rem 1.1rem .95rem;
    box-shadow: var(--sombra);
    overflow: hidden;
    transition: transform .25s var(--suave-anim), box-shadow .25s var(--suave-anim),
                border-color .25s;
    animation: surgir .5s var(--suave-anim) both;
}}
[data-testid="stMetric"]::before {{
    content: ""; position: absolute; inset: 0 0 auto 0; height: 3px;
    background: var(--cor-cartao, var(--verde));
    opacity: .9;
}}
[data-testid="stMetric"]:hover {{
    transform: translateY(-2px);
    box-shadow: var(--sombra-alta);
    border-color: #CFDAD2;
}}
[data-testid="stMetricLabel"] p {{
    color: var(--suave) !important;
    font-size: .8rem !important; font-weight: 500; letter-spacing: .01em;
}}
[data-testid="stMetricValue"] {{
    color: var(--tinta) !important;
    font-size: 1.7rem !important; font-weight: 700;
    letter-spacing: -.03em;
    font-variant-numeric: tabular-nums;
}}
[data-testid="stMetricDelta"] {{
    display: inline-flex !important; width: auto !important;
    font-size: .76rem; font-weight: 600;
    padding: .12rem .5rem; border-radius: 999px;
    background: #F1F4F1; color: var(--suave) !important;
}}
[data-testid="stMetricDelta"] svg {{ width: .85rem; height: .85rem; }}
/* cores por cartão: suspeitas em urucum, previsão em azul-rio */
[data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"]:nth-child(6) [data-testid="stMetric"])
    > [data-testid="stColumn"]:nth-child(5) {{ --cor-cartao: var(--urucum); }}
[data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"]:nth-child(6) [data-testid="stMetric"])
    > [data-testid="stColumn"]:nth-child(6) {{ --cor-cartao: var(--agua); }}
[data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"]:nth-child(6) [data-testid="stMetric"])
    > [data-testid="stColumn"]:nth-child(-n+4) {{ --cor-cartao: var(--verde); }}

/* ---------- gráficos e tabelas em cartões ---------- */
[data-testid="stPlotlyChart"], .stIFrame {{
    background: #FFFFFF;
    border: 1px solid var(--borda) !important;
    border-radius: 16px;
    box-shadow: var(--sombra);
    overflow: hidden;
}}
[data-testid="stPlotlyChart"] {{ padding: .5rem .5rem .25rem; }}
[data-testid="stDataFrame"] {{
    border-radius: 14px; overflow: hidden;
    box-shadow: var(--sombra);
}}
[data-testid="stAlertContainer"] {{ border-radius: 14px; }}

/* ---------- botões ---------- */
.stButton > button, .stDownloadButton > button {{
    background: #FFFFFF;
    color: var(--tinta);
    border: 1px solid var(--borda);
    font-weight: 500;
    box-shadow: var(--sombra);
    transition: background .2s, border-color .2s, color .2s, transform .2s var(--suave-anim),
                box-shadow .2s;
}}
.stButton > button:hover, .stDownloadButton > button:hover {{
    background: #F2F8F4;
    border-color: var(--verde);
    color: var(--verde);
    transform: translateY(-1px);
    box-shadow: var(--sombra-alta);
}}
.stButton > button:active {{ transform: translateY(0); }}
.stButton > button:focus-visible {{ outline: 2px solid var(--verde-claro); outline-offset: 2px; }}

/* ---------- barra lateral ---------- */
[data-testid="stSidebar"] {{
    background:
        radial-gradient(120% 60% at 0% 0%, rgba(42, 140, 130, .16), transparent 60%),
        #0E241D;
    border-right: 1px solid #1B3A30;
}}
[data-testid="stSidebarHeader"] {{
    position: absolute; top: 0; right: 0; z-index: 10;
    height: auto; padding: .25rem;
}}
[data-testid="stSidebarUserContent"] {{ padding: 1.1rem .95rem 2rem; }}
[data-testid="stSidebar"] [data-testid="stImage"] {{ margin: .25rem auto .5rem; }}
[data-testid="stSidebar"] [data-testid="stImage"] img {{
    width: 82% !important; display: block; margin: 0 auto;
    filter: drop-shadow(0 6px 14px rgba(0, 0, 0, .35));
}}
/* títulos da barra viram rótulos de seção */
[data-testid="stSidebar"] h2 {{
    color: #8FB5A4 !important;
    font-family: {FONTE} !important;
    font-size: .7rem !important; font-weight: 600 !important;
    letter-spacing: .12em; text-transform: uppercase;
    padding: 1.1rem 0 .35rem !important;
    border-top: 1px solid #1E4034;
}}
[data-testid="stSidebar"] [data-testid="stElementContainer"]:has(h2):first-of-type h2,
[data-testid="stSidebar"] [data-testid="stImage"] + * h2 {{ border-top: 0; }}
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {{
    color: #B9CEC4 !important; font-size: .82rem;
}}
[data-testid="stSidebar"] [data-testid="stSliderThumbValue"] {{
    color: #E6F2EC !important; font-weight: 600; font-variant-numeric: tabular-nums;
}}
[data-testid="stSidebar"] [data-testid="stSliderTickBarMin"],
[data-testid="stSidebar"] [data-testid="stSliderTickBarMax"] {{ color: #6F8E80 !important; }}

/* opções de período viram itens de menu com ícone */
[data-testid="stSidebar"] [role="radiogroup"] {{ gap: .2rem; width: 100%; }}
[data-testid="stSidebar"] [role="radiogroup"] > div {{ width: 100%; }}
[data-testid="stSidebar"] [data-testid="stRadioOption"] {{
    width: 100%;
    display: flex; align-items: center; gap: .7rem;
    padding: .55rem .75rem; margin: 0;
    border-radius: 10px;
    border: 1px solid transparent;
    cursor: pointer;
    transition: background .2s, border-color .2s, color .2s;
}}
[data-testid="stSidebar"] [data-testid="stRadioOption"] > div {{ gap: 0; }}
[data-testid="stSidebar"] [data-testid="stRadioOption"] > div > div:first-child {{ display: none; }}
[data-testid="stSidebar"] [data-testid="stRadioOption"]::before {{
    content: ""; flex: 0 0 18px; height: 18px;
    background: #7E9E90;
    -webkit-mask: var(--icone) center / contain no-repeat;
    mask: var(--icone) center / contain no-repeat;
    transition: background .2s;
}}
[data-testid="stSidebar"] [role="radiogroup"] > div:nth-child(1) {{ --icone: {ICONE_ANO}; }}
[data-testid="stSidebar"] [role="radiogroup"] > div:nth-child(2) {{ --icone: {ICONE_AO_VIVO}; }}
[data-testid="stSidebar"] [role="radiogroup"] > div:nth-child(n+3) {{ --icone: {ICONE_TRI}; }}
[data-testid="stSidebar"] [role="radiogroup"] > div:nth-child(7) {{ --icone: {ICONE_PREV}; }}
[data-testid="stSidebar"] [data-testid="stRadioOption"] p {{
    color: #C6D8CF !important; font-size: .88rem; font-weight: 500; white-space: nowrap;
}}
[data-testid="stSidebar"] [data-testid="stRadioOption"]:hover {{ background: rgba(255, 255, 255, .05); }}
[data-testid="stSidebar"] [data-testid="stRadioOption"]:hover p {{ color: #FFFFFF !important; }}
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] {{
    background: rgba(127, 209, 174, .13);
    border-color: rgba(127, 209, 174, .28);
}}
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] p {{
    color: #FFFFFF !important; font-weight: 600;
}}
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"]::before {{
    background: #7FD1AE;
}}

/* botão do assistente: cartão de destaque na barra lateral */
.st-key-caixa_assistente {{ margin: .9rem 0 .2rem; }}
.st-key-botao_assistente button {{
    position: relative;
    justify-content: flex-start !important;
    gap: .65rem;
    min-height: 3rem;
    padding: .7rem .9rem !important;
    border-radius: 12px !important;
    color: #0E241D !important;
    font-weight: 600 !important;
    background: linear-gradient(135deg, #9BE0C2 0%, #6CC3A0 100%) !important;
    border: 0 !important;
    box-shadow: 0 8px 20px -10px rgba(108, 195, 160, .9) !important;
}}
.st-key-botao_assistente button p {{ color: #0E241D !important; font-weight: 600; }}
.st-key-botao_assistente button::before {{
    content: ""; flex: 0 0 18px; height: 18px; background: #0E241D;
    -webkit-mask: {ICONE_CHAT} center / contain no-repeat;
    mask: {ICONE_CHAT} center / contain no-repeat;
}}
body:has([data-testid="stChatInput"]) .st-key-botao_assistente button::before {{
    -webkit-mask-image: {ICONE_VOLTAR}; mask-image: {ICONE_VOLTAR};
}}
.st-key-botao_assistente button:hover {{
    transform: translateY(-1px);
    filter: brightness(1.04);
    box-shadow: 0 12px 26px -10px rgba(108, 195, 160, 1) !important;
}}

/* botão de atualizar da tela de tempo real */
.st-key-atualizar_ana button {{
    background: transparent !important; color: #DCE8E1 !important;
    border: 1px solid #2C5446 !important; box-shadow: none !important;
}}
.st-key-atualizar_ana button p {{ color: #DCE8E1 !important; }}
.st-key-atualizar_ana button:hover {{ background: rgba(255, 255, 255, .06) !important; border-color: #7FD1AE !important; }}

/* ---------- animações ---------- */
@keyframes surgir {{
    from {{ opacity: 0; transform: translateY(6px); }}
    to {{ opacity: 1; transform: none; }}
}}
@keyframes pulsar {{
    0% {{ box-shadow: 0 0 0 0 rgba(127, 209, 174, .7); }}
    70% {{ box-shadow: 0 0 0 .5rem rgba(127, 209, 174, 0); }}
    100% {{ box-shadow: 0 0 0 0 rgba(127, 209, 174, 0); }}
}}
@media (prefers-reduced-motion: reduce) {{
    *, *::before {{ animation: none !important; transition: none !important; }}
}}

/* ---------- responsividade ---------- */
/* os seis cartões quebram em 3 por linha em telas médias e 2 por linha no celular */
@media (max-width: 1180px) {{
    [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"]:nth-child(6) [data-testid="stMetric"]) {{
        flex-wrap: wrap !important; row-gap: 1rem;
    }}
    [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"]:nth-child(6) [data-testid="stMetric"])
        > [data-testid="stColumn"] {{
        flex: 1 1 calc(33.333% - 1rem) !important; min-width: calc(33.333% - 1rem) !important;
    }}
}}
@media (max-width: 640px) {{
    [data-testid="stMainBlockContainer"] {{ padding: 3rem 1rem 3rem !important; }}
    [data-testid="stMainBlockContainer"] h1 {{ padding: 1.8rem 1.25rem 1.6rem; border-radius: 16px; }}
    [data-testid="stElementContainer"]:has(.faixa-estacao) {{ padding-left: 1.25rem; }}
    [data-testid="stElementContainer"]:has(.faixa-estacao) + [data-testid="stElementContainer"] h1 {{
        padding-top: 4rem;
    }}
    .faixa-estacao {{ font-size: .68rem; }}
    [data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) {{
        flex-direction: row !important; flex-wrap: wrap !important; row-gap: .75rem; column-gap: .75rem;
    }}
    [data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) > [data-testid="stColumn"],
    [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"]:nth-child(6) [data-testid="stMetric"])
        > [data-testid="stColumn"] {{
        flex: 1 1 calc(50% - .75rem) !important; min-width: calc(50% - .75rem) !important;
        width: auto !important;
    }}
    [data-testid="stMetric"] {{ padding: .85rem .9rem .8rem; min-height: 6.6rem; }}
    [data-testid="stMetricValue"] {{ font-size: 1.35rem !important; }}
}}
</style>
"""


# procura a imagem na pasta imagens
def encontrar_imagem(nome: str) -> Path | None:
    for ext in (".png", ".jpg", ".jpeg", ".webp"):
        caminho = PASTA_IMAGENS / f"{nome}{ext}"
        if caminho.exists():
            return caminho
    return None


# recorta a logo e arredonda os cantos
def recortar_logo(caminho: Path):
    from PIL import Image, ImageDraw

    img = Image.open(caminho).convert("RGBA")
    rgb = np.asarray(img.convert("RGB")).astype(int)
    saturacao = rgb.max(axis=2) - rgb.min(axis=2)
    linhas, colunas = np.where(saturacao > 60)
    if linhas.size == 0:
        return img
    img = img.crop((colunas.min(), linhas.min(), colunas.max() + 1, linhas.max() + 1))

    mascara = Image.new("L", img.size, 0)
    raio = max(4, img.size[1] // 16)
    ImageDraw.Draw(mascara).rounded_rectangle((0, 0, *img.size), radius=raio, fill=255)
    img.putalpha(mascara)
    return img


# css da foto de fundo: a foto da floresta fica no cabeçalho do painel
def css_fundo(caminho: Path | None) -> str:
    if caminho is None:
        return ""
    mime = "jpeg" if caminho.suffix.lower() in (".jpg", ".jpeg") else caminho.suffix[1:].lower()
    dados = base64.b64encode(caminho.read_bytes()).decode()
    return f"""
<style>
:root {{
    --foto-hero:
        linear-gradient(100deg, rgba(9, 30, 23, .94) 0%, rgba(9, 30, 23, .80) 40%,
                        rgba(9, 30, 23, .35) 100%),
        url("data:image/{mime};base64,{dados}");
}}
</style>
"""


# monta o painel
def main() -> None:
    import plotly.graph_objects as go
    import streamlit as st

    st.set_page_config(page_title="Nível do Rio Negro - Manaus", page_icon="🌿", layout="wide")
    st.markdown(CSS_AMAZONICO, unsafe_allow_html=True)
    st.markdown(css_fundo(encontrar_imagem("fundo_amazonia")), unsafe_allow_html=True)

    # logo
    logo = encontrar_imagem("logo_fametro")
    if logo is not None:
        st.sidebar.image(recortar_logo(logo), width="stretch")

    st.sidebar.header("Período")
    opcoes = ["Ano inteiro", TEMPO_REAL] + list(TRIMESTRES.values()) + [PREVISAO]
    if "assistente_aberto" not in st.session_state:
        st.session_state.assistente_aberto = False

    def fechar_assistente():
        st.session_state.assistente_aberto = False

    def abrir_assistente():
        st.session_state.assistente_aberto = True

    escolha = st.sidebar.radio("Mostrar", opcoes, index=0, on_change=fechar_assistente)

    # caixa separada do assistente
    caixa = st.sidebar.container(key="caixa_assistente")
    if st.session_state.assistente_aberto:
        caixa.button("Voltar aos gráficos", key="botao_assistente",
                     on_click=fechar_assistente, width="stretch")
        from assistente import mostrar_assistente
        mostrar_assistente()
        return
    caixa.button(ASSISTENTE, key="botao_assistente", on_click=abrir_assistente, width="stretch")
    if escolha == TEMPO_REAL:
        from ana_ao_vivo import mostrar_tempo_real
        mostrar_tempo_real()
        return
    if escolha == PREVISAO:
        from projecao_nivel_rio import mostrar_previsao
        mostrar_previsao()
        return
    st.sidebar.header("Parâmetros do filtro")
    w = st.sidebar.slider("Janela da mediana móvel (w, leituras)", 5, 31, 13, 2)
    k = st.sidebar.slider("Multiplicador do MAD (k)", 2.0, 10.0, 5.0, 0.5)
    st.sidebar.header("Previsão")
    dias_prev = st.sidebar.slider("Horizonte da previsão (dias)", 1, 15, 7)

    @st.cache_data
    def processar(w: int, k: float) -> pd.DataFrame:
        return detectar_suspeitas(carregar_leituras(), w, k)

    df = processar(w, k)
    diario = niveis_diarios(df)
    resumo = resumo_trimestres(diario, df)
    inicio_dados, fim_dados = df["data_hora"].iloc[0], df["data_hora"].iloc[-1]

    st.markdown(f'<div class="faixa-estacao">{ESTACAO}</div>', unsafe_allow_html=True)
    st.title("Monitoramento do nível do rio")

    # nível oficial agora (ana ao vivo), comparado ao último dado do painel
    from ana_ao_vivo import ultima_leitura

    @st.cache_data(ttl=900, show_spinner="Consultando a ANA...")
    def ana_agora():
        return ultima_leitura()

    agora = ana_agora()
    a1, a2, a3 = st.columns(3)
    if agora is None:
        a1.metric("Nível oficial agora (ANA)", "sem resposta")
        st.caption("A ANA não respondeu. Nova tentativa em 15 minutos.")
    else:
        hora_manaus = agora["data_hora"] - pd.Timedelta(hours=1)
        a1.metric(f"Nível oficial agora (ANA, {hora_manaus:%d/%m %H:%M})", metros(agora["nivel_cm"]))
        ultimo_painel = df["nivel_cm"].iloc[-1]
        a2.metric(f"Último dado do painel ({fim_dados:%d/%m %H:%M})", metros(ultimo_painel))
        a3.metric("Diferença", metros(agora["nivel_cm"] - ultimo_painel, sinal=True),
                  delta_color="off")
        st.caption(f"Leitura de telemetria da estação {ESTACAO}, sem consistência oficial. "
                   f"Atraso de {agora['atraso_min']} min; {agora['leituras_24h']} leituras nas "
                   "últimas 24 h. Horário de Manaus. Atualiza a cada 15 minutos.")

    # período escolhido
    trimestre = next((t for t, nome in TRIMESTRES.items() if nome == escolha), None)
    if trimestre is not None and trimestre not in resumo.index:
        st.warning(f"Ainda não há dados do {escolha}.")
        return
    if trimestre is None:
        dfp, diap = df, diario
    else:
        dfp = df[df["trimestre"] == trimestre]
        diap = diario[diario.index.quarter == trimestre]
    suspeitas = dfp[dfp["suspeita"]]

    # previsão curta
    previsao = prever_nivel(diario, dias_prev)
    erro = erro_da_previsao(diario, dias_prev)
    datas_prev = pd.date_range(diario.index[-1], periods=dias_prev + 1, freq="D")[1:]
    mostra_previsao = diap.index[-1] == diario.index[-1]

    # cartões
    st.subheader(escolha + (" — parcial" if trimestre and resumo.loc[trimestre, "parcial"] else ""))
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric(f"Início ({diap.index[0]:%d/%m})", metros(diap.iloc[0]))
    c2.metric(f"Fim ({diap.index[-1]:%d/%m})", metros(diap.iloc[-1]),
              delta=metros(diap.iloc[-1] - diap.iloc[0], sinal=True), delta_color="off")
    c3.metric(f"Máximo ({diap.idxmax():%d/%m})", metros(diap.max()))
    c4.metric(f"Mínimo ({diap.idxmin():%d/%m})", metros(diap.min()))
    c5.metric("Leituras suspeitas", len(suspeitas))
    c6.metric(f"Previsão {datas_prev[-1]:%d/%m}", metros(previsao[-1]),
              delta=metros(previsao[-1] - diario.iloc[-1], sinal=True), delta_color="off")
    st.caption(
        "Início, fim, máximo e mínimo usam a média diária das leituras válidas; a seta do fim é a "
        f"variação no período. A previsão parte do último dia com dados ({diario.index[-1]:%d/%m}); "
        f"erro médio no teste: ±{erro:.1f} cm."
    )

    # gráfico principal
    fig = go.Figure()
    fig.add_trace(go.Scattergl(x=dfp["data_hora"], y=dfp["nivel_cm"] / 100, mode="lines",
                               name="Leituras (15 min)",
                               line=dict(color=AGUA_RIO, width=1), opacity=0.45))
    fig.add_trace(go.Scatter(x=diap.index + pd.Timedelta(hours=12), y=diap / 100, mode="lines",
                             name="Média diária",
                             line=dict(color=VERDE_FLORESTA, width=2.5, shape="spline", smoothing=0.4)))
    fig.add_trace(go.Scatter(x=suspeitas["data_hora"], y=suspeitas["nivel_cm"] / 100,
                             mode="markers", name="Leitura suspeita",
                             marker=dict(color=URUCUM, size=9, line=dict(color="white", width=1.5))))
    porto = pd.DataFrame(REGISTROS_PORTO, columns=["data", "nivel_m"])
    porto["data"] = pd.to_datetime(porto["data"]) + pd.Timedelta(hours=12)
    porto = porto[(porto["data"] >= diap.index[0]) & (porto["data"] <= diap.index[-1] + pd.Timedelta(days=1))]
    if not porto.empty:
        fig.add_trace(go.Scatter(x=porto["data"], y=porto["nivel_m"], mode="markers",
                                 name="Registro do Porto de Manaus",
                                 marker=dict(color=TERRA, size=10, symbol="diamond",
                                             line=dict(color="white", width=1.5))))
    if mostra_previsao:
        x_prev = datas_prev + pd.Timedelta(hours=12)
        fig.add_trace(go.Scatter(
            x=list(x_prev) + list(x_prev[::-1]),
            y=list((previsao + erro) / 100) + list(((previsao - erro) / 100)[::-1]),
            fill="toself", fillcolor="rgba(30,107,79,0.14)", line=dict(width=0), mode="lines",
            name=f"Margem (±{erro:.1f} cm)", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=x_prev, y=previsao / 100, mode="lines",
                                 name=f"Previsão ({dias_prev} dias)",
                                 line=dict(color=VERDE_FOLHA, width=2.5, dash="dash")))
        fig.add_vline(x=fim_dados, line=dict(color="#9AA9A1", width=1, dash="dot"))
    if trimestre is None:
        # faixas dos trimestres
        for t in resumo.index:
            ini = pd.Timestamp(year=inicio_dados.year, month=3 * t - 2, day=1)
            fim_faixa = min(ini + pd.DateOffset(months=3), datas_prev[-1] + pd.Timedelta(days=1))
            fig.add_vrect(x0=ini, x1=fim_faixa,
                          fillcolor=VERDE_CLARO if t % 2 else "#FFFFFF", opacity=0.12, line_width=0,
                          annotation_text=f"{t}º tri", annotation_position="top left",
                          annotation_font=dict(size=11, color=TEXTO_SUAVE))
    fig.update_layout(
        title=f"Variação do nível da água - {escolha.lower()} (dados históricos)",
        xaxis_title="Data", yaxis_title="Nível (m)", separators=",.",
        height=450, legend=dict(orientation="h", y=-0.2), margin=dict(t=50, b=10),
        **ESTILO_GRAFICO,
    )
    fig.update_xaxes(gridcolor=GRADE, linecolor=BORDA)
    fig.update_yaxes(gridcolor=GRADE, zeroline=False)
    # gráfico com barra de rolagem horizontal, sem sair de 2026
    from rolagem import mostrar_rolavel
    ini_grafico = (pd.Timestamp(year=inicio_dados.year, month=1, day=1) if trimestre is None
                   else diap.index[0])
    fim_grafico = (datas_prev[-1] if mostra_previsao else diap.index[-1]) + pd.Timedelta(days=1)
    mostrar_rolavel(fig, ini_grafico, fim_grafico, 90 if trimestre is None else 30)

    # comparativo entre trimestres
    st.subheader("Comparativo entre trimestres")
    nomes = [TRIMESTRES[t].split(" (")[0] + (" *" if resumo.loc[t, "parcial"] else "")
             for t in resumo.index]
    opac = [1.0 if trimestre in (None, t) else 0.35 for t in resumo.index]
    layout_comp = dict(
        height=380, legend=dict(orientation="h", y=-0.22, x=0.5, xanchor="center"),
        margin=dict(t=56, b=10, l=10, r=10), separators=",.", barcornerradius=6,
        bargap=0.28, bargroupgap=0.08, **ESTILO_GRAFICO,
    )
    g1, g2 = st.columns(2)

    comp = go.Figure()
    for coluna, rotulo, cor in [("inicio", "Início", VERDE_CLARO), ("fim", "Fim", AGUA_RIO),
                                ("maximo", "Máximo", VERDE_FLORESTA), ("minimo", "Mínimo", TERRA)]:
        comp.add_trace(go.Bar(x=nomes, y=resumo[coluna] / 100, name=rotulo,
                              marker=dict(color=cor, opacity=opac),
                              hovertext=[metros(v) for v in resumo[coluna]], hoverinfo="text+name"))
    comp.update_layout(title="Níveis por trimestre", yaxis_title="Nível (m)", barmode="group",
                       **layout_comp)
    comp.update_yaxes(range=[resumo["minimo"].min() / 100 * 0.85, resumo["maximo"].max() / 100 * 1.05],
                      gridcolor=GRADE)
    g1.plotly_chart(travar_eixos(comp), width="stretch", config=CONFIG_GRAFICO)

    var = go.Figure(go.Bar(
        x=nomes, y=resumo["variacao"] / 100, showlegend=False,
        marker=dict(color=[VERDE_FOLHA if v >= 0 else URUCUM for v in resumo["variacao"]],
                    opacity=opac),
        text=[f"{metros(v, sinal=True)}<br>({p:+.1f} cm/dia)".replace(".", ",")
              for v, p in zip(resumo["variacao"], resumo["por_dia"])],
        textposition="outside", textfont=dict(color=TINTA, size=11),
    ))
    var.update_layout(title="Variação no trimestre (subida × descida)", yaxis_title="Variação (m)",
                      **layout_comp)
    var.update_yaxes(range=[min(resumo["variacao"].min(), 0) / 100 * 1.4 - 0.5,
                            max(resumo["variacao"].max(), 0) / 100 * 1.4 + 0.5],
                     zeroline=True, zerolinecolor="#B9C6BE", zerolinewidth=1.5, gridcolor=GRADE)
    g2.plotly_chart(travar_eixos(var), width="stretch", config=CONFIG_GRAFICO)
    if resumo["parcial"].any():
        st.caption("* Trimestre parcial: dados até "
                   f"{resumo.loc[resumo['parcial'], 'data_fim'].iloc[-1]:%d/%m/%Y}.")

    tabela = pd.DataFrame({
        "Trimestre": [TRIMESTRES[t] for t in resumo.index],
        "Período": [f"{a:%d/%m} a {b:%d/%m}" for a, b in zip(resumo["data_ini"], resumo["data_fim"])],
        "Início": [metros(v) for v in resumo["inicio"]],
        "Fim": [metros(v) for v in resumo["fim"]],
        "Variação": [metros(v, sinal=True) for v in resumo["variacao"]],
        "Máximo": [f"{metros(v)} ({d:%d/%m})" for v, d in zip(resumo["maximo"], resumo["data_max"])],
        "Mínimo": [f"{metros(v)} ({d:%d/%m})" for v, d in zip(resumo["minimo"], resumo["data_min"])],
        "Ritmo médio": [f"{p:+.1f} cm/dia".replace(".", ",") for p in resumo["por_dia"]],
        "Leituras suspeitas": resumo["suspeitas"],
    })
    st.dataframe(tabela, hide_index=True, width="stretch")

    # leituras suspeitas
    st.subheader("Ocorrências detectadas")
    if suspeitas.empty:
        st.info("Nenhuma leitura suspeita no período com os parâmetros atuais.")
    else:
        st.dataframe(pd.DataFrame({
            "Data/hora": suspeitas["data_hora"].dt.strftime("%d/%m/%Y %H:%M"),
            "Nível lido (cm)": suspeitas["nivel_cm"].round(1),
            "Mediana móvel (cm)": suspeitas["mediana_movel"].round(1),
            "Desvio (cm)": suspeitas["desvio"].round(1),
            "Limite k·MAD (cm)": suspeitas["limite"].round(1),
        }), hide_index=True, width="stretch")


if __name__ == "__main__":
    main()
