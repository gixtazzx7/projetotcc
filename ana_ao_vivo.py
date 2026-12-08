# busca a leitura mais recente da estação da ana (telemetria, sem consistência)

import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta

import pandas as pd

ESTACAO = "14990000"  # rio negro - manaus
URL = ("https://telemetriaws1.ana.gov.br/ServiceANA.asmx/DadosHidrometeorologicos"
       "?codEstacao={est}&dataInicio={ini}&dataFim={fim}")
# a ana grava a hora no horário de brasília; manaus fica 1 h atrás
FUSO_ANA = timedelta(hours=-3)


# baixa o xml dos últimos dias
def baixar_xml(dias: int = 2, timeout: int = 20) -> bytes:
    hoje = datetime.utcnow() + FUSO_ANA
    url = URL.format(est=ESTACAO, ini=(hoje - timedelta(days=dias)).strftime("%d/%m/%Y"),
                     fim=hoje.strftime("%d/%m/%Y"))
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


# lê o xml e devolve as leituras em ordem de data
def ler_xml(conteudo: bytes) -> pd.DataFrame:
    raiz = ET.fromstring(conteudo)
    linhas = [(r.findtext("DataHora", "").strip(), (r.findtext("Nivel") or "").strip())
              for r in raiz.iter("DadosHidrometereologicos")]
    df = pd.DataFrame(linhas, columns=["data_hora", "nivel_cm"])
    df["data_hora"] = pd.to_datetime(df["data_hora"], errors="coerce")
    df["nivel_cm"] = pd.to_numeric(df["nivel_cm"], errors="coerce")
    return df.dropna().sort_values("data_hora").reset_index(drop=True)


# última leitura e atraso em minutos; None se a ana não responder
def ultima_leitura() -> dict | None:
    try:
        df = ler_xml(baixar_xml())
    except Exception:
        return None
    if df.empty:
        return None
    ultima = df.iloc[-1]
    agora_ana = pd.Timestamp(datetime.utcnow() + FUSO_ANA)
    return {
        "data_hora": ultima["data_hora"],
        "nivel_cm": float(ultima["nivel_cm"]),
        "atraso_min": max(0, int((agora_ana - ultima["data_hora"]).total_seconds() // 60)),
        "leituras_24h": int((df["data_hora"] > df["data_hora"].iloc[-1] - timedelta(days=1)).sum()),
    }


# leituras dos últimos dias em horário de manaus; None se a ana não responder
def leituras_recentes(dias: int = 7) -> pd.DataFrame | None:
    try:
        df = ler_xml(baixar_xml(dias))
    except Exception:
        return None
    if df.empty:
        return None
    df["data_hora"] = df["data_hora"] - timedelta(hours=1)
    return df


# tela de monitoramento em tempo real
def mostrar_tempo_real() -> None:
    import plotly.graph_objects as go
    import streamlit as st

    from projeto import (
        AGUA_RIO, BORDA, CONFIG_GRAFICO, ESTACAO as NOME_ESTACAO, ESTILO_GRAFICO, GRADE,
        URUCUM, VERDE_FLORESTA, carregar_leituras, metros, travar_eixos,
    )

    @st.cache_data(ttl=900, show_spinner="Consultando a ANA...")
    def buscar() -> pd.DataFrame | None:
        return leituras_recentes(7)

    st.sidebar.header("Tempo real")
    dias = st.sidebar.slider("Janela do gráfico (dias)", 1, 7, 2)
    if st.sidebar.button("Atualizar agora", key="atualizar_ana", width="stretch"):
        buscar.clear()

    st.markdown(f'<div class="faixa-estacao">{NOME_ESTACAO}</div>', unsafe_allow_html=True)
    st.title("Monitoramento do nível do rio")
    st.subheader("Tempo real (telemetria da ANA)")

    df = buscar()
    if df is None:
        st.warning("A ANA não respondeu agora. Nova tentativa automática em 15 minutos, "
                   "ou use o botão Atualizar agora na barra lateral.")
        return

    ultima = df.iloc[-1]
    agora_manaus = pd.Timestamp(datetime.utcnow() + FUSO_ANA - timedelta(hours=1))
    atraso = max(0, int((agora_manaus - ultima["data_hora"]).total_seconds() // 60))

    # comparação com 24 h antes e ritmo das últimas 6 h
    def nivel_em(horas: int) -> float | None:
        antes = df[df["data_hora"] <= ultima["data_hora"] - timedelta(hours=horas)]
        return None if antes.empty else float(antes["nivel_cm"].iloc[-1])

    n24, n6 = nivel_em(24), nivel_em(6)
    ultimo_painel = carregar_leituras().iloc[-1]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(f"Nível agora ({ultima['data_hora']:%d/%m %H:%M})", metros(ultima["nivel_cm"]))
    c2.metric("Variação em 24 h",
              metros(ultima["nivel_cm"] - n24, sinal=True) if n24 is not None else "sem dados")
    c3.metric("Ritmo nas últimas 6 h",
              f"{(ultima['nivel_cm'] - n6) / 6:+.1f} cm/h".replace(".", ",")
              if n6 is not None else "sem dados")
    c4.metric(f"Diferença para o painel ({ultimo_painel['data_hora']:%d/%m})",
              metros(ultima["nivel_cm"] - ultimo_painel["nivel_cm"], sinal=True))
    leituras_24h = int((df["data_hora"] > ultima["data_hora"] - timedelta(days=1)).sum())
    st.caption(f"Telemetria da estação {NOME_ESTACAO}, sem consistência oficial. Última leitura "
               f"há {atraso} min; {leituras_24h} leituras nas últimas 24 h. Horário de Manaus. "
               "Atualiza sozinho a cada 15 minutos.")

    # gráfico das leituras da janela escolhida
    janela = df[df["data_hora"] >= ultima["data_hora"] - timedelta(days=dias)]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=janela["data_hora"], y=janela["nivel_cm"] / 100, mode="lines",
                             name="Leituras da ANA", fill="tozeroy",
                             fillcolor="rgba(42,140,130,0.10)",
                             line=dict(color=AGUA_RIO, width=2)))
    fig.add_trace(go.Scatter(x=[ultima["data_hora"]], y=[ultima["nivel_cm"] / 100],
                             mode="markers", name="Leitura mais recente",
                             marker=dict(color=URUCUM, size=10, line=dict(color="white", width=2))))
    margem = max((janela["nivel_cm"].max() - janela["nivel_cm"].min()) / 100 * 0.25, 0.05)
    fig.update_layout(
        title=f"Leituras dos últimos {dias} dia(s)", xaxis_title="Data e hora (Manaus)",
        yaxis_title="Nível (m)", separators=",.", height=420,
        legend=dict(orientation="h", y=-0.25, x=0.5, xanchor="center"),
        margin=dict(t=56, b=10, l=10, r=10), **ESTILO_GRAFICO,
    )
    fig.update_xaxes(gridcolor=GRADE, linecolor=BORDA, tickformat="%d/%m\n%H:%M")
    fig.update_yaxes(gridcolor=GRADE, zeroline=False,
                     range=[janela["nivel_cm"].min() / 100 - margem,
                            janela["nivel_cm"].max() / 100 + margem])
    st.plotly_chart(travar_eixos(fig), width="stretch", config=CONFIG_GRAFICO)

    # últimas leituras em tabela
    st.subheader("Últimas leituras")
    recentes = df.tail(10).iloc[::-1]
    st.dataframe(pd.DataFrame({
        "Data/hora (Manaus)": recentes["data_hora"].dt.strftime("%d/%m/%Y %H:%M"),
        "Nível": [metros(v) for v in recentes["nivel_cm"]],
        "Mudança (cm)": (-recentes["nivel_cm"].diff(-1)).round(1),
    }), hide_index=True, width="stretch")
