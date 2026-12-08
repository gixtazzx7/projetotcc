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
